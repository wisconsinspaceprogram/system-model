"""
T-0 design-point backsolve: thrust in -> tank pressures, regulator setpoint, throat.

The mixture ratio is NOT an input. One regulator pressurizes both tanks, and
the injector + feed-line hardware then decides how much of each propellant
flows, so MR is an output of the coupled solve.

Unknowns (besides every network node pressure and element flow):
    regulator setpoint, LOX ullage pressure, IPA ullage pressure, throat area*
Equations:
    thrust = F_target, chamber pressure = Pc_target*,
    pressurant inflow = steady demand in each tank
(* only when engine.chamber_pressure is given; with a fixed throat_diameter
the throat is known and Pc is an output.)

Steady pressurant demand: holding ullage pressure constant while liquid drains
at volumetric rate Q, with gas entering at T_in and adiabatic mixing, the
ullage energy balance gives exactly mdot_gas = p_ullage * Q / (R * T_in).

Propellant loads (burn_time * flow * (1 + margin)) and tank volumes (10 %
ullage) depend on the solved flows, so they are iterated to consistency.

If press.regulator_setpoint is given, the setpoint is not solved: ullage
pressures come from the gas balances and thrust, Pc and MR are outputs.
"""

import copy
from dataclasses import dataclass, field

from config.specs import PSI, SystemConfig, default_config, relief_settings
from physics.elements import InjectorOrifices
from physics.engine import CEATables, EngineDesign, size_engine
from solver.network import P_SCALE, BoundaryConditions, DesignEq, DesignVar, NetworkSolution
from model.system import PROPS, PropulsionSystem, film_ratio


@dataclass
class DesignResult:
    cfg: SystemConfig
    cea: CEATables
    engine: EngineDesign        # EngineDesign at the solved point
    system: PropulsionSystem
    solution: NetworkSolution
    bc: BoundaryConditions
    loads: dict
    regulator_setpoint: float
    ullage_pressure: dict
    thrust: float
    chamber_pressure: float
    mixture_ratio: float
    warnings: list = field(default_factory=list)


def _gas_demand(system, sol, p):
    """Pressurant flow that holds ullage pressure constant at the current liquid outflow."""
    gas = system.cfg.fluids.pressurant
    q = sol.flow(system.liquid_out(p)) / system.liquid(p).rho
    return sol.pressure(f"{p}_ullage") * q / (gas.R * sol.bc.T_gas)


def _size_loads(cfg, flows, sized_volume):
    """Propellant loads from flows; tank volumes for tanks without a given volume."""
    ops, loads = cfg.ops, {}
    for p in PROPS:
        tank = getattr(cfg, f"{p}_tank")
        loads[p] = tank.load if tank.load is not None else flows[p] * ops.burn_time * (1 + ops.load_margin)
        v_liq = loads[p] / getattr(cfg.fluids, p).rho
        if sized_volume[p]:
            tank.volume = v_liq / (1.0 - ops.initial_ullage_fraction)
        if v_liq >= tank.volume:
            raise ValueError(f"{p} load {loads[p]:.2f} kg ({v_liq*1e3:.2f} L) exceeds tank volume "
                             f"{tank.volume*1e3:.2f} L")
    return loads


def solve_design(cfg=None, verbose=True):
    cfg = copy.deepcopy(cfg or default_config())     # tank volumes may be filled in below
    e, ops = cfg.engine, cfg.ops
    log = print if verbose else (lambda *a, **k: None)

    cea = CEATables(e.cea_ox, e.cea_fuel, e.expansion_ratio, e.contraction_ratio, e.ambient_pressure)
    eng0 = size_engine(e, cea, film_ratio(cfg), e.mixture_ratio_guess)     # initial estimate only
    sized_volume = {p: getattr(cfg, f"{p}_tank").volume is None for p in PROPS}
    loads = _size_loads(cfg, {"lox": eng0.mdot_ox, "ipa": eng0.mdot_fuel}, sized_volume)

    system = PropulsionSystem(cfg, cea, eng0.throat_area)
    net, reg, noz = system.net, system.regulator, system.nozzle
    gas = cfg.fluids.pressurant
    bc = BoundaryConditions(pressures={"copv": cfg.copv.pressure, "ambient": e.ambient_pressure},
                            T_gas=cfg.copv.temperature, accel=ops.accel)

    # -------- initial guesses from simple hand estimates
    pc = eng0.chamber_pressure
    target = {"lox": eng0.mdot_ox, "ipa": eng0.mdot_fuel}
    inj_dp = {"lox": _dp(net.element("lox_injector"), eng0.mdot_ox, cfg.fluids.lox.rho),
              "ipa": _dp(net.element("ipa_injector_core"), eng0.mdot_fuel_core, cfg.fluids.ipa.rho)}
    p_u = {p: pc + 2.0 * inj_dp[p] + 20 * PSI for p in PROPS}
    for p in PROPS:
        system.set_tank_boundary(bc, p, p_u[p], loads[p])
    fixed_setpoint = cfg.press.regulator_setpoint is not None
    if not fixed_setpoint:
        reg.set_pressure = max(p_u.values()) + 40 * PSI
    m_gas = {p: p_u[p] * target[p] / system.liquid(p).rho / (gas.R * bc.T_gas) for p in PROPS}
    p_hint, m_hint = system.hints(pc, reg.set_pressure, p_u, target, m_gas, eng0.mdot_fuel_film)
    x = net.initial_guess(bc, p_hint, m_hint)

    # -------- design variables / equations
    def ullage_var(p):
        return DesignVar(f"p_ullage_{p}", get=lambda: bc.pressures[f"{p}_ullage"],
                         set=lambda v: system.set_tank_boundary(bc, p, v, loads[p]), scale=P_SCALE)

    setpoint_var = DesignVar("regulator_setpoint", get=lambda: reg.set_pressure,
                             set=lambda v: setattr(reg, "set_pressure", v), scale=P_SCALE)
    throat_var = DesignVar("throat_area", get=lambda: noz.throat_area,
                           set=lambda v: setattr(noz, "throat_area", v), scale=1e-4)
    thrust_eq = DesignEq("thrust", lambda s: system.thrust(s) / e.thrust - 1.0)
    pc_target = e.chamber_pressure if e.chamber_pressure is not None else float("nan")
    pc_eq = DesignEq("chamber_pressure", lambda s: s.pressure("chamber") / pc_target - 1.0)
    mr_guess_eq = DesignEq("mixture_ratio_guess",
                           lambda s: system.mixture_ratio(s) / e.mixture_ratio_guess - 1.0)

    def gas_eq(p):
        return DesignEq(f"gas_balance_{p}", lambda s: s.flow(system.gas_in(p)) / _gas_demand(system, s, p) - 1.0)

    size_throat = e.chamber_pressure is not None
    if fixed_setpoint:
        log("Regulator setpoint fixed -> tank pressures from gas balance; thrust, Pc, MR are outputs")
        vars_, eqs = [ullage_var(p) for p in PROPS], [gas_eq(p) for p in PROPS]
    else:
        # Provisional liquid-side solve at the guessed MR (throat fixed) for a good starting point
        sol = net.solve(bc, x, [ullage_var(p) for p in PROPS], [thrust_eq, mr_guess_eq])
        sol = net.solve(bc, sol.x, [setpoint_var], [gas_eq("ipa")])
        x = sol.x
        vars_ = [setpoint_var] + [ullage_var(p) for p in PROPS] + ([throat_var] if size_throat else [])
        eqs = [thrust_eq] + [gas_eq(p) for p in PROPS] + ([pc_eq] if size_throat else [])

    # -------- coupled solve, iterating propellant loads / tank volumes on the solved flows
    it = 0
    while True:                         # at most 6 load iterations
        sol = net.solve(bc, x, vars_, eqs)
        x = sol.x
        flows = {p: sol.flow(system.liquid_out(p)) for p in PROPS}
        new = _size_loads(cfg, flows, sized_volume)
        change = max(abs(new[p] / loads[p] - 1.0) for p in PROPS)
        loads.update(new)
        for p in PROPS:
            system.set_tank_boundary(bc, p, bc.pressures[f"{p}_ullage"], loads[p])
        if change < 1e-9 or it == 5:
            break
        it += 1
    log(f"Design solve: {it + 1} load iteration(s), MR set by hardware = {system.mixture_ratio(sol):.4f}")

    pc, mr = sol.pressure("chamber"), system.mixture_ratio(sol)
    eng = EngineDesign(thrust=system.thrust(sol), chamber_pressure=pc, mixture_ratio=mr,
                       throat_area=noz.throat_area, cstar=cea.cstar(pc, mr), cf=cea.cf(pc, mr),
                       mdot_total=sol.flow("nozzle"), mdot_ox=sol.flow("lox_injector"),
                       mdot_fuel_core=sol.flow("ipa_injector_core"), mdot_fuel_film=sol.flow("ipa_injector_film"))
    res = DesignResult(cfg=cfg, cea=cea, engine=eng, system=system, solution=sol, bc=bc, loads=loads,
                       regulator_setpoint=reg.set_pressure,
                       ullage_pressure={p: bc.pressures[f"{p}_ullage"] for p in PROPS},
                       thrust=eng.thrust, chamber_pressure=pc, mixture_ratio=mr)
    res.warnings += check_solution(system, sol)
    return res


def _dp(elem, mdot, rho):
    return elem.resistance(mdot, rho) * mdot ** 2 / (2 * rho)


def check_solution(system, sol, mach_limit=0.3, dp_over_p_limit=0.10, cav_margin=25 * PSI):
    """Validity / safety flags for a network solution."""
    injector_stiffness_min = system.cfg.ops.injector_stiffness_warn
    out = []
    for elem in system.net.elements:
        st = sol.element_state(elem.name)
        if "mach" in st and st["mach"] > mach_limit:
            out.append(f"{elem.name}: Mach {st['mach']:.2f} > {mach_limit} (incompressible gas-loss model degraded)")
        if "dp_over_p" in st and st["dp_over_p"] > dp_over_p_limit:
            out.append(f"{elem.name}: dp/p = {st['dp_over_p']:.2f} (> {dp_over_p_limit}; compressibility matters)")
        if "cavitation_margin" in st and st["cavitation_margin"] < cav_margin:
            out.append(f"{elem.name}: throat static pressure only {st['cavitation_margin']/PSI:.1f} psi above "
                       f"vapor pressure")
        if st.get("mode") and st["mode"] != "regulating":
            out.append(f"{elem.name}: {st['mode']}")
        if isinstance(elem, InjectorOrifices):
            stiffness = st["dp"] / sol.pressure("chamber")
            if stiffness < injector_stiffness_min:
                out.append(f"{elem.name}: injector dP/Pc = {stiffness*100:.1f}% "
                           f"(< {injector_stiffness_min*100:.0f}% warning threshold)")
    for node, p_rv in relief_settings(system.cfg).items():
        if sol.pressure(node) > p_rv:
            out.append(f"{node}: {sol.pressure(node)/PSI:.0f} psia exceeds relief setting {p_rv/PSI:.0f} psia")
    return out
