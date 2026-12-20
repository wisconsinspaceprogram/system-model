"""
Test-stand plumbing and hotfire sequence simulation.

Same physics as the flight model (quasi-steady network + bottle / ullage ODEs),
with the stand topology and phases taken from the valve sequence:

    IPA lead    IPA main open, LOX closed      chamber at ambient (unlit)
    burn        both open                      lit; CEA c* and C_F
    IPA lag     LOX closed, IPA open           chamber at ambient (unlit)
    secured     both closed                    regulator tops the tanks back up

Valves move instantly and combustion starts/stops instantly. Manifold fill,
ignition, tail-off, purges and tank venting are not modeled.
The run stops if a tank reaches its residual (nothing after depletion is modeled).
"""

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from config.specs import LBF, P_ATM, PSI, SystemConfig
from config.stand import HotfireTest, event_time, sequence_events, stand_config, to_psig
from model.blowdown import Blowdown
from model.system import PROPS, PropulsionSystem, _pipe
from physics.elements import (CV_TO_CDA, CheckValve, InjectorOrifices, InstrumentPort, MinorLoss, Pipe, Regulator,
                              Tee, Valve, Venturi, circle_area)
from physics.engine import CEATables, ThrustChamber
from solver.network import BoundaryConditions, Network, SolveError

CLOSED = 1e-4       # open fraction used for a closed main valve (leak is negligible)
NOZZLE_SEPARATION_PE = 0.4      # Summerfield: separation likely when p_exit / p_amb is below this


class HotfireChamber(ThrustChamber):
    """ThrustChamber that can be unlit: chamber at ambient, no thrust."""
    lit = True

    def residual(self, p_up, p_dn, mdot, ctx):
        return super().residual(p_up, p_dn, mdot, ctx) if self.lit else p_up - p_dn

    def info(self, p_up, p_dn, mdot, ctx):
        if self.lit:
            return super().info(p_up, p_dn, mdot, ctx)
        nan = float("nan")
        return {"mixture_ratio": nan, "thrust": 0.0, "cstar": nan, "cf": nan, "isp": nan, "t_comb": nan}


class StandSystem(PropulsionSystem):
    COPV_OUT = "regulator"

    def __init__(self, cfg, cea, throat_area):
        self.cfg = cfg
        s, ps, fl, inj = cfg.stand, cfg.press, cfg.fluids, cfg.injector
        gas, dn = fl.pressurant, s.npt_d
        net = self.net = Network()
        net.node("copv", boundary=True)
        for p in PROPS:
            net.node(f"{p}_ullage", boundary=True)
            net.node(f"{p}_tank_outlet", boundary=True)
        net.node("ambient", boundary=True)

        b = {}
        self.regulator = Regulator("regulator", ps.regulator_cv * CV_TO_CDA, ps.regulator_setpoint,
                                   ps.regulator_droop, ps.regulator_spe, p_in_ref=cfg.copv.pressure, fluid=gas)
        b["press_main"] = net.series("copv", [(self.regulator, "reg_out"),
                                              Tee("press_rv_tee", dn, fluid=gas)], "press_manifold")
        for p in PROPS:
            cv = getattr(ps, f"{p}_check_valve")
            if p == "ipa":
                tail = [Tee("ipa_rv_tee", dn, fluid=gas)]
            else:       # into the side of the vent tee, then a turn down through the 4-way
                tail = [Tee("lox_vent_tee", dn, path="branch", fluid=gas),
                        Tee("lox_4way_tee", dn, path="branch", fluid=gas)]
            # a hose bore below the fitting bore adds an entrance contraction and an exit expansion
            area_ratio = min((s.flex_d / dn) ** 2, 1.0)
            k_ends = 0.5 * (1.0 - area_ratio) + (1.0 - area_ratio) ** 2
            b[f"press_{p}"] = net.series("press_manifold", [
                Tee(f"{p}_press_tee", dn, path="branch", fluid=gas),
                Valve(f"{p}_press_valve", dn, cv=s.press_valve_cv, fluid=gas),
                Pipe(f"{p}_flex_hose", s.flex_length, s.flex_d, extra_K=k_ends, fluid=gas),
                (CheckValve(f"{p}_check_valve", dn, cv.cv, cv.crack_pressure, fluid=gas), f"{p}_check_out"),
                *tail,
                MinorLoss(self.gas_in(p), dn, 1.0, fluid=gas),      # open port into the ullage
            ], f"{p}_ullage")

            fs, liq = getattr(cfg, f"{p}_feed"), getattr(fl, p)
            d = fs.tank_to_valve.diameter
            line = _pipe(f"{p}_line_tank_valve", fs.tank_to_valve, liq)
            fill = Tee(f"{p}_fill_tee", d, fluid=liq)       # LOX: at tank outlet; IPA: 4-way after the bend
            v = fs.venturi
            b[f"feed_{p}"] = net.series(f"{p}_tank_outlet", [
                MinorLoss(f"{p}_tank_exit", d, fs.tank_outlet_K, fluid=liq),
                *([fill, line] if p == "lox" else [line, fill]),
                (InstrumentPort(f"{p}_tc_tee", d, s.tc_probe_d, fluid=liq), f"{p}_venturi_in"),
                (Venturi(f"{p}_venturi", v.inlet_d, v.throat_d, v.cd, 2.0 * v.diffuser_half_angle_deg, fluid=liq),
                 f"{p}_main_in"),
                (Valve(f"{p}_main_valve", d, cv=fs.main_valve_cv, fluid=liq), f"{p}_main_out"),
                _pipe(f"{p}_line_valve_injector", fs.valve_to_injector, liq),
            ], f"{p}_manifold")

        for p, name, n, hd, cd in (("lox", "lox_injector", inj.ox_holes, inj.ox_d, inj.ox_cd),
                                   ("ipa", "ipa_injector_core", inj.fuel_holes, inj.fuel_d, inj.fuel_cd),
                                   ("ipa", "ipa_injector_film", inj.film_holes, inj.film_d, inj.film_cd)):
            b[f"feed_{p}"].append(net.add(InjectorOrifices(name, n, hd, cd, fluid=getattr(fl, p)),
                                          f"{p}_manifold", "chamber"))
        e = cfg.engine
        self.nozzle = net.add(HotfireChamber("nozzle", cea, throat_area, e.eta_cstar, e.eta_cf, ["lox_injector"],
                                             ["ipa_injector_core"], ["ipa_injector_film"], e.mr_includes_film),
                              "chamber", "ambient")
        self.branches, self.has_venturis = b, True
        net.finalize()


@dataclass
class HotfireResult:
    test: HotfireTest
    engine: Any                 # the engine class (config.engines)
    cfg: SystemConfig
    events: list
    t: np.ndarray               # t = 0 at the LOX main open command
    data: dict                  # as BlowdownResult, plus PT channels "pt:*"
    phase: np.ndarray           # phase name at each sample
    end_reason: str
    depleted: bool
    warnings: list = field(default_factory=list)
    system: Any = None
    design: Any = None

    def __getitem__(self, key):
        return self.data[key]

    @property
    def burning(self):
        return self.phase == "burn"


class Hotfire(Blowdown):
    """Integrates one test through its sequence phases."""

    def __init__(self, engine, test, spec=None):
        self.engine, self.test = engine, test
        self.cfg = cfg = stand_config(engine, spec)
        e = cfg.engine
        self.cea = CEATables(e.cea_ox, e.cea_fuel, e.expansion_ratio, e.contraction_ratio, e.ambient_pressure)
        self.system = StandSystem(cfg, self.cea, engine.throat_area())
        self.net, self.gas = self.system.net, cfg.fluids.pressurant
        lock = cfg.stand.regulator_setpoint
        self.design = SimpleNamespace(cfg=cfg, system=self.system, regulator_setpoint=lock,
                                      loads={p: self.system.tank(p).load for p in PROPS},
                                      ullage_pressure={p: lock for p in PROPS})
        self.bc = BoundaryConditions({"copv": cfg.copv.pressure, "ambient": e.ambient_pressure},
                                     cfg.copv.temperature, cfg.ops.accel)
        self.x, self.n_solves = None, 0
        self.events = sequence_events(test.burn_time)

    def set_phase(self, name):
        self.phase = name
        lox, ipa = {"IPA lead": (0, 1), "burn": (1, 1), "IPA lag": (0, 1), "secured": (0, 0)}[name]
        for p, is_open in (("lox", lox), ("ipa", ipa)):
            self.net.element(f"{p}_main_valve").open_fraction = 1.0 if is_open else CLOSED
        self.system.nozzle.lit = name == "burn"
        self.x = None

    def _guess(self, tanks):
        """Fresh start for a phase."""
        pa = self.bc.pressures["ambient"]
        pu = {p: tanks[p][4] for p in PROPS}
        pc = pa + 0.78 * (min(pu.values()) - pa) if self.phase == "burn" else pa
        flow = {"IPA lead": (1e-3, 2.0), "burn": (1.1, 1.1), "IPA lag": (1e-3, 2.0),
                "secured": (1e-3, 1e-3)}[self.phase]
        m_liq = dict(zip(PROPS, flow))
        m_gas = {p: max(pu[p] * m_liq[p] / self.system.liquid(p).rho / (self.gas.R * self.bc.T_gas), 1e-4)
                 for p in PROPS}
        p_hint, m_hint = self.system.hints(pc, self.system.regulator.set_pressure, pu, m_liq, m_gas,
                                           0.12 * m_liq["ipa"])
        for p, m in m_liq.items():      # closed leg: no drop downstream of the valve
            if m < 0.01:
                p_hint[f"{p}_manifold"] = p_hint[f"{p}_main_out"] = pc
                p_hint[f"{p}_main_in"] = p_hint[f"{p}_venturi_in"] = pu[p]
        return p_hint, m_hint

    def solve_network(self, y):
        tanks = self._apply(y)
        self.n_solves += 1
        # last resort: at zero-flow lock-up Newton can stall just above the strict 1e-9 tolerance (1e-3 Pa);
        # 1e-6 is 1 Pa / 1 mg/s, negligible here
        starts = [None] if self.x is None else [self.x, None]
        tries = [(x0, tol) for tol in (1e-9, 1e-6) for x0 in starts]
        sol = None
        for k, (x0, tol) in enumerate(tries):
            try:
                p_hint, m_hint = self._guess(tanks) if x0 is None else (None, None)
                sol = self.net.solve(self.bc, x0, p_hint=p_hint, m_hint=m_hint, tol=tol,
                                     maxiter=200 if x0 is None else 60)
                break
            except SolveError:
                if k == len(tries) - 1:
                    raise
        assert sol is not None
        self.x = sol.x
        return sol, tanks

    def run(self, t_end=None, max_step=0.02, dt_out=0.01, rtol=1e-6, secured_time=1.0):  # type: ignore[override]
        """Returns a HotfireResult (Hotfire reuses Blowdown's ODE pieces, not its result type). The sequence
        sets the end time, so t_end is ignored; it is there to match Blowdown.run's signature."""
        ev = self.events
        t_ipa_open, t_close = event_time(ev, "Open", "IPA Main"), event_time(ev, "Close", "LOX Main")
        t_ipa_close = event_time(ev, "Close", "IPA Main")
        phases = [("IPA lead", t_ipa_open, 0.0), ("burn", 0.0, t_close), ("IPA lag", t_close, t_ipa_close),
                  ("secured", t_ipa_close, t_ipa_close + secured_time)]
        y = self.initial_state()
        depletion = []
        for i, p in enumerate(PROPS):
            m_min = self.cfg.ops.residual_fraction * self.design.loads[p]

            def f(t, y, i=i, m_min=m_min):
                return y[2 + 3 * i] - m_min
            setattr(f, "terminal", True)
            setattr(f, "direction", -1)
            depletion.append(f)

        ts, rows, names, reason, depleted = [], [], [], "sequence complete", False
        for name, t0, t1 in phases:
            self.set_phase(name)
            out = solve_ivp(self.rhs, (t0, t1), y, method="RK45", max_step=max_step, rtol=rtol,
                            atol=np.abs(y) * 1e-8 + 1e-10, events=depletion, dense_output=True)
            if not out.success:
                raise RuntimeError(out.message)
            n = max(int(round((out.t[-1] - t0) / dt_out)), 1)
            t = np.linspace(t0, out.t[-1], n + 1)
            self.x = None
            if name == "burn":      # state at burn start, for the P&ID viewer
                sol, _ = self.solve_network(out.sol(t0))
                noz = sol.element_state("nozzle")
                self.design.solution, self.design.thrust = sol, noz["thrust"]
                self.design.mixture_ratio = noz["mixture_ratio"]
            rows.append(self._history(t, out.sol))
            ts.append(t)
            names += [name] * len(t)
            y = out.y[:, -1]
            for p, te in zip(PROPS, out.t_events):
                if len(te):
                    depleted = True
                    reason = f"{p.upper()} reached its {self.cfg.ops.residual_fraction*100:.0f}% residual " \
                             f"at t = {te[0]:+.2f} s, during {name}"
            if depleted:
                break
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        t = np.concatenate(ts)
        res = HotfireResult(self.test, self.engine, self.cfg, ev, t, data, np.array(names), reason, depleted,
                            system=self.system, design=self.design)
        self._channels(res)
        res.warnings = hotfire_warnings(res)
        return res

    def _channels(self, res):
        """Predicted readings at the instrumented locations (line PTs read static pressure)."""
        d = res.data
        d["pt:LOX tank top"] = d["p:lox_ullage"]
        for p in PROPS:
            v, liq, m = self.net.element(f"{p}_venturi"), self.system.liquid(p), d[f"mdot:{p}_tank_exit"]
            static = d[f"p:{p}_venturi_in"] - m ** 2 / (2 * liq.rho * circle_area(v.inlet_d) ** 2)
            d[f"pt:{p.upper()} venturi inlet"] = static
            d[f"pt:{p.upper()} venturi throat"] = static - v.R_measured * m * np.abs(m) / (2 * liq.rho)
            d[f"pt:{p.upper()} manifold"] = d[f"p:{p}_manifold"]
            d[f"cav_margin:{p}_venturi"] = d[f"pt:{p.upper()} venturi throat"] - liq.p_vap
        d["pt:Chamber"] = d["p:chamber"]
        for p in PROPS:
            e = self.net.element(f"{p}_flex_hose")
            dp, m, T = d[f"p:{e.up}"] - d[f"p:{e.dn}"], d[f"mdot:{e.name}"], d["T_copv"]
            rho = 0.5 * (d[f"p:{e.up}"] + d[f"p:{e.dn}"]) / (self.gas.R * T)
            d[f"hose_dp:{p}"] = dp
            d[f"hose_dp_frac:{p}"] = dp / d[f"p:{e.up}"]
            d[f"hose_mach:{p}"] = np.abs(m) / (rho * e.flow_area) / np.sqrt(self.gas.gamma * self.gas.R * T)
        d["of_total"] = np.where(res.burning, d["mdot:lox_tank_exit"] / np.maximum(d["mdot:ipa_tank_exit"], 1e-9),
                                 np.nan)
        # exit pressure ratio from the choked-nozzle area relation (gamma from CEA at the throat)
        d["p_exit"] = np.array([pc * exit_pressure_ratio(self.cea, pc, mr) if lit else np.nan
                                for pc, mr, lit in zip(d["p:chamber"], d["mixture_ratio"], res.burning)])


def exit_pressure_ratio(cea, pc, mr):
    """p_exit / p_c for frozen expansion to cea.eps at the CEA throat gamma (separation flag only)."""
    from scipy.optimize import brentq
    g = cea._eval("gamma_t", pc, mr)

    def area(m):
        return (2 / (g + 1) * (1 + (g - 1) / 2 * m * m)) ** ((g + 1) / (2 * (g - 1))) / m
    m = brentq(lambda m: area(m) - cea.eps, 1.0001, 10.0)
    return (1 + (g - 1) / 2 * m * m) ** (-g / (g - 1))


def hotfire_warnings(r):
    out, b = [], r.burning
    if r.depleted:
        out.append(r.end_reason + ". The simulation stops here; flow after depletion is not modeled.")
    pc = r["p:chamber"][b]
    lo_hi = r.engine.tested_pc_range
    if lo_hi and pc.max() > lo_hi[1]:
        out.append(f"Peak Pc {to_psig(pc.max()):.0f} psig exceeds the tested maximum {to_psig(lo_hi[1]):.0f} psig")
    if r.engine.max_tested_burn_time and r.test.burn_time >= r.engine.max_tested_burn_time:
        out.append(f"Burn time equals or exceeds the longest tested burn ({r.engine.max_tested_burn_time:g} s)")
    pe = r["p_exit"][b]
    if np.nanmin(pe) < NOZZLE_SEPARATION_PE * P_ATM:
        out.append("Low Pc: nozzle flow may separate (p_exit below 0.4 p_amb)")
    for node in r.cfg.ops.relief_nodes:
        if r[f"p:{node}"].max() > r.cfg.ops.downstream_relief:
            out.append(f"{node} exceeds the relief setting")
    for p in PROPS:
        dp = (r[f"p:{p}_manifold"][b] - pc) / pc
        if dp.min() < r.cfg.ops.injector_stiffness_warn:
            out.append(f"{p.upper()} injector dP/Pc falls to {dp.min()*100:.1f}%")
        if r[f"cav_margin:{p}_venturi"].min() < 25 * PSI:
            out.append(f"{p.upper()} venturi throat is near cavitation")
    for p in PROPS:
        mach, frac = r[f"hose_mach:{p}"].max(), r[f"hose_dp_frac:{p}"].max()
        if mach > 0.3 or frac > 0.10:
            out.append(f"{p.upper()} press line: peak dP {r[f'hose_dp:{p}'].max()/PSI:.0f} psi "
                       f"({frac*100:.0f}% of inlet), Mach {mach:.2f}; incompressible loss model is approximate here")
    of = r["of_total"][b]
    if of.max() > 1.5:
        out.append(f"Total O/F peaks at {of.max():.2f} during the burn (IPA tank pressure pulled down by the IPA lead)")
    if any(m == "wide open" for m in r["regulator_mode"]):
        out.append("Regulator wide open during part of the test")
    return out


def run_hotfire(engine, test, spec=None, **kw):
    return Hotfire(engine, test, spec).run(**kw)


def stats(r):
    """Headline numbers for a result (SI)."""
    b, t = r.burning, r.t
    tb = t[b]
    i1 = int(np.argmin(np.abs(tb - min(1.0, tb[-1]))))
    def mean(k, start=0):
        y = r[k][b][start:]
        x = tb[start:]
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / (x[-1] - x[0]))
    return dict(pc_start=r["p:chamber"][b][0], pc_mean=mean("p:chamber"), pc_end=r["p:chamber"][b][-1],
                f_start=r["thrust"][b][0], f_mean=mean("thrust"), f_end=r["thrust"][b][-1],
                impulse=mean("thrust") * (tb[-1] - tb[0]), of=mean("of_total"),
                mdot_lox=mean("mdot:lox_tank_exit"), mdot_ipa=mean("mdot:ipa_tank_exit"),
                lox_tank=mean("p:lox_ullage"), ipa_tank=mean("p:ipa_ullage"),
                pc_settled=mean("p:chamber", i1) if i1 < len(tb) - 1 else r["p:chamber"][b][-1],
                ipa_left=r["m_liquid:ipa"][-1], lox_left=r["m_liquid:lox"][-1],
                bottle_start=r["p:copv"][0], bottle_end=r["p:copv"][-1], burn_done=tb[-1])
