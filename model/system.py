"""
Propulsion-system topology, following Rocket P&ID 4/15/26 (flight vehicle).

Pressurant (GN2)
  COPV ─ PT/TC ─ fill/vent tee ─ manual-vent tee ─ RV tee ─ HP ball valve ─ HP line ─ REGULATOR
       ─ PT ─ line ─ RV tee ─ [press manifold]
  [press manifold] ─ tee ─ check valve ─ line ─ vent tee ─ RV tee ─ inlet ─ {LOX|IPA} ullage
  (LOX inlet = in-tank diffuser: bore expansion + radial holes; IPA = plain tube discharge)

Propellant feed (each of LOX, IPA)
  tank outlet ─ line ─ [VENTURI, test stand only] ─ fill/dump tee ─ MAIN MBV
       ─ line ─ [injector manifold PT] ─ injector orifices ─ [chamber PT] ─ choked throat ─ ambient
  IPA has two injector elements in parallel (core + film cooling).

There is no trim: the mixture ratio is whatever the injector and feed
hardware deliver from the tank pressures one regulator sets.

Closed branches (fill, vent, dump, relief) carry no flow during the burn and
are represented only by the loss of the tee their run passes through.

Boundary nodes: copv, {lox,ipa}_ullage, {lox,ipa}_tank_outlet (= ullage + liquid
head), ambient.
"""

from physics.elements import (CV_TO_CDA, CheckValve, InjectorOrifices, InstrumentPort, MinorLoss,
                      OrificeArray, Pipe, Regulator, Tee, Valve, Venturi, circle_area)
from physics.engine import ThrustChamber
from solver.network import Network

PROPS = ("lox", "ipa")


def film_ratio(cfg):
    """mdot_film / mdot_core: same manifold and chamber pressures, so it is the CdA ratio."""
    inj = cfg.injector
    core = inj.fuel_holes * inj.fuel_cd * inj.fuel_d ** 2
    film = inj.film_holes * inj.film_cd * inj.film_d ** 2
    return film / core


def _pipe(name, line, fluid):
    return Pipe(name, line.length, line.diameter, line.roughness, line.n_bends,
                line.bend_r_over_d, extra_K=line.extra_K, rise=line.rise, fluid=fluid)


class PropulsionSystem:
    def __init__(self, cfg, cea, throat_area):
        self.cfg = cfg
        fl, ps, inj = cfg.fluids, cfg.press, cfg.injector
        gas = fl.pressurant
        net = Network()
        self.net = net

        net.node("copv", boundary=True)
        for p in PROPS:
            net.node(f"{p}_ullage", boundary=True)
            net.node(f"{p}_tank_outlet", boundary=True)
        net.node("ambient", boundary=True)

        b = {}
        d_hp, d_lp = ps.hp_line.diameter, ps.reg_out_line.diameter
        self.regulator = Regulator("regulator", ps.regulator_cv * CV_TO_CDA, ps.regulator_setpoint,
                                   ps.regulator_droop, ps.regulator_spe, p_in_ref=cfg.copv.pressure, fluid=gas)
        b["press_main"] = net.series("copv", [
            (InstrumentPort("copv_pt_tc", d_hp, ps.tc_probe_d, fluid=gas), "copv_out"),
            Tee("copv_fill_vent_tee", d_hp, fluid=gas),
            Tee("copv_manual_vent_tee", d_hp, fluid=gas),
            Tee("copv_rv_tee", d_hp, fluid=gas),
            (Valve("hp_valve", d_hp, cv=ps.hp_valve_cv, fluid=gas), "hp_valve_out"),
            (_pipe("hp_line", ps.hp_line, gas), "reg_in"),
            (self.regulator, "reg_out"),
            (InstrumentPort("reg_out_pt", d_lp, fluid=gas), "reg_out_pt"),
            _pipe("reg_out_line", ps.reg_out_line, gas),
            _pipe("press_manifold_line", ps.manifold_line, gas),
            Tee("press_rv_tee", d_lp, fluid=gas),
        ], "press_manifold")

        for p in PROPS:
            line = getattr(ps, f"{p}_line")
            d = line.diameter
            cv = getattr(ps, f"{p}_check_valve")
            diff = getattr(ps, f"{p}_diffuser")
            if diff:
                # sudden expansion from the line into the diffuser bore, then the hole array
                inlet = [(MinorLoss(f"{p}_diffuser_entry", d, (1.0 - (d / diff.body_d) ** 2) ** 2, fluid=gas),
                          f"{p}_diffuser_body"),
                         OrificeArray(self.gas_in(p), diff.n_holes, diff.hole_d, diff.hole_cd, fluid=gas)]
            else:
                inlet = [MinorLoss(self.gas_in(p), d, 1.0, fluid=gas)]     # tube exit into ullage
            b[f"press_{p}"] = net.series("press_manifold", [
                Tee(f"{p}_press_tee", d, path="branch", fluid=gas),
                (CheckValve(f"{p}_check_valve", d, cv.cv, cv.crack_pressure, fluid=gas), f"{p}_check_out"),
                _pipe(f"{p}_press_line", line, gas),
                Tee(f"{p}_vent_tee", d, fluid=gas),
                Tee(f"{p}_rv_tee", d, fluid=gas),
                *inlet,
            ], f"{p}_ullage")

            fs, liq = getattr(cfg, f"{p}_feed"), getattr(fl, p)
            d = fs.tank_to_valve.diameter
            venturi = []
            if cfg.ops.include_venturis:
                v = fs.venturi
                if v is None:
                    raise ValueError(f"ops.include_venturis is set but {p}_feed.venturi is not specified")
                venturi = [(Venturi(f"{p}_venturi", v.inlet_d, v.throat_d, v.cd, 2.0 * v.diffuser_half_angle_deg,
                                    fluid=liq), f"{p}_venturi_out")]
            b[f"feed_{p}"] = net.series(f"{p}_tank_outlet", [
                MinorLoss(f"{p}_tank_exit", d, fs.tank_outlet_K, fluid=liq),
                (_pipe(f"{p}_line_tank_valve", fs.tank_to_valve, liq),
                 f"{p}_venturi_in" if venturi else f"{p}_line_out"),
                *venturi,
                (Tee(f"{p}_fill_dump_tee", d, path="branch", fluid=liq), f"{p}_main_in"),
                (Valve(f"{p}_main_valve", d, cv=fs.main_valve_cv, fluid=liq), f"{p}_main_out"),
                _pipe(f"{p}_line_valve_injector", fs.valve_to_injector, liq),
            ], f"{p}_manifold")

        b["feed_lox"].append(net.add(InjectorOrifices("lox_injector", inj.ox_holes, inj.ox_d, inj.ox_cd,
                                                      fluid=fl.lox), "lox_manifold", "chamber"))
        b["feed_ipa"].append(net.add(InjectorOrifices("ipa_injector_core", inj.fuel_holes, inj.fuel_d,
                                                      inj.fuel_cd, fluid=fl.ipa), "ipa_manifold", "chamber"))
        b["feed_ipa"].append(net.add(InjectorOrifices("ipa_injector_film", inj.film_holes, inj.film_d,
                                                      inj.film_cd, fluid=fl.ipa), "ipa_manifold", "chamber"))
        e = cfg.engine
        self.nozzle = net.add(ThrustChamber("nozzle", cea, throat_area, e.eta_cstar, e.eta_cf,
                                            ["lox_injector"], ["ipa_injector_core"], ["ipa_injector_film"],
                                            e.mr_includes_film), "chamber", "ambient")
        self.branches = b
        self.has_venturis = cfg.ops.include_venturis
        net.finalize()

    # ------------------------------------------------------------ helpers
    # element whose flow is: gas out of COPV, gas into each ullage, liquid out of each tank
    COPV_OUT = "copv_pt_tc"

    @staticmethod
    def gas_in(p):
        return f"{p}_press_inlet"

    @staticmethod
    def liquid_out(p):
        return f"{p}_tank_exit"

    def liquid(self, p):
        return getattr(self.cfg.fluids, p)

    def tank(self, p):
        return getattr(self.cfg, f"{p}_tank")

    def liquid_height(self, p, m_liq):
        t = self.tank(p)
        return m_liq / self.liquid(p).rho / circle_area(t.inner_diameter)

    def set_tank_boundary(self, bc, p, p_ullage, m_liq):
        bc.pressures[f"{p}_ullage"] = p_ullage
        bc.pressures[f"{p}_tank_outlet"] = p_ullage + self.liquid(p).rho * bc.accel * self.liquid_height(p, m_liq)

    def mixture_ratio(self, sol):
        ox = sol.flow("lox_injector")
        fuel = sol.flow("ipa_injector_core")
        if self.cfg.engine.mr_includes_film:
            fuel += sol.flow("ipa_injector_film")
        return ox / fuel

    def thrust(self, sol):
        return self.nozzle.thrust(sol.pressure("chamber"), self.mixture_ratio(sol))

    def hints(self, pc, p_set, p_ullage, mdot_liq, mdot_gas, mdot_film):
        """Initial-guess hints (pressures at anchor nodes, flows on every element)."""
        p_hint = {"chamber": pc, "reg_out": p_set, "reg_out_pt": p_set,
                  "press_manifold": 0.5 * (p_set + max(p_ullage.values()))}
        m_hint = {}
        for elem in self.branches["press_main"]:
            m_hint[elem.name] = sum(mdot_gas.values())
        for p in PROPS:
            for elem in self.branches[f"press_{p}"]:
                m_hint[elem.name] = mdot_gas[p]
            for elem in self.branches[f"feed_{p}"]:
                m_hint[elem.name] = mdot_liq[p]
            p_hint[f"{p}_manifold"] = pc + 0.15 * (p_ullage[p] - pc)
        m_hint["ipa_injector_core"] = mdot_liq["ipa"] - mdot_film
        m_hint["ipa_injector_film"] = mdot_film
        m_hint["nozzle"] = sum(mdot_liq.values())
        return p_hint, m_hint
