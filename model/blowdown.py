"""
Blowdown time history.

Capacitance (ODE) states - everything else is algebraic and re-solved by the
nodal network at every function evaluation (quasi-steady lines, steady engine):

  COPV      m_c, T_c        bulk ideal gas, adiabatic (no heat transfer):
                                dm_c/dt = -mdot_out
                                dT_c/dt = -(gamma - 1) T_c mdot_out / m_c
  ullage    m_g, T_u        ideal gas, ideal adiabatic mixing of inflow at T_c
                            (regulator + lines are isenthalpic for an ideal gas):
                                d(m_g cv T_u)/dt = mdot_in cp T_c - p_u dV_u/dt
  liquid    m_l             incompressible:  dm_l/dt = -mdot_liq,  dV_u/dt = mdot_liq / rho

The burn ends when either tank reaches ops.residual_fraction of its load.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from solver.network import BoundaryConditions, SolveError
from model.system import PROPS


@dataclass
class BlowdownResult:
    t: np.ndarray
    data: dict              # name -> array over t
    end_reason: str
    design: Any             # model.design.DesignResult

    def __getitem__(self, key):
        return self.data[key]


class Blowdown:
    def __init__(self, design):
        self.design = design
        self.system = design.system
        self.net = self.system.net
        self.gas = design.cfg.fluids.pressurant
        self.bc = BoundaryConditions(dict(design.bc.pressures), design.bc.T_gas, design.bc.accel)
        self.x = design.solution.x.copy()
        self.n_solves = 0

    # ---------------------------------------------------------- states
    def initial_state(self):
        cfg, gas = self.design.cfg, self.gas
        y = [cfg.copv.pressure * cfg.copv.volume / (gas.R * cfg.copv.temperature), cfg.copv.temperature]
        for p in PROPS:
            tank, m_l = self.system.tank(p), self.design.loads[p]
            v_u = tank.volume - m_l / self.system.liquid(p).rho
            T_u = tank.ullage_temperature
            y += [m_l, self.design.ullage_pressure[p] * v_u / (gas.R * T_u), T_u]
        return np.array(y)

    def _apply(self, y):
        """Set network boundary conditions from the state vector."""
        cfg, gas, bc = self.design.cfg, self.gas, self.bc
        m_c, T_c = y[0], y[1]
        bc.T_gas = T_c
        bc.pressures["copv"] = m_c * gas.R * T_c / cfg.copv.volume
        tanks = {}
        for i, p in enumerate(PROPS):
            m_l, m_g, T_u = y[2 + 3 * i: 5 + 3 * i]
            v_u = self.system.tank(p).volume - m_l / self.system.liquid(p).rho
            p_u = m_g * gas.R * T_u / v_u
            self.system.set_tank_boundary(self.bc, p, p_u, max(m_l, 0.0))
            tanks[p] = (m_l, m_g, T_u, v_u, p_u)
        return tanks

    def solve_network(self, y):
        tanks = self._apply(y)
        self.n_solves += 1
        try:
            sol = self.net.solve(self.bc, self.x)
        except SolveError:
            sol = self.net.solve(self.bc, None, p_hint={"chamber": self.bc.pressures["ambient"] + 0.8 * (
                min(t[4] for t in tanks.values()) - self.bc.pressures["ambient"])},
                m_hint={k: v for k, v in self.design.solution.flows.items()})
        self.x = sol.x
        return sol, tanks

    def rhs(self, t, y):
        gas = self.gas
        sol, tanks = self.solve_network(y)
        m_c, T_c = y[0], y[1]
        md_c = sol.flow(self.system.COPV_OUT)
        dy = np.empty_like(y)
        dy[0] = -md_c
        dy[1] = -(gas.gamma - 1.0) * T_c * md_c / m_c
        for i, p in enumerate(PROPS):
            m_l, m_g, T_u, v_u, p_u = tanks[p]
            md_in = sol.flow(self.system.gas_in(p))
            md_l = sol.flow(self.system.liquid_out(p))
            dv = md_l / self.system.liquid(p).rho
            h_in = gas.cp * (T_c if md_in >= 0.0 else T_u)
            dy[2 + 3 * i] = -md_l
            dy[3 + 3 * i] = md_in
            dy[4 + 3 * i] = (md_in * h_in - md_in * gas.cv * T_u - p_u * dv) / (m_g * gas.cv)
        return dy

    # ---------------------------------------------------------- run
    def run(self, t_end=None, max_step=0.02, dt_out=0.01, rtol=1e-6):
        ops = self.design.cfg.ops
        t_end = t_end or 3.0 * ops.burn_time
        y0 = self.initial_state()

        events = []
        for i, p in enumerate(PROPS):
            m_min = ops.residual_fraction * self.design.loads[p]

            def ev(t, y, i=i, m_min=m_min):
                return y[2 + 3 * i] - m_min
            setattr(ev, "terminal", True)
            setattr(ev, "direction", -1)
            events.append(ev)

        atol = np.abs(y0) * 1e-8 + 1e-10
        out = solve_ivp(self.rhs, (0.0, t_end), y0, method="RK45", max_step=max_step, rtol=rtol,
                        atol=atol, events=events, dense_output=True)
        if not out.success:
            raise RuntimeError(out.message)
        t_final = out.t[-1]
        end = "time limit"
        for p, te in zip(PROPS, out.t_events):
            if len(te):
                end = f"{p.upper()} depleted to residual at t = {te[0]:.3f} s"

        t = np.unique(np.append(np.arange(0.0, t_final, dt_out), t_final))
        self.x = self.design.solution.x.copy()
        return BlowdownResult(t, self._history(t, out.sol), end, self.design)

    def _history(self, t, ysol):
        sysm, net = self.system, self.net
        rows = []
        for ti in t:
            y = ysol(ti)
            sol, tanks = self.solve_network(y)
            r = {f"p:{n}": v for n, v in sol.pressures.items()}
            r.update({f"mdot:{k}": v for k, v in sol.flows.items()})
            noz = sol.element_state("nozzle")
            reg = sol.element_state("regulator")
            r.update(thrust=noz["thrust"], mixture_ratio=noz["mixture_ratio"], isp=noz["isp"],
                     cstar=noz["cstar"], cf=noz["cf"], regulator_mode=reg["mode"], regulator_droop=reg["droop"],
                     regulator_capacity=reg["capacity"], m_copv=y[0], T_copv=y[1])
            for p in PROPS:
                m_l, m_g, T_u, v_u, p_u = tanks[p]
                r.update({f"m_liquid:{p}": m_l, f"m_ullage:{p}": m_g, f"T_ullage:{p}": T_u,
                          f"V_ullage:{p}": v_u,
                          f"gas_demand:{p}": p_u * (sol.flow(sysm.liquid_out(p)) / sysm.liquid(p).rho)
                          / (self.gas.R * y[1])})
                if sysm.has_venturis:
                    v = sol.element_state(f"{p}_venturi")
                    r.update({f"p_throat:{p}_venturi": v["p_throat"],
                              f"cav_margin:{p}_venturi": v["cavitation_margin"]})
            rows.append(r)
        return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def run_blowdown(design, **kw):
    return Blowdown(design).run(**kw)
