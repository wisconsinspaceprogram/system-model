"""
1D vertical flight simulation (port and extension of the legacy
Main_Flight_Calculator.py).

State [h, v]; forces: thrust, drag (Mach/altitude-dependent Cd, ISA air),
gravity (constant g0); mass decreases with the propellant flow.

Two ways to supply the engine:
  * ThrustProfile.from_blowdown(res): the thrust and nozzle mass-flow history
    from the system-model blowdown (model/blowdown.py). Propellant on board is
    the loaded mass (residuals stay in the tanks).
  * ThrustProfile.constant(F, mdot, t_b): constant thrust and flow, as the
    legacy calculator assumed. Used for the parameter sweeps.

Altitude thrust correction (on by default, VehicleSpec.altitude_thrust_correction):
the blowdown thrust is computed at the reference back-pressure p_ref (sea level),
so in flight F(h) = F_ref + (p_ref - p_amb(h)) * A_exit. The legacy calculator
used the sea-level thrust throughout.

The vehicle sits on the pad until thrust exceeds weight. The run ends at ground
impact (ballistic, no recovery) or t_max.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from flight.aero import drag_model
from flight.atmosphere import G0, P_SL, air_conditions


# ---------------------------------------------------------------- engine input
@dataclass
class ThrustProfile:
    t: np.ndarray           # [s]
    thrust: np.ndarray      # [N] at back-pressure p_ref
    mdot: np.ndarray        # [kg/s] propellant flow leaving the vehicle
    exit_area: float = 0.0  # [m^2], for the altitude correction
    p_ref: float = P_SL     # [Pa] back-pressure the thrust was computed at

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.thrust = np.asarray(self.thrust, float)
        self.mdot = np.asarray(self.mdot, float)
        dm = 0.5 * (self.mdot[1:] + self.mdot[:-1]) * np.diff(self.t)
        self._expelled = np.concatenate([[0.0], np.cumsum(dm)])

    @property
    def burn_time(self):
        return float(self.t[-1])

    @property
    def total_impulse(self):
        return float(np.sum(0.5 * (self.thrust[1:] + self.thrust[:-1]) * np.diff(self.t)))

    @property
    def propellant_used(self):
        return float(self._expelled[-1])

    def thrust_at(self, t, p_amb=None):
        if t > self.t[-1] or t < self.t[0]:
            return 0.0
        F = float(np.interp(t, self.t, self.thrust))
        if p_amb is not None and self.exit_area:
            F += (self.p_ref - p_amb) * self.exit_area
        return max(F, 0.0)

    def expelled_at(self, t):
        return float(np.interp(t, self.t, self._expelled))

    @classmethod
    def constant(cls, thrust, mdot, burn_time, exit_area=0.0, p_ref=P_SL):
        return cls(np.array([0.0, burn_time]), np.array([thrust, thrust]), np.array([mdot, mdot]),
                   exit_area, p_ref)

    @classmethod
    def from_blowdown(cls, res):
        cfg = res.design.cfg
        exit_area = cfg.engine.expansion_ratio * res.design.engine.throat_area
        return cls(res.t, res["thrust"], res["mdot:nozzle"], exit_area, cfg.engine.ambient_pressure)


# ---------------------------------------------------------------- result
@dataclass
class FlightResult:
    t: np.ndarray
    data: dict              # name -> array over t (SI)
    vehicle: object
    profile: ThrustProfile
    m_prop: float
    end_reason: str

    def __getitem__(self, key):
        return self.data[key]

    @property
    def apogee(self):
        return float(self.data["h"].max())

    @property
    def t_apogee(self):
        return float(self.t[int(np.argmax(self.data["h"]))])

    def at(self, key, t):
        return float(np.interp(t, self.t, self.data[key]))

    @property
    def burnout(self):
        tb = min(self.profile.burn_time, float(self.t[-1]))
        return {"t": tb, "h": self.at("h", tb), "v": self.at("v", tb), "mach": self.at("mach", tb)}

    def summary(self):
        d = self.data
        i_q = int(np.argmax(d["q"]))
        m0 = d["mass"][0]
        return {
            "apogee": self.apogee, "t_apogee": self.t_apogee, "burnout": self.burnout,
            "v_max": float(d["v"].max()), "mach_max": float(d["mach"].max()),
            "q_max": float(d["q"][i_q]), "t_q_max": float(self.t[i_q]),
            "accel_max_g": float(d["accel"].max() / G0),
            "twr_liftoff": self.profile.thrust_at(0.0) / (m0 * G0),
            "m_wet": float(m0), "m_burnout": float(d["mass"].min()),
            "t_end": float(self.t[-1]),
        }


# ---------------------------------------------------------------- simulation
def simulate(vehicle, profile, m_prop, t_max=600.0, max_step=0.1, dt_out=0.05, rtol=1e-7):
    """Integrate the vertical trajectory.

    vehicle: config.specs.VehicleSpec;  profile: ThrustProfile;
    m_prop: propellant on board at liftoff [kg] (>= profile.propellant_used).
    """
    cd_fn = drag_model(vehicle.drag_model)
    area = math.pi * vehicle.diameter ** 2 / 4.0
    h0 = vehicle.launch_altitude
    m_wet = vehicle.dry_mass + m_prop
    correct = vehicle.altitude_thrust_correction
    if profile.propellant_used > m_prop * (1.0 + 1e-9):
        raise ValueError(f"thrust profile expels {profile.propellant_used:.2f} kg but only "
                         f"{m_prop:.2f} kg is on board")

    def forces(t, h, v):
        T_air, p_air, rho, a = air_conditions(h0 + h)
        mach = abs(v) / a
        cd = vehicle.cd_scale * cd_fn(h0 + h, mach, rho)
        drag = 0.5 * rho * cd * area * v * abs(v)
        F = profile.thrust_at(t, p_air if correct else None)
        m = m_wet - profile.expelled_at(t)
        return F, drag, m, mach, cd, rho

    def rhs(t, y):
        h, v = y
        F, drag, m, *_ = forces(t, h, v)
        a = (F - drag) / m - G0
        if h <= 0.0 and v <= 0.0 and a < 0.0 and t <= burn_end:     # held on the pad
            return [0.0, 0.0]
        return [v, a]

    def ground(t, y):
        return y[0] + 1e-6
    setattr(ground, "terminal", True)
    setattr(ground, "direction", -1)
    burn_end = profile.burn_time

    sol = solve_ivp(rhs, (0.0, t_max), [0.0, 0.0], dense_output=True, max_step=max_step,
                    rtol=rtol, atol=[1e-6, 1e-8], events=ground)
    if not sol.success:
        raise RuntimeError(sol.message)
    t_end = float(sol.t[-1])
    end = "ground impact" if sol.t_events[0].size else "time limit"
    if sol.y[0].max() <= 1e-6:
        end = "no liftoff (thrust < weight)"

    t = np.unique(np.concatenate([np.arange(0.0, t_end, dt_out),
                                  [min(profile.burn_time, t_end), t_end]]))
    Y = sol.sol(t)
    keys = ("h", "v", "accel", "mach", "q", "thrust", "drag", "mass", "cd", "rho")
    rows = {k: np.empty(len(t)) for k in keys}
    for i, ti in enumerate(t):
        h, v = max(Y[0, i], 0.0), Y[1, i]
        F, drag, m, mach, cd, rho = forces(ti, h, v)
        acc = rhs(ti, [h, v])[1]
        for k, val in zip(keys, (h, v, acc, mach, 0.5 * rho * v * v, F, drag, m, cd, rho)):
            rows[k][i] = val
    return FlightResult(t, rows, vehicle, profile, m_prop, end)


def fly_blowdown(res, vehicle=None):
    """Trajectory for a blowdown result, with the loaded propellant on board."""
    vehicle = vehicle or res.design.cfg.vehicle
    return simulate(vehicle, ThrustProfile.from_blowdown(res), sum(res.design.loads.values()))


# ---------------------------------------------------------------- analyses
def analytic_apogee_no_drag(u_e, burn_time, m_dry, m_prop):
    """Constant-thrust, no-drag apogee [m] (rocket equation + gravity loss + coast) [FC-MAIN]."""
    R = (m_dry + m_prop) / m_dry
    if R <= 1.0:
        return 0.0
    return (u_e * math.log(R)) ** 2 / (2.0 * G0) - u_e * burn_time * (R * math.log(R) / (R - 1.0) - 1.0)


def burn_time_sweep(vehicle, thrust, mdot, burn_times, margin=0.0, t_max=400.0):
    """Constant thrust/flow; propellant = mdot * t_b * (1 + margin).
    Returns dict of arrays: apogee, v_burnout, mach_burnout, analytic (no drag)."""
    out = {k: [] for k in ("apogee", "v_burnout", "mach_burnout", "analytic")}
    for tb in burn_times:
        if tb <= 0:
            for k in out:
                out[k].append(0.0)
            continue
        m_prop = mdot * tb * (1.0 + margin)
        r = simulate(vehicle, ThrustProfile.constant(thrust, mdot, tb), m_prop, t_max=t_max)
        b = r.burnout
        out["apogee"].append(r.apogee)
        out["v_burnout"].append(b["v"])
        out["mach_burnout"].append(b["mach"])
        out["analytic"].append(analytic_apogee_no_drag(thrust / mdot, tb, vehicle.dry_mass, m_prop))
    return {k: np.array(v) for k, v in out.items()}


def thrust_sweep(vehicle, thrusts, mdot_of_thrust, burn_times, margin=0.0):
    """Apogee [len(thrusts) x len(burn_times)]. mdot_of_thrust(F) gives the flow (e.g. F / (Isp g0))."""
    return np.array([burn_time_sweep(vehicle, F, mdot_of_thrust(F), burn_times, margin)["apogee"]
                     for F in thrusts])


def dry_mass_sweep(vehicle, thrust, mdot, dry_masses, burn_times, margin=0.0):
    """{burn_time: dict(apogee, v_burnout, mach_burnout) arrays over dry_masses}."""
    import copy
    out = {}
    for tb in burn_times:
        rows = {"apogee": [], "v_burnout": [], "mach_burnout": []}
        for md in dry_masses:
            v = copy.copy(vehicle)
            v.dry_mass = md
            r = burn_time_sweep(v, thrust, mdot, [tb], margin)
            for k in rows:
                rows[k].append(r[k][0])
        out[tb] = {k: np.array(x) for k, x in rows.items()}
    return out


def optimal_burn_time(vehicle, m_prop, u_e, tb_min=0.5, tb_max=60.0, n_coarse=40):
    """Burn time maximizing apogee for a fixed propellant mass and exhaust velocity
    (thrust = m_prop / t_b * u_e) [FC-MAIN]. Coarse grid, then bounded refinement."""
    def apogee(tb):
        mdot = m_prop / tb
        return simulate(vehicle, ThrustProfile.constant(mdot * u_e, mdot, tb), m_prop,
                        t_max=600.0, max_step=0.05).apogee

    grid = np.linspace(tb_min, tb_max, n_coarse)
    ap = np.array([apogee(tb) for tb in grid])
    i = int(np.argmax(ap))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best: Any = minimize_scalar(lambda tb: -apogee(tb), bounds=(lo, hi), method="bounded",
                           options={"xatol": 1e-3})
    tb = float(best.x)
    return {"t_b_opt": tb, "mdot_opt": m_prop / tb, "thrust_opt": m_prop / tb * u_e,
            "apogee": -float(best.fun), "tb_grid": grid, "apogee_grid": ap}
