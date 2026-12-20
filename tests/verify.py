"""
Model self-checks. Run from the repo folder:  python tests/verify.py

1. Design point hits its targets (thrust, Pc, MR) with a converged network: exactly with the setpoint solved,
   within 0.5 % at the default fixed setpoint.
2. Blowdown conserves pressurant mass:  COPV loss == ullage gain.
3. Blowdown conserves energy (adiabatic):  dU_copv + dU_ullage + W_ullage->liquid == 0.
4. Liquid mass drained == integral of tank outflow.
5. Element unit checks (Cv conversion, choked-orifice limit).
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # model root

from model.blowdown import run_blowdown
from config.specs import LBF, PSI, default_config
from model.design import solve_design
from physics.elements import CV_TO_CDA, gas_orifice_mdot
from physics.fluids import IdealGas
from model.system import PROPS

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


cfg = default_config()
cfg.press.regulator_setpoint = None
d = solve_design(cfg, verbose=False)
check("design thrust (setpoint solved)", abs(d.thrust / cfg.engine.thrust - 1) < 1e-8, f"{d.thrust/LBF:.4f} lbf")
pc_target = cfg.engine.chamber_pressure
assert pc_target is not None
check("design Pc (setpoint solved)", abs(d.chamber_pressure / pc_target - 1) < 1e-6,
      f"{d.chamber_pressure/PSI:.4f} psia, setpoint {d.regulator_setpoint/PSI:.2f} psia")
check("network residual", d.solution.residual_norm < 1e-9, f"{d.solution.residual_norm:.1e}")
cfg = default_config()
d = solve_design(cfg, verbose=False)
check("design thrust (default setpoint)", abs(d.thrust / cfg.engine.thrust - 1) < 5e-3, f"{d.thrust/LBF:.2f} lbf")
check("design Pc (default setpoint)", abs(d.chamber_pressure / pc_target - 1) < 5e-3,
      f"{d.chamber_pressure/PSI:.2f} psia")
check("network residual", d.solution.residual_norm < 1e-9, f"{d.solution.residual_norm:.1e}")
s = d.solution
for p in PROPS:
    q = s.flow(d.system.liquid_out(p)) / d.system.liquid(p).rho
    demand = s.pressure(f"{p}_ullage") * q / (cfg.fluids.pressurant.R * cfg.copv.temperature)
    check(f"{p} steady pressurant balance", abs(s.flow(d.system.gas_in(p)) / demand - 1) < 1e-8,
          f"{s.flow(d.system.gas_in(p))*1e3:.3f} g/s")
    load = s.flow(d.system.liquid_out(p)) * cfg.ops.burn_time * (1 + cfg.ops.load_margin)
    check(f"{p} load consistent with solved flow", abs(d.loads[p] / load - 1) < 1e-6, f"{d.loads[p]:.3f} kg")
print(f"       MR delivered by hardware: {d.mixture_ratio:.4f}")

r = run_blowdown(d, dt_out=0.005)
gas = cfg.fluids.pressurant
t = r.t

dm_copv = r["m_copv"][0] - r["m_copv"][-1]
dm_ull = sum(r[f"m_ullage:{p}"][-1] - r[f"m_ullage:{p}"][0] for p in PROPS)
check("pressurant mass conservation", abs(dm_copv - dm_ull) / dm_copv < 1e-6,
      f"COPV -{dm_copv:.5f} kg, ullage +{dm_ull:.5f} kg")


def U(m, T):
    return m * gas.cv * T


dU_copv = U(r["m_copv"][-1], r["T_copv"][-1]) - U(r["m_copv"][0], r["T_copv"][0])
dU_ull = sum(U(r[f"m_ullage:{p}"][-1], r[f"T_ullage:{p}"][-1]) - U(r[f"m_ullage:{p}"][0], r[f"T_ullage:{p}"][0])
             for p in PROPS)
W = sum(trapz(r[f"p:{p}_ullage"], r[f"V_ullage:{p}"]) for p in PROPS)    # work done on liquid
check("energy conservation", abs(dU_copv + dU_ull + W) / abs(dU_copv) < 1e-3,
      f"dU_copv {dU_copv/1e3:.2f} kJ, dU_ull {dU_ull/1e3:.2f} kJ, W {W/1e3:.2f} kJ")

for p in PROPS:
    drained = r[f"m_liquid:{p}"][0] - r[f"m_liquid:{p}"][-1]
    integ = trapz(r[f"mdot:{p}_tank_exit"], t)
    check(f"{p} liquid mass balance", abs(drained - integ) / drained < 1e-3, f"{drained:.4f} vs {integ:.4f} kg")

# Cv: 1 Cv passes 1 gpm water at 1 psi
q = CV_TO_CDA * math.sqrt(2 * 1 * PSI / 999.0)
check("Cv -> CdA", abs(q / 6.30902e-5 - 1) < 1e-4, f"{q/6.30902e-5:.5f} gpm")

# choked flow is independent of downstream pressure below critical ratio
n2 = IdealGas("N2", 28.0134e-3, 1.4, 1.8e-5)
m1, m2 = gas_orifice_mdot(1e-5, 2e6, 0.5e6, 300, n2), gas_orifice_mdot(1e-5, 2e6, 0.1e6, 300, n2)
m_theory = 1e-5 * 2e6 * math.sqrt(1.4 / (n2.R * 300)) * (2 / 2.4) ** (2.4 / 0.8)
check("choked orifice", abs(m1 - m2) < 1e-12 and abs(m1 / m_theory - 1) < 1e-9, f"{m1:.5f} kg/s")

# ---------------------------------------------------------------- flight
import copy
from flight.atmosphere import air_conditions
from flight.trajectory import ThrustProfile, analytic_apogee_no_drag, fly_blowdown, simulate

T11, p11, _, _ = air_conditions(11000.0)
check("ISA tropopause", abs(T11 - 216.65) < 1e-9 and abs(p11 / 22632.06 - 1) < 1e-4, f"{T11:.2f} K, {p11:.0f} Pa")

veh = copy.copy(cfg.vehicle)
veh.drag_model, veh.altitude_thrust_correction = "none", False
F, md, tb = 4000.0, 2.0, 8.0
fr = simulate(veh, ThrustProfile.constant(F, md, tb), md * tb)
h_an = analytic_apogee_no_drag(F / md, tb, veh.dry_mass, md * tb)
check("no-drag apogee vs rocket equation", abs(fr.apogee / h_an - 1) < 1e-4, f"{fr.apogee:.1f} vs {h_an:.1f} m")

fb = fly_blowdown(r)
check("flight burns the blowdown propellant", abs(fb.profile.propellant_used / trapz(r["mdot:nozzle"], t) - 1) < 1e-9,
      f"{fb.profile.propellant_used:.3f} kg")
print(f"       apogee on the blowdown thrust curve: {fb.apogee:.0f} m")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
