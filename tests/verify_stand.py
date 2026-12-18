"""Test-stand model self-checks. Run from system_model_v1:  python tests/verify_stand.py"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # model root

from config.engines import ENGINES, Flamingo2
from config.specs import INCH, default_config
from config.stand import HotfireTest, event_time, sequence_events
from model.stand import run_hotfire
from model.system import PROPS

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


check("contraction ratio", abs(Flamingo2.contraction_ratio() - (3.5 / 1.314) ** 2) < 1e-12)
for n in ("Flamingo-1", "Flamingo-3"):
    try:
        ENGINES[n].apply_to(default_config())
        check(f"{n} placeholder refuses to run", False)
    except ValueError:
        check(f"{n} placeholder refuses to run", True)

ev = sequence_events(2.0)
for act, tgt, t in (("Open", "IPA Main", -0.25), ("Open", "LOX Main", 0.0), ("Close", "LOX Main", 2.0),
                    ("Close", "IPA Main", 3.0), ("Close", "GN2 Main", 13.0), ("Open", "IPA Tank Vent", 19.0)):
    check(f"sequence {act} {tgt}", abs(event_time(ev, act, tgt) - t) < 1e-9, f"{event_time(ev, act, tgt):+.2f} s")

r = run_hotfire(Flamingo2, HotfireTest("verify", 2.0), dt_out=0.002)
t = r.t
check("sequence completes", not r.depleted)
check("ullages start at lock-up", all(abs(r[f"p:{p}_ullage"][0] - r.cfg.stand.regulator_setpoint) < 1 for p in PROPS))
check("no thrust outside the burn", np.all(r["thrust"][~r.burning] == 0))
dm = r["m_copv"][0] - r["m_copv"][-1]
du = sum(r[f"m_ullage:{p}"][-1] - r[f"m_ullage:{p}"][0] for p in PROPS)
check("pressurant mass conservation", abs(dm - du) / dm < 1e-5, f"{dm:.5f} vs {du:.5f} kg")
for p in PROPS:
    drained = r[f"m_liquid:{p}"][0] - r[f"m_liquid:{p}"][-1]
    check(f"{p} liquid balance", abs(drained - trapz(r[f"mdot:{p}_tank_exit"], t)) / drained < 2e-3)
b = r.burning
At = math.pi / 4 * (1.314 * INCH) ** 2
check("thrust = C_F Pc A_t", np.allclose(r["thrust"][b], r["cf"][b] * r["p:chamber"][b] * At, rtol=1e-9))
check("c* closure", np.allclose(r["p:chamber"][b], Flamingo2.eta_cstar * r["cstar"][b] * r["mdot:nozzle"][b] / At, rtol=1e-6))
closed = (r.phase != "burn")
check("closed LOX valve leak below 0.5% of burn flow",
      np.max(np.abs(r["mdot:lox_tank_exit"][closed])) < 0.005 * r["mdot:lox_tank_exit"][b].mean())

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
