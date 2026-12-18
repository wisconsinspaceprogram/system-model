"""
Vehicle trajectory and flight-performance sweeps
(port of Main_Flight_Calculator.py from the flight-sim repo, formerly Flight-Calculator:
https://github.com/wisconsinspaceprogram/flight-sim).

    python run_flight.py                    # design + blowdown, then fly the blowdown thrust curve
    python run_flight.py --burn-sweep       # apogee / burnout v / Mach vs burn time
    python run_flight.py --thrust-sweep     # apogee vs burn time for several thrust levels
    python run_flight.py --drymass-sweep    # apogee / burnout vs dry mass, burn time as parameter
    python run_flight.py --optimize         # best burn time for the loaded propellant mass
    python run_flight.py --all --dry-mass-lbm 130

The sweeps use constant thrust and flow (as the legacy calculator did), taken from
the solved design point: thrust, nozzle mass flow, and Isp = F / (mdot g0).
Any run_model.py config option also works. Outputs go to ./outputs.
"""

import argparse
from pathlib import Path

import numpy as np

from config.specs import LBF
from flight.atmosphere import G0
from flight.trajectory import (burn_time_sweep, dry_mass_sweep, fly_blowdown, optimal_burn_time,
                               thrust_sweep)
from model.blowdown import run_blowdown
from model.design import solve_design
from output.performance_report import (burn_time_sweep_figure, dry_mass_sweep_figure, flight_figure,
                                       flight_summary, optimum_figure, save_flight_csv,
                                       thrust_sweep_figure)
from run_model import add_config_args, config_from_args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--burn-sweep", action="store_true")
    ap.add_argument("--thrust-sweep", action="store_true")
    ap.add_argument("--drymass-sweep", action="store_true")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--all", action="store_true", help="run every sweep")
    ap.add_argument("--no-blowdown", action="store_true", help="sweeps only (skip the blowdown trajectory)")
    a = ap.parse_args()
    if a.all:
        a.burn_sweep = a.thrust_sweep = a.drymass_sweep = a.optimize = True

    cfg = config_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    design = solve_design(cfg, verbose=False)
    veh = cfg.vehicle
    F, mdot = design.thrust, design.solution.flow("nozzle")
    isp = F / (mdot * G0)
    m_prop = sum(design.loads.values())
    print(f"Design point: {F/LBF:.1f} lbf, mdot {mdot:.4f} kg/s, Isp {isp:.1f} s, "
          f"propellant loaded {m_prop:.2f} kg")
    texts = []

    if not a.no_blowdown:
        print("Running blowdown...")
        fr = fly_blowdown(run_blowdown(design), veh)
        texts.append(flight_summary(fr))
        print(texts[-1])
        flight_figure(fr, figsize=(12, 10)).savefig(out / "flight.png", dpi=150)
        save_flight_csv(fr, out / "flight.csv")
        print(f"plot: {out / 'flight.png'}\ncsv : {out / 'flight.csv'}")

    margin = cfg.ops.load_margin
    tb_nom = cfg.ops.burn_time
    if a.burn_sweep:
        tbs = np.linspace(0.0, 1.5 * tb_nom, 21)
        print("Burn-time sweep...")
        sw = burn_time_sweep(veh, F, mdot, tbs, margin)
        burn_time_sweep_figure(tbs, sw, f" ({F/LBF:.0f} lbf, {mdot:.3f} kg/s)").savefig(out / "flight_burn_sweep.png", dpi=150)
        print(f"plot: {out / 'flight_burn_sweep.png'}")
    if a.thrust_sweep:
        Fs = np.linspace(0.65, 1.1, 10) * F
        tbs = np.linspace(0.6 * tb_nom, 1.9 * tb_nom, 21)
        print("Thrust sweep (fixed Isp)...")
        ap_ = thrust_sweep(veh, Fs, lambda f: f / (isp * G0), tbs, margin)
        thrust_sweep_figure(Fs, tbs, ap_).savefig(out / "flight_thrust_sweep.png", dpi=150)
        print(f"plot: {out / 'flight_thrust_sweep.png'}")
    if a.drymass_sweep:
        mds = np.linspace(0.5, 1.5, 9) * veh.dry_mass
        tbs = np.linspace(1.0, 1.5 * tb_nom, 5)
        print("Dry-mass sweep...")
        res = dry_mass_sweep(veh, F, mdot, mds, tbs, margin)
        dry_mass_sweep_figure(mds, res).savefig(out / "flight_drymass_sweep.png", dpi=150)
        print(f"plot: {out / 'flight_drymass_sweep.png'}")
    if a.optimize:
        print(f"Optimizing burn time for {m_prop:.2f} kg propellant at Isp {isp:.1f} s...")
        opt = optimal_burn_time(veh, m_prop, isp * G0)
        texts.append(f"Optimal burn time for fixed propellant: t_b = {opt['t_b_opt']:.2f} s, "
                     f"thrust {opt['thrust_opt']/LBF:.0f} lbf, mdot {opt['mdot_opt']:.3f} kg/s, "
                     f"apogee {opt['apogee']:.0f} m")
        print(texts[-1])
        optimum_figure(opt).savefig(out / "flight_optimum.png", dpi=150)
        print(f"plot: {out / 'flight_optimum.png'}")
    if texts:
        (out / "flight_summary.txt").write_text("\n\n".join(texts))


if __name__ == "__main__":
    main()
