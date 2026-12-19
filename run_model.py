"""
Run the WISP propulsion system model: T-0 design backsolve + blowdown + flight.

    python run_model.py                         # defaults from config/specs.py
    python run_model.py --thrust-lbf 900 --copv-psia 4000
    python run_model.py --setpoint-psia 600     # analysis mode: fixed regulator setpoint
    python run_model.py --test-stand            # add the test-stand venturis (no flight sim)
    python run_model.py --dry-mass-lbm 130      # vehicle dry mass for the flight sim
    python run_model.py --no-blowdown

Outputs go to ./outputs (summary .txt, blowdown .png/.csv, flight .png/.csv).
See also run_engine.py (detailed CEA performance) and run_flight.py (trajectory sweeps).
"""

import argparse
from pathlib import Path

from config.specs import INCH, LBF, LBM, PSI, default_config
from model.blowdown import run_blowdown
from model.design import solve_design
from output.report import blowdown_summary, design_summary, plot_blowdown, save_csv

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def add_config_args(ap):
    ap.add_argument("--thrust-lbf", type=float)
    ap.add_argument("--pc-psia", type=float, help="chamber pressure (throat is sized)")
    ap.add_argument("--throat-in", type=float, help="fixed throat diameter (Pc is solved from thrust)")
    ap.add_argument("--copv-psia", type=float)
    ap.add_argument("--setpoint-psia", type=float, help="fix regulator setpoint (default 732 psig)")
    ap.add_argument("--solve-setpoint", action="store_true", help="solve the regulator setpoint for thrust and Pc")
    ap.add_argument("--test-stand", action="store_true", help="include the test-stand venturis")
    ap.add_argument("--burn-time", type=float, help="sets propellant loads (with load margin)")
    ap.add_argument("--dry-mass-lbm", type=float, help="vehicle dry mass for the flight sim")
    ap.add_argument("--out", default=str(OUT_DIR))


def config_from_args(a):
    cfg = default_config()
    if a.thrust_lbf:
        cfg.engine.thrust = a.thrust_lbf * LBF
    if a.throat_in:
        cfg.engine.throat_diameter, cfg.engine.chamber_pressure = a.throat_in * INCH, None
    if a.pc_psia:
        cfg.engine.chamber_pressure = a.pc_psia * PSI
    if a.copv_psia:
        cfg.copv.pressure = a.copv_psia * PSI
    if a.setpoint_psia:
        cfg.press.regulator_setpoint = a.setpoint_psia * PSI
    if a.solve_setpoint:
        cfg.press.regulator_setpoint = None
    if a.test_stand:
        cfg.ops.include_venturis = True
    if a.burn_time:
        cfg.ops.burn_time = a.burn_time
    if a.dry_mass_lbm:
        cfg.vehicle.dry_mass = a.dry_mass_lbm * LBM
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--no-blowdown", action="store_true")
    ap.add_argument("--no-flight", action="store_true", help="skip the trajectory after the blowdown")
    a = ap.parse_args()

    cfg = config_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    design = solve_design(cfg)
    text = design_summary(design)
    print(text)

    if not a.no_blowdown:
        print("\nRunning blowdown...")
        res = run_blowdown(design)
        bd = blowdown_summary(res)
        print(bd)
        text += "\n\n" + bd
        print(f"\nplot: {plot_blowdown(res, out / 'blowdown.png')}")
        print(f"csv : {save_csv(res, out / 'blowdown.csv')}")

        if not a.no_flight and not cfg.ops.include_venturis:
            from flight.trajectory import fly_blowdown
            from output.performance_report import flight_figure, flight_summary, save_flight_csv
            fr = fly_blowdown(res)
            fs = flight_summary(fr)
            print("\n" + fs)
            text += "\n\n" + fs
            flight_figure(fr, figsize=(12, 10)).savefig(out / "flight.png", dpi=150)
            print(f"\nplot: {out / 'flight.png'}")
            print(f"csv : {save_flight_csv(fr, out / 'flight.csv')}")

    (out / "summary.txt").write_text(text)
    print(f"text: {out / 'summary.txt'}")


if __name__ == "__main__":
    main()
