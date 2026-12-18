"""
Detailed NASA CEA engine performance at the solved design point
(replaces the legacy Flight-Calculator "HB engine CEA.py" / "Spaceshot engine CEA.py",
kept verbatim in legacy/flight_calculator/).

    python run_engine.py                    # design point from config/specs.py
    python run_engine.py --pc-psia 450      # any run_model.py config option works
    python run_engine.py --no-sweeps        # skip the T_comb / Isp vs MR plots (~5 s of CEA calls)

Writes outputs/engine_performance.txt and outputs/cea_sweeps.png. Needs rocketcea.
"""

import argparse
from pathlib import Path

from model.design import solve_design
from output.performance_report import cea_sweep_figure, engine_point_summary
from physics.engine_performance import design_engine_point
from run_model import add_config_args, config_from_args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--no-sweeps", action="store_true")
    a = ap.parse_args()
    cfg = config_from_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    design = solve_design(cfg, verbose=False)
    text = engine_point_summary(design_engine_point(design), design)
    print(text)
    (out / "engine_performance.txt").write_text(text)
    print(f"\ntext: {out / 'engine_performance.txt'}")
    if not a.no_sweeps:
        print("Running CEA sweeps...")
        cea_sweep_figure(cfg, design).savefig(out / "cea_sweeps.png", dpi=150)
        print(f"plot: {out / 'cea_sweeps.png'}")


if __name__ == "__main__":
    main()
