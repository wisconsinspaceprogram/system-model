"""
Test-stand hotfire predictions and PDF.

    python run_hotfire.py                          # Flamingo-2, all three tests
    python run_hotfire.py --setpoint-psig 630
    python run_hotfire.py --press-line-id-in 0.18  # smaller press lines; separate PDF with a baseline comparison
    python run_hotfire.py --no-pdf
"""

import argparse
from dataclasses import replace
from pathlib import Path

from config.engines import ENGINES
from config.specs import INCH
from config.stand import TESTS, StandSpec, psig
from model.stand import run_hotfire
from output.test_report import hotfire_summary, make_pdf, save_hotfire_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=list(ENGINES), default="Flamingo-2")
    ap.add_argument("--setpoint-psig", type=float)
    ap.add_argument("--press-line-id-in", type=float, help="press line (flex hose) bore; writes to its own folder")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs" / "hotfire"))
    a = ap.parse_args()
    spec = StandSpec()
    if a.setpoint_psig:
        spec = replace(spec, regulator_setpoint=psig(a.setpoint_psig))
    engine = ENGINES[a.engine]
    if not engine.has_data:
        ap.error(f"{engine.name} is a placeholder with no engine data")
    out, base, suffix = Path(a.out), None, ""
    if a.press_line_id_in:
        base_spec, spec = StandSpec(), replace(spec, flex_d=a.press_line_id_in * INCH)
        suffix = f"_press_line_{a.press_line_id_in:.3f}in"
        out = out / suffix.strip("_")
        if a.setpoint_psig:
            suffix += f"_reg_{a.setpoint_psig:g}psig"
        base = [run_hotfire(engine, t, base_spec) for t in TESTS]
    out.mkdir(parents=True, exist_ok=True)
    results = [run_hotfire(engine, t, spec) for t in TESTS]
    text = hotfire_summary(results)
    print(text)
    tag = f"_reg_{a.setpoint_psig:g}psig" if a.setpoint_psig else ""     # keep default-setpoint files
    if tag and not suffix:
        suffix = tag
    (out / f"hotfire_summary{tag}.txt").write_text(text)
    for r in results:
        save_hotfire_csv(r, out / f"{r.test.name.lower().replace(' ', '_')}{tag}.csv")
    if not a.no_pdf:
        print("pdf :", make_pdf(out / f"{a.engine}_hotfire_predictions{suffix}.pdf", results, engine, spec, print, base))


if __name__ == "__main__":
    main()
