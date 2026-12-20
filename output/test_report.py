"""Hotfire plots, text summary, CSV and the multi-page test-prediction PDF (matplotlib only)."""

import datetime
import textwrap
from dataclasses import replace

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from config.specs import INCH, LBF, PSI
from config.stand import (SEQUENCE_WAIT_AS_SUPPLIED, VALVE_OFFSET, HotfireTest, StandSpec, event_time, psig, sequence_events, stand_wait,
                          to_psig)
from model.stand import run_hotfire, stats
from output.report import C_GAS, C_GRID, C_INK, C_INK2, C_IPA, C_LOX, COLOR, _style

PAGE = (11, 8.5)
C_WARN = "#b3261e"


# ---------------------------------------------------------------- text
def hotfire_summary(results):
    out = []
    for r in results:
        s = stats(r)
        out += ["=" * 96, f"{r.test.name}: {r.engine.name}, {r.test.burn_time:g} s burn "
                f"(ideal LOX open time), regulator {to_psig(r.cfg.stand.regulator_setpoint):.0f} psig".center(96),
                "=" * 96, f"  end: {r.end_reason}",
                f"  Pc       start {to_psig(s['pc_start']):6.1f}  settled {to_psig(s['pc_settled']):6.1f}  "
                f"end {to_psig(s['pc_end']):6.1f} psig",
                f"  thrust   start {s['f_start']/LBF:6.0f}  mean {s['f_mean']/LBF:6.0f}  end {s['f_end']/LBF:6.0f} lbf"
                f"   impulse {s['impulse']/LBF:.0f} lbf-s",
                f"  mean flows  LOX {s['mdot_lox']:.3f}  IPA {s['mdot_ipa']:.3f} kg/s   total O/F {s['of']:.3f}",
                f"  mean tanks  LOX {to_psig(s['lox_tank']):.0f}  IPA {to_psig(s['ipa_tank']):.0f} psig during burn",
                f"  propellant left at end: LOX {s['lox_left']:.2f}, IPA {s['ipa_left']:.2f} kg",
                f"  bottle   {to_psig(s['bottle_start']):.0f} -> {to_psig(s['bottle_end']):.0f} psig"]
        out += (["  WARNINGS"] + [f"  ! {w}" for w in r.warnings]) if r.warnings else ["  No warnings."]
        out.append("")
    return "\n".join(out)


def save_hotfire_csv(r, path):
    """Predicted instrument channels [psig, lbf] and flows [kg/s] vs time."""
    keys = [k for k in r.data if k.startswith("pt:")]
    with open(path, "w") as f:
        f.write(",".join(["t_s", "phase", "thrust_lbf"] + [k[3:] + " psig" for k in keys]
                         + ["LOX kg/s", "IPA kg/s", "bottle psig", "reg outlet psig"]) + "\n")
        for i, t in enumerate(r.t):
            f.write(",".join([f"{t:.4f}", r.phase[i], f"{r['thrust'][i]/LBF:.3f}"]
                             + [f"{to_psig(r[k][i]):.3f}" for k in keys]
                             + [f"{r['mdot:lox_tank_exit'][i]:.5f}", f"{r['mdot:ipa_tank_exit'][i]:.5f}",
                                f"{to_psig(r['p:copv'][i]):.2f}", f"{to_psig(r['p:reg_out'][i]):.2f}"]) + "\n")
    return path


# ---------------------------------------------------------------- plots
def _marks(ax, r):
    for act, tgt in (("Open", "IPA Main"), ("Open", "LOX Main"), ("Close", "LOX Main"), ("Close", "IPA Main")):
        t = event_time(r.events, act, tgt)
        if t <= r.t[-1] + 0.5:
            ax.axvline(t, color=C_INK2, lw=0.7, ls=":")


def hotfire_figure(r, figsize=PAGE):
    """Time histories of one test. Dotted lines are the main-valve commands."""
    fig = Figure(figsize=figsize, layout="constrained")
    axs = fig.subplots(4, 2, sharex=True)
    t, lw = r.t, 1.6

    def g(k):
        return to_psig(r[k])

    ax = axs[0, 0]
    ax.plot(t, r["thrust"] / LBF, color=C_INK, lw=lw)
    _style(ax, "Thrust", "lbf")
    ax = axs[0, 1]
    ax.plot(t, g("pt:Chamber"), color=C_INK, lw=lw, label="Chamber")
    ax.plot(t, g("pt:LOX manifold"), color=C_LOX, lw=lw, label="LOX manifold")
    ax.plot(t, g("pt:IPA manifold"), color=C_IPA, lw=lw, label="IPA manifold")
    _style(ax, "Chamber and manifold pressure", "psig")
    ax.legend(fontsize=7, frameon=False)

    for ax, p in ((axs[1, 0], "lox"), (axs[1, 1], "ipa")):
        n = p.upper()
        ax.plot(t, g(f"p:{p}_ullage"), color=C_INK, lw=lw, label="Tank ullage")
        ax.plot(t, g(f"pt:{n} venturi inlet"), color=COLOR[p], lw=lw, label="Venturi inlet")
        ax.plot(t, g(f"pt:{n} venturi throat"), color=COLOR[p], lw=lw, ls="--", label="Venturi throat")
        _style(ax, f"{n} tank and venturi pressure" + ("" if p == "lox" else " (tank not instrumented)"), "psig")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))      # headroom for the legend
        ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")

    ax = axs[2, 0]
    ax.plot(t, r["mdot:lox_tank_exit"], color=C_LOX, lw=lw, label="LOX")
    ax.plot(t, r["mdot:ipa_tank_exit"], color=C_IPA, lw=lw, label="IPA (core + film)")
    _style(ax, "Propellant flow", "kg/s")
    ax.legend(fontsize=7, frameon=False)
    ax = axs[2, 1]
    ax.plot(t, r["m_liquid:ipa"], color=C_IPA, lw=lw, label="IPA")
    _style(ax, "IPA remaining", "kg")
    ax = axs[3, 0]
    ax.plot(t, g("p:copv"), color=C_GAS, lw=lw)
    _style(ax, "Bottle pressure (not instrumented)", "psig")
    ax = axs[3, 1]
    ax.plot(t, g("p:reg_out"), color=C_GAS, lw=lw)
    _style(ax, "Regulator outlet (not instrumented)", "psig")
    for a in axs.flat:
        _marks(a, r)
    for a in axs[3]:
        a.set_xlabel("time from LOX main open [s]  (dotted: main-valve commands)", color=C_INK2, fontsize=8)
    fig.suptitle(f"{r.test.name} - {r.engine.name}, {r.test.burn_time:g} s burn, regulator "
                 f"{to_psig(r.cfg.stand.regulator_setpoint):.0f} psig     End: {r.end_reason}",
                 x=0.01, ha="left", fontsize=10, color=C_WARN if r.depleted else C_INK)
    return fig


# ---------------------------------------------------------------- PDF building blocks
def _page(title, subtitle=""):
    fig = Figure(figsize=PAGE)
    fig.text(0.05, 0.945, title, fontsize=17, weight="bold", color=C_INK)
    if subtitle:
        fig.text(0.05, 0.915, subtitle, fontsize=9, color=C_INK2)
    return fig


def _table(fig, rect, cols, rows, widths, fs=8.2, rh=0.026):
    """Left-aligned text table; rows grow with wrapped lines. Returns the y below it."""
    x0, y, w = rect
    total = sum(widths)
    xs = np.cumsum([0] + list(widths[:-1])) / total * w + x0
    chars = [max(int(wi / total * w * PAGE[0] * 72 / (fs * 0.52)), 4) for wi in widths]

    def draw(row, y, **kw):
        cells = [textwrap.wrap(str(c), n) or [""] for c, n in zip(row, chars)]
        for x, c in zip(xs, cells):
            fig.text(x, y, "\n".join(c), fontsize=fs, va="top", linespacing=1.15, **kw)
        return y - rh - (max(map(len, cells)) - 1) * fs * 1.2 / 72 / PAGE[1]

    def rule(y, c=C_GRID):
        fig.add_artist(Line2D([x0, x0 + w], [y, y], color=c, lw=0.7, transform=fig.transFigure))
    y = draw(cols, y, weight="bold", color=C_INK)
    rule(y + 0.006, C_INK2)
    for r in rows:
        y = draw(r, y, color=C_INK)
        rule(y + 0.006)
    return y


def _bullets(fig, x, y, items, width=135, fs=9.0, gap=0.010):
    for it in items:
        lines = textwrap.wrap(it, width)
        fig.text(x, y, "•", fontsize=fs, va="top", color=C_INK)
        fig.text(x + 0.013, y, "\n".join(lines), fontsize=fs, va="top", color=C_INK, linespacing=1.2)
        y -= len(lines) * fs * 1.4 / 72 / PAGE[1] + gap
    return y


# ---------------------------------------------------------------- P&ID
def pid_figure(cfg, engine):
    s = cfg.stand
    fig = _page("Test stand P&ID", "Schematic as modeled, not to scale. Filled valves and relief branches are closed "
                "during the hotfire. Green GN2, blue LOX, orange IPA.")
    ax = fig.add_axes((0.03, 0.03, 0.94, 0.87))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 15)
    ax.axis("off")

    def line(pts, c, lw=2.0):
        ax.plot(*zip(*pts), color=c, lw=lw, solid_capstyle="round", zorder=1)

    def label(x, y, t, fs=7.0, ha="center"):
        ax.text(x, y, t, fontsize=fs, ha=ha, va="center", color=C_INK, zorder=5)

    def valve(x, y, c, t="", dx=0.0, dy=0.55, closed=False, vertical=False, fs=7.0, ha="center"):
        for p in ([(-.32, -.2), (-.32, .2), (0, 0)], [(.32, -.2), (.32, .2), (0, 0)]):
            q = [(x + (b if vertical else a), y + (a if vertical else b)) for a, b in p]
            ax.add_patch(Polygon(q, fc=c if closed else "white", ec=c, lw=1.2, zorder=3))
        label(x + dx, y + dy, t, fs, ha)

    def inst(x, y, t, tap):
        line([tap, (x, y)], C_INK2, 0.8)
        ax.add_patch(Circle((x, y), 0.34, fc="white", ec=C_INK, lw=1.1, zorder=4))
        label(x, y, t, 6.5)

    def relief(x, y, base, t, dx=0.0, dy=0.0, ha="center"):
        line([base, (x, y)], C_GAS, 1)
        ax.add_patch(Polygon([(x - .2, y - .18), (x + .2, y - .18), (x, y + .18)], fc="white", ec=C_GAS, zorder=4))
        label(x + dx, y + dy, t, 6.3, ha)

    def box(x, y, w, h, t, c, fs=7.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc="white", ec=c, lw=1.6, zorder=3))
        label(x, y, t, fs)

    def leg(x_valve, x_hose, x_check, sgn):
        valve(x_valve, 12.6, C_GAS, f"press valve\nCv {s.press_valve_cv:g}", dy=-0.6, fs=6.3)
        xx = np.linspace(x_hose - .6, x_hose + .6, 60)
        ax.plot([xx[0], xx[-1]], [12.6, 12.6], color="white", lw=4, zorder=2)
        ax.plot(xx, 12.6 + 0.16 * np.sin(np.linspace(0, 8 * np.pi, 60)), color=C_GAS, lw=1.6, zorder=3)
        label(x_hose, 13.05, "flex hose", 6.3)
        ax.add_patch(Polygon([(x_check - sgn * .25, 12.35), (x_check - sgn * .25, 12.85), (x_check + sgn * .25, 12.6)],
                             fc="white", ec=C_GAS, zorder=3))
        label(x_check, 13.05, "check", 6.3)

    # ---- pressurant
    xi, xl = 4.2, 16.5
    line([(1.4, 14), (10.2, 14), (10.2, 12.6)], C_GAS)
    box(1.4, 13.5, 1.7, 2.0, "GN2 bottle\nsize 200, 44 L\n2265 psig", C_GAS, 6.8)
    box(4.2, 14, 1.6, 0.75, "Aqua 873\nregulator", C_GAS)
    relief(6.6, 14.65, (6.6, 14), "RV 900 psi (Apollo, high flow)", dx=0.4, ha="left")
    line([(xi, 12.6), (xl, 12.6)], C_GAS)
    label(10.2, 12.2, "split tee", 6.3)
    leg(8.9, 7.3, 5.8, -1)
    leg(11.5, 13.1, 14.6, 1)

    # ---- IPA tank top
    line([(xi, 12.6), (xi, 10.4)], C_GAS)
    relief(2.5, 11.9, (xi, 11.9), "RV 900 psi\n(Aqua 504)", dx=-0.4, ha="right")
    line([(3.7, 10.4), (3.7, 10.95), (1.5, 10.95)], C_GAS, 1)
    valve(2.1, 10.95, C_GAS, "IPA tank vent (NC)", closed=True, dy=-0.4, fs=6.3)
    # ---- LOX tank top
    line([(xl, 12.6), (xl, 10.4)], C_GAS)
    line([(xl, 12.6), (xl, 14.2)], C_GAS, 1)
    label(xl + 0.15, 12.75, "vent tee", 6.3, "left")
    valve(xl, 13.7, C_GAS, "LOX tank vent (NC)", closed=True, vertical=True, dx=0.35, dy=0.0, fs=6.3, ha="left")
    inst(xl - 1.3, 11.3, "TC", (xl, 10.9))
    line([(xl, 11.4), (xl + 3.4, 11.4)], C_GAS, 1)
    label(xl + 0.15, 11.7, "4-way", 6.3, "left")
    relief(xl + 2.0, 12.1, (xl + 2.0, 11.4), "RV 900 psi\n(Aqua 504)", dy=0.5)
    inst(xl + 3.4, 11.4, "PT", (xl + 3, 11.4))
    # ---- tanks
    box(xi, 9.4, 1.8, 2.0, f"IPA tank\n{s.ipa_tank_volume*1e3:.0f} L\n{s.ipa_fill*100:.0f}% full", C_IPA)
    box(xl, 9.4, 2.4, 2.0, f"LOX tank\n{s.lox_tank_volume*1e3:.0f} L\n{s.lox_fill*100:.0f}% full", C_LOX)

    # ---- feeds
    def feed(x, sgn, c, n, throat, cv):
        """sgn points away from the engine."""
        ha_in, ha_out = ("left", "right") if sgn < 0 else ("right", "left")
        xe = 10.4 + sgn * 1.3
        line([(x, 8.4), (x, 3.0), (xe, 3.0)], c)
        y_bend, y_fill = (7.45, 7.95) if n == "LOX" else (7.95, 7.35)
        label(x - sgn * 0.3, y_bend, "smooth 90° bend", 6.3, ha_in)
        line([(x, y_fill), (x + sgn * 1.8, y_fill)], c, 1)
        valve(x + sgn * 1.4, y_fill, c, "fill (NC)" if n == "LOX" else "fill, dump (NC)", closed=True, dy=-0.4, fs=6.3)
        inst(x + sgn * 1.2, 6.5, "TC", (x, 6.5))
        ax.add_patch(Polygon([(x - .3, 6.1), (x + .3, 6.1), (x + .12, 5.6), (x + .3, 5.0), (x - .3, 5.0),
                              (x - .12, 5.6)], fc="white", ec=c, lw=1.3, zorder=3))
        inst(x + sgn * 1.2, 5.75, "PT", (x, 6.0))
        inst(x + sgn * 1.2, 5.0, "PT", (x, 5.6))
        label(x + sgn * 1.7, 5.75, "inlet", 6.3, ha_out)
        label(x + sgn * 1.7, 5.0, "throat", 6.3, ha_out)
        label(x - sgn * 0.5, 5.6, f"venturi\n{throat}", 6.5, ha_in)
        valve(x, 4.0, c, f"{n} main\nCv {cv:g}", vertical=True, dx=-sgn * 0.45, dy=0, ha=ha_in)
        label((x + xe) / 2, 3.25, "hardline, two 90° bends", 6.3)

    feed(xi, -1, C_IPA, "IPA", "5/16 in", s.ipa_main_cv)
    feed(xl, 1, C_LOX, "LOX", "9/32 in", s.lox_main_cv)
    box(10.4, 3.0, 2.6, 0.9, "injector manifold", C_INK)
    inst(8.3, 2.1, "PT", (9.2, 2.7))
    inst(12.5, 2.1, "PT", (11.6, 2.7))
    label(8.3, 1.55, "IPA manifold", 6)
    label(12.5, 1.55, "LOX manifold", 6)
    ax.add_patch(Polygon([(9.5, 2.5), (11.3, 2.5), (11.3, 1.5), (10.7, 1.0), (11.2, 0.2), (9.6, 0.2), (10.1, 1.0),
                          (9.5, 1.5)], fc="#f4f3f0", ec=C_INK, lw=1.6, zorder=2))
    label(10.4, 1.95, f"{engine.name}\n2x PT, 3x TC", 6.8)
    label(12.9, 0.5, "load cell: thrust", 6.8)
    return fig


# ---------------------------------------------------------------- sensitivities
def _setpoint_sweep(engine, spec, setpoints):
    """Settled operating point of a 3 s run (short enough to avoid IPA depletion)."""
    out = []
    for sp in setpoints:
        r = run_hotfire(engine, HotfireTest("sweep", 3.0), replace(spec, regulator_setpoint=psig(sp)), dt_out=0.02)
        s = stats(r)
        out.append((sp, to_psig(s["pc_settled"]), s["f_end"] / LBF, to_psig(r["p:lox_ullage"][r.burning][-1]),
                    to_psig(r["p:chamber"][r.burning].max())))
    return out


def _line_sweep(engine, spec, scales=(1, 2, 4)):
    out = []
    for k in scales:
        sp = replace(spec, prevalve_length=spec.prevalve_length * k)
        s = stats(run_hotfire(engine, HotfireTest("sweep", 3.0), sp, dt_out=0.02))
        out.append((k, to_psig(s["pc_settled"]), s["f_end"] / LBF, s["of"]))
    return out


def ipa_budget(r):
    """IPA drawn in each phase [kg]."""
    m, out = r["m_liquid:ipa"], {}
    for ph in ("IPA lead", "burn", "IPA lag"):
        i = np.flatnonzero(r.phase == ph)
        out[ph] = float(m[i[0]] - m[i[-1]]) if len(i) else 0.0
    return out


def comparison_page(results, baseline, line_name):
    """Small press lines against the baseline stand."""
    fig = _page(f"Press line comparison: {line_name} against {baseline[0].cfg.stand.flex_d/INCH:.3f} in ID",
                f"Regulator: small lines {to_psig(results[0].cfg.stand.regulator_setpoint):.0f} psig, 1/2 in lines "
                f"{to_psig(baseline[0].cfg.stand.regulator_setpoint):.0f} psig. Same sequence.")
    rows = []
    for r, b in zip(results, baseline):
        for lbl, x in (("1/2 in", b), ("small", r)):
            s, m = stats(x), x.burning
            rows.append((x.test.name, lbl, f"{to_psig(s['pc_start']):.0f} / {to_psig(s['pc_settled']):.0f}",
                         f"{s['f_mean']/LBF:.0f}", f"{s['of']:.2f} / {x['of_total'][m].max():.2f}",
                         f"{to_psig(s['lox_tank']):.0f} / {to_psig(s['ipa_tank']):.0f}",
                         f"{x['hose_dp:lox'][m][-1]/PSI:.0f} / {x['hose_dp:ipa'][m][-1]/PSI:.0f}",
                         f"{x['hose_dp:ipa'].max()/PSI:.0f}", f"{s['ipa_left']:.2f}"))
    _table(fig, (0.05, 0.875, 0.90),
           ("Test", "Lines", "Pc start / settled", "Mean thrust (lbf)", "O/F mean/peak", "Tanks LOX/IPA",
            "End dP LOX/IPA", "Peak IPA dP", "IPA left (kg)"), rows,
           (.7, .7, 1.2, 1, 1.1, 1.3, 1.5, 1, .8), fs=8.5, rh=0.031)
    r, b = results[-1], baseline[-1]
    axs = [fig.add_axes(p) for p in ((.07, .08, .25, .33), (.40, .08, .25, .33), (.73, .08, .25, .33))]
    axs[0].plot(b.t, to_psig(b["p:chamber"]), color=C_INK2, lw=1.4, ls="--", label="1/2 in")
    axs[0].plot(r.t, to_psig(r["p:chamber"]), color=C_INK, lw=1.6, label="small")
    _style(axs[0], f"{r.test.name} chamber pressure", "psig")
    for p in ("lox", "ipa"):
        axs[1].plot(b.t, to_psig(b[f"p:{p}_ullage"]), color=COLOR[p], lw=1.3, ls="--", label=f"{p.upper()}, 1/2 in")
        axs[1].plot(r.t, to_psig(r[f"p:{p}_ullage"]), color=COLOR[p], lw=1.6, label=f"{p.upper()}, small")
        axs[2].plot(r.t, r[f"hose_dp:{p}"] / PSI, color=COLOR[p], lw=1.6, label=p.upper())
    _style(axs[1], f"{r.test.name} tank pressure", "psig")
    _style(axs[2], f"{r.test.name} press line dP (small)", "psi")
    for ax in axs:
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel("time from LOX main open [s]", fontsize=8, color=C_INK2)
        _marks(ax, r)
    warn = [w for w in results[-1].warnings if "press line" in w or "O/F peaks" in w or "injector dP" in w]
    _bullets(fig, 0.055, 0.56, [f"{r.test.name}: {w}." for w in warn], 135, 8.5, 0.006)
    return fig


# ---------------------------------------------------------------- PDF
def make_pdf(path, results, engine, spec=None, log=lambda s: None, baseline=None):
    spec = spec or StandSpec()
    cfg = results[0].cfg
    small_line = spec.flex_d < StandSpec().flex_d - 1e-6
    line_name = f"{spec.flex_d/INCH:.3f} in ID press lines"
    sp0 = round(to_psig(spec.regulator_setpoint))
    sweep = _setpoint_sweep(engine, spec, tuple(sp0 + d for d in ((0, 50, 70, 100, 150) if small_line
                                                                  else (-30, -10, 0, 10, 30))))
    log("Setpoint sweep done")
    lines = _line_sweep(engine, spec)
    log("Line-length sweep done")
    sps, pcs = [x[0] for x in sweep], [x[1] for x in sweep]
    sp500 = float(np.interp(500, pcs, sps))
    sp_now = to_psig(spec.regulator_setpoint)

    with PdfPages(path) as pdf:
        # ---- summary
        fig = _page(f"{engine.name} hotfire test predictions" + (f" - {line_name}" if small_line else ""),
                    f"WISP test stand, LOX/IPA. Generated {datetime.date.today():%Y-%m-%d} by system-model. "
                    "Pressures are psig unless stated. Pre-test predictions, not validated on this stand.")
        rows = []
        for r in results:
            s = stats(r)
            rows.append((r.test.name, f"{r.test.burn_time:g} s",
                         f"{to_psig(s['pc_start']):.0f} / {to_psig(s['pc_settled']):.0f}",
                         f"{s['f_mean']/LBF:.0f}", f"{s['impulse']/LBF:.0f}",
                         f"{s['mdot_lox']:.2f} / {s['mdot_ipa']:.2f}", f"{s['of']:.2f}", f"{s['ipa_left']:.2f}",
                         f"IPA out in {r.phase[-1].replace('IPA ', '')}" if r.depleted else "Completes"))
        y = _table(fig, (0.05, 0.875, 0.90),
                   ("Test", "Burn", "Pc start / settled", "Mean thrust (lbf)", "Impulse (lbf-s)",
                    "LOX / IPA (kg/s)", "Total O/F", "IPA left (kg)", "Outcome"), rows,
                   (1, .8, 1.5, 1.4, 1.3, 1.4, 1, 1.1, 1.4), fs=9, rh=0.034)
        fig.text(0.05, y - 0.012, f"Regulator {sp_now:.0f} psig. Burn = ideal (instant-valve) LOX open time. Values for a "
                 "depleted test cover only the time before depletion.", fontsize=8.5, color=C_INK2)
        y -= 0.065
        fig.text(0.05, y, "Key findings and assumptions", fontsize=12, weight="bold", color=C_WARN)
        dep = [r for r in results if r.depleted]
        b1 = ipa_budget(results[0])
        usable = cfg.ipa_tank.load * (1 - cfg.ops.residual_fraction)
        items = []
        for r in dep:
            text = f"{r.test.name}: {r.end_reason}. "
            if r.phase[-1] == "burn":
                text += "LOX is still flowing, so this is an oxidizer-rich shutdown hazard. Do not run as sequenced."
            elif r.phase[-1] == "IPA lag":
                left = r["m_liquid:ipa"][r.burning][-1]
                text += f"The burn itself completes with {left:.2f} kg of IPA left at LOX close. "
                if event_time(r.events, "Close", "IPA Main") - r.t[-1] < 0.05:
                    text += ("The lag uses all usable IPA just as the IPA main closes: no margin, and GN2 may reach the "
                             "injector.")
                else:
                    text += ("The lag cannot finish on liquid: GN2 would follow the IPA through the injector until the IPA "
                             "main closes.")
            items.append(text)
        if small_line:
            r = results[0]
            of, tb, pc = r["of_total"][r.burning], r.t[r.burning], r["p:chamber"][r.burning]
            stiff = ((r["p:ipa_manifold"][r.burning] - pc) / pc).min()
            ipa0 = to_psig(r["p:ipa_ullage"][r.burning][0])
            items.append(f"Oxidizer-rich start: the IPA lead pulls the IPA tank to {ipa0:.0f} psig by LOX open because the small "
                         f"line cannot refill it. Modeled total O/F peaks at {of.max():.1f} and stays above 1.5 until "
                         f"t = {tb[of > 1.5][-1] if (of > 1.5).any() else 0:.2f} s; IPA injector dP/Pc falls to {stiff*100:.1f}%. The lead flow is likely "
                         "overestimated (no manifold fill), and the CEA tables stop at O/F 2.5, so treat the peak as "
                         "indicative.")
        items += [
            "The sequence leaves the IPA main open before and after the burn. With the chamber at ambient pressure, IPA flows "
            f"far faster than during the burn: {results[0].test.name} uses {b1['IPA lead']:.2f} kg in the lead, "
            f"{b1['burn']:.2f} kg in the burn and {b1['IPA lag']:.2f} kg in the lag, of {usable:.1f} kg usable. Manifold "
            "fill is not modeled, so the lead figure may be high.",
            f"At {sp_now:.0f} psig, settled Pc (3 s run) is predicted at {np.interp(sp_now, sps, pcs):.0f} psig, against the 500 psig "
            f"target and the 450-500 psig tested range. About {sp500:.0f} psig gives 500 psig with the "
            f"{spec.prevalve_length:g} m pre-valve feedline (see the sensitivities page).",
            f"Burn times are ideal open times with instant valves. The supplied {SEQUENCE_WAIT_AS_SUPPLIED:g} s wait puts the "
            "LOX open and close commands 1.5 s apart; with about 0.6 s valve travel the team treats this as an ideal 2 s. "
            "Stand waits: " + ", ".join(f"{r.test.name} {stand_wait(r.test.burn_time):g} s" for r in results) + ".",
            "GN2 Main commands both press valves, which stay open through the burn. Purges are not modeled.",
            *([f"{line_name} replace the two 0.9 m flex hoses; all other hardware is unchanged. The 0.180 in size is 1/4 in "
               "OD x 0.035 in wall tube. See the next page for the comparison with the 1/2 in lines."] if small_line else []),
            "All relief valves are set to 900 psi and tank MAWP is at least 1500 psi. Per the team, the high-flow RV can handle "
            "a failed-open regulator (not evaluated by this model)."]
        _bullets(fig, 0.055, y - 0.03, items, 130)
        pdf.savefig(fig)

        if baseline:
            pdf.savefig(comparison_page(results, baseline, line_name))

        pdf.savefig(pid_figure(cfg, engine))

        # ---- components
        fig = _page("Component specifications",
                    "[U] provided by the team, [C] existing model data, [P] placeholder to be measured")
        ps, i = cfg.press, cfg.injector

        def length(m):
            return f"{m:.2f} m ({m/INCH:.0f} in)"
        rows = [
            ("GN2 bottle", f"Airgas size 200, {spec.bottle_volume*1e3:.0f} L, {to_psig(spec.bottle_pressure):.0f} psig, ~230 "
             f"scf, fresh each test; {to_psig(cfg.copv.pressure):.0f} psig after tank pre-press (computed)", "U"),
            ("Regulator", f"Aqua 873, Cv {ps.regulator_cv}, setpoint {sp_now:.0f} psig, " + (
                f"droop {spec.calibration.regulator_droop_psi_per_lps:g} psi per L/s of N2 (regulator and press lines, "
                "fitted to the 10-24-26 cold flows)" if spec.calibration.regulator_droop_psi_per_lps
                else "droop from Aqua flow chart") + ", 35 psi rise per 1000 psi inlet drop",
             "U / CF" if spec.calibration.regulator_droop_psi_per_lps else "U / C"),
            ("High-flow RV", "Apollo 523DCDKMAA0900, 1/2 in, CRN 0G8547.5C, 900 psi", "U"),
            ("Low-flow RVs (tanks)", "Aqua 504, 900 psi", "U"),
            ("Press valves (2)", f"McMaster / Keckley 1/2 in class 900 2220 WOG, Cv {spec.press_valve_cv}", "U"),
            ("Flex hoses (2)", f"{spec.flex_d/INCH:.3f} in ID, smooth; length {length(spec.flex_length)}", "U" if not small_line else "bore assumed"),
            ("Check valve, IPA", f"Strataflo 3695RB, Cv {ps.ipa_check_valve.cv}, crack "
             f"{ps.ipa_check_valve.crack_pressure/PSI:.1f} psi", "C"),
            ("Check valve, LOX", f"Ham-Let H-410-SS, Cv {ps.lox_check_valve.cv}, crack "
             f"{ps.lox_check_valve.crack_pressure/PSI:.2f} psi", "C"),
            ("Pressurant fittings", "1/2 in NPT tees, 0.50 in bore; no LOX diffuser", "bore P"),
            ("LOX tank", f"{spec.lox_tank_volume*1e3:.0f} L, {spec.lox_tank_id/INCH:.1f} in ID, "
             f"{spec.lox_fill*100:.0f}% full = {cfg.lox_tank.load:.1f} kg", "CF (cold-flow blowdowns)"),
            ("IPA tank", f"{spec.ipa_tank_volume*1e3:.0f} L, {spec.ipa_tank_id/INCH:.1f} in ID, 2% ullage = "
             f"{cfg.ipa_tank.load:.2f} kg", "U, approx."),
            ("Feed line before valve", f"0.442 in ID, one 90° bend at 3 in radius, length {length(spec.prevalve_length)}",
             "U, approx."),
            ("Venturis", "0.5 in inlet; LOX 9/32 in throat, Cd 0.964; IPA 5/16 in, Cd 0.989", "U / C"),
            ("Main run valves", f"LOX Avco 1100 1/2 in, Cv {spec.lox_main_cv:g}; IPA Keckley 1/2 in, "
             f"Cv {spec.ipa_main_cv:g}", "U"),
            ("Hardline after valve", f"0.442 in ID, two 90° bends at 3D; LOX {length(spec.lox_hardline_length)}, IPA "
             f"{length(spec.ipa_hardline_length)}; no height drop", "U / bend P"),
            ("Fill / dump ports", "LOX fill tee at tank outlet; IPA 4-way fill and dump tee after bend; closed", "U"),
            ("Tank vents", "LOX vent on tank-top tee; IPA vent on separate tank-top port; closed", "U")]
        _table(fig, (0.05, 0.885, 0.90), ("Component", "Specification", "Source"), rows, (2, 6.2, 1.8), fs=8, rh=0.028)
        pdf.savefig(fig)

        # ---- engine and instrumentation
        fig = _page("Engine and instrumentation")
        rows = [("Engine", f"{engine.name}, LOX / IPA, film cooled"),
                ("Throat / expansion ratio", f"{engine.throat_diameter/INCH:.3f} in / {engine.expansion_ratio:g}"),
                ("Chamber / contraction ratio", f"{engine.chamber_diameter/INCH:.1f} in dia. / {engine.contraction_ratio():.2f}"),
                ("Injector LOX", f"{i.ox_holes} x {i.ox_d*1e3:.2f} mm, Cd {i.ox_cd:.3f}"),
                ("Injector IPA core", f"{i.fuel_holes} x {i.fuel_d*1e3:.2f} mm, Cd {i.fuel_cd:.3f}"),
                ("Injector IPA film", f"{i.film_holes} x {i.film_d*1e3:.2f} mm, Cd {i.film_cd:.3f}"),
                ("c* efficiency", f"{engine.eta_cstar:g} on CEA c* at core O/F (post-test check)"),
                ("Thrust", "CEA equilibrium C_F x Pc(t) x throat area, ambient 14.7 psia"),
                ("Reference", "Design 500 psig, 1000 lbf; tested 450-500 psig; longest burn 8 s")]
        y = _table(fig, (0.05, 0.89, 0.90), ("Item", "Value"), rows, (2, 6), fs=9, rh=0.031)
        fig.text(0.05, y - 0.05, "Instrumentation", fontsize=13, weight="bold", color=C_INK)
        rows = [("LOX tank top", "PT, TC", "Pressure"),
                ("LOX and IPA tank bottom", "2 TC (feed-line tees)", "Not predicted"),
                ("LOX / IPA venturi inlet and throat", "4 PT", "Static pressure"),
                ("LOX / IPA manifold", "2 PT", "Pressure"),
                ("Combustion chamber", "2 PT, 3 TC", "Pressure only"), ("Engine mount", "Load cell", "Thrust")]
        y = _table(fig, (0.05, y - 0.08, 0.90), ("Location", "Sensor", "Predicted here"), rows, (3, 2, 2), fs=9, rh=0.031)
        _bullets(fig, 0.055, y - 0.03, [
            "No PT on the IPA tank, regulator outlet or bottle: those traces are predicted but cannot be compared directly "
            "with data. IPA tank pressure has to be inferred from the IPA venturi inlet PT.",
            "Engine thermal predictions are out of scope (separate model)."])
        pdf.savefig(fig)

        # ---- tests, sequence, sensitivities
        fig = _page("Test specifications, sequence and sensitivities")
        ev = sequence_events(results[0].test.burn_time)
        rows = [(f"{t:+.2f}", f"{a} {g}") for t, a, g in ev if a != "Poll"]
        y = _table(fig, (0.05, 0.885, 0.28), ("t (s)", f"{results[0].test.name} model event"), rows, (1, 3), fs=8.5, rh=0.031)
        shifts = ", ".join(f"{r.test.burn_time - results[0].test.burn_time:+g} s ({r.test.name})" for r in results[1:])
        fig.text(0.05, y - 0.005, "IDEALIZED TIMES, NOT STAND COMMANDS.\nt = 0 at LOX main open. With ~0.6 s valve travel,\n"
                 f"stand commands from LOX main close onward\nare {VALVE_OFFSET:g} s earlier than listed.\n"
                 f"Model events from LOX main close shift by\n{shifts}.",
                 fontsize=8, va="top", color=C_INK2)
        rows = [(r.test.name, f"{r.test.burn_time:g} s", f"{stand_wait(r.test.burn_time):g} s",
                 f"{event_time(r.events, 'Close', 'IPA Main') - event_time(r.events, 'Open', 'IPA Main'):.2f} s",
                 f"{sp_now:.0f}", f"{to_psig(spec.target_tank):.0f} (flowing)", "14.7 psia") for r in results]
        y = _table(fig, (0.40, 0.885, 0.55), ("Test", "LOX open", "Stand wait", "IPA open", "Reg / pre-press", "Target tanks", "Ambient"),
                   rows, (.8, 1, 1.2, 1, 1.6, 1.4, 1.1), fs=8, rh=0.03)
        fig.text(0.40, y - 0.03, "Regulator setpoint sensitivity (3 s run)", fontsize=10.5, weight="bold")
        rows = [(f"{a:g}", f"{b:.0f}", f"{c:.0f}", f"{d:.0f}", f"{e:.0f}") for a, b, c, d, e in sweep]
        y = _table(fig, (0.40, y - 0.055, 0.55), ("Setpoint", "Settled Pc", "Thrust (lbf)", "LOX tank, end", "Peak Pc"),
                   rows, (1, 1, 1, 1.2, 1), fs=8.5, rh=0.03)
        fig.text(0.40, y - 0.012, f"Interpolated setpoint for 500 psig Pc: {sp500:.0f} psig.", fontsize=8.5, color=C_INK2)
        fig.text(0.40, y - 0.06, f"Pre-valve feedline length sensitivity ({sp_now:.0f} psig)", fontsize=10.5,
                 weight="bold")
        _table(fig, (0.40, y - 0.085, 0.55), ("Length (m)", "Settled Pc", "Thrust (lbf)", "Total O/F"),
               [(f"{k * spec.prevalve_length:g}", f"{p:.0f}", f"{f:.0f}", f"{o:.2f}") for k, p, f, o in lines], (1.2, 1, 1, 1), fs=8.5, rh=0.03)
        pdf.savefig(fig)

        for r in results:
            pdf.savefig(hotfire_figure(r))

        # ---- notes
        fig = _page("Model limits and notes")
        _bullets(fig, 0.055, 0.89, [
            "Startup and shutdown: valves move instantly and combustion starts and stops instantly with the LOX main. No valve "
            "stroke, line or manifold fill, ignition delay, chamber fill or tail-off. The first moments of every trace are not "
            "quantitative, and the early Pc peak is an upper estimate.",
            "IPA lead and lag: the chamber is at ambient with the manifolds already full. Actual lead flow is limited by "
            "manifold fill. Actual lag flow depends on chamber tail-off.",
            "After IPA depletion nothing is modeled: the trace stops at the 2% residual.",
            "Propellant properties are constant: LOX 1141 kg/m3 (about 90 K), IPA 786 kg/m3 (other properties near 293 K). "
            "Nominal inlets are 90 K and 300 K. CEA uses its default reactant enthalpies.",
            "Pressurant: ideal gas, adiabatic bottle and ullages, warm (300 K) ullage at the start. Cold LOX can cool or "
            "condense ullage gas, so LOX tank pressure can be lower and gas use higher than shown.",
            "Tank pre-press is assumed isothermal from the same fresh bottle, and tanks start at the regulator setpoint.",
            "The regulator setpoint is referenced to the bottle pressure after pre-press. " + (
                "Injector Cd, feed-line losses, regulator droop and the LOX tank volume are fitted to the 10-24-26 cold "
                "flows (water); the droop is extrapolated from 70-490 psig lock-up to the hotfire setpoint."
                if spec.calibration.regulator_droop_psi_per_lps else
                "The droop curve is digitized from a manufacturer chart."),
            "Venturi PTs are static pressures; manifold and tank PTs are treated as stagnation.",
            f"Investigate post-test: c* efficiency of {engine.eta_cstar:g} and whether it was measured at core or total O/F; CEA equilibrium "
            "C_F against measured thrust.",
            "Low-Pc flag: raised if frozen expansion gives p_exit below 0.4 p_amb, where the nozzle may separate.",
            "Hardline bend radius, NPT bore, tank outlet loss and TC probe size are placeholders. Tank "
            "volumes and diameters are approximate.",
            "Purges, pyro, tank venting, fill/dump ports and relief flow are not modeled. The engine is rigid with no thermal "
            "model."], 130, 9.5)
        pdf.savefig(fig)
    return path
