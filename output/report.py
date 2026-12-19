"""Text reports (design summary, pressure ladders) and blowdown plots / CSV."""

import csv
from pathlib import Path

from matplotlib.figure import Figure

from config.specs import INCH, LBF, P_ATM, PSI, relief_settings
from physics.elements import circle_area
from physics.regulator_charts import Aqua873Droop, VolumeFlowDroop
from model.system import PROPS

# Fixed entity colors (reference categorical palette, slots 1-3) - identical in every panel
C_LOX, C_IPA, C_GAS = "#2a78d6", "#eb6834", "#1baf7a"
C_INK, C_INK2, C_GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"lox": C_LOX, "ipa": C_IPA}


# ---------------------------------------------------------------- text
def pressure_ladder(sol, elements):
    lines = [f"  {'element':28s} {'p_in':>9s} {'dp':>8s} {'p_out':>9s} {'mdot':>8s}  notes",
             f"  {'':28s} {'[psia]':>9s} {'[psi]':>8s} {'[psia]':>9s} {'[kg/s]':>8s}"]
    for e in elements:
        s = sol.element_state(e.name)
        note = []
        if "velocity" in s:
            note.append(f"v={s['velocity']:.1f} m/s")
        if "mach" in s:
            note.append(f"M={s['mach']:.3f}")
        if "p_throat" in s:
            note.append(f"throat {s['p_throat']/PSI:.1f} psia, venturi dP {s['dp_measured']/PSI:.1f} psi, "
                        f"recovery {s['recovery']*100:.0f}%")
        if "mode" in s:
            note.append(f"{s['mode']}, capacity {s['capacity']:.3f} kg/s")
        if "thrust" in s:
            note.append(f"F={s['thrust']/LBF:.1f} lbf, MR={s['mixture_ratio']:.3f}, Isp={s['isp']:.1f} s")
        lines.append(f"  {e.name:28s} {s['p_up']/PSI:9.2f} {s['dp']/PSI:8.2f} {s['p_dn']/PSI:9.2f} "
                     f"{s['mdot']:8.4f}  {', '.join(note)}")
    return "\n".join(lines)


def design_summary(d):
    eng, sol, sysm, cfg = d.engine, d.solution, d.system, d.cfg
    noz = sol.element_state("nozzle")
    config = "TEST STAND (with venturis)" if sysm.has_venturis else "FLIGHT VEHICLE"
    out = ["=" * 96, f"T-0 DESIGN POINT - {config}".center(96), "=" * 96,
           "Engine (CEA)",
           f"  thrust            {d.thrust/LBF:10.2f} lbf   (target {cfg.engine.thrust/LBF:.1f})",
           f"  chamber pressure  {d.chamber_pressure/PSI:10.2f} psia   ({(d.chamber_pressure-P_ATM)/PSI:.2f} psig)",
           f"  mixture ratio     {d.mixture_ratio:10.4f}       (set by injector/feed hardware, "
           f"{'incl.' if cfg.engine.mr_includes_film else 'excl.'} film)",
           f"  throat diameter   {eng.throat_diameter/INCH:10.4f} in   (A_t = {eng.throat_area*1e4:.3f} cm^2)",
           f"  c* (CEA, ideal)   {noz['cstar']:10.1f} m/s   eta_c* = {cfg.engine.eta_cstar}",
           f"  C_F               {noz['cf']:10.4f}       eps = {cfg.engine.expansion_ratio}",
           f"  Isp               {noz['isp']:10.1f} s",
           f"  T_comb            {noz['t_comb']:10.0f} K",
           f"  mdot total        {sol.flow('nozzle'):10.4f} kg/s  (LOX {sol.flow('lox_injector'):.4f}, "
           f"IPA core {sol.flow('ipa_injector_core'):.4f}, film {sol.flow('ipa_injector_film'):.4f})",
           "Pressurization" if cfg.press.regulator_setpoint is not None else "Backsolved pressurization",
           f"  regulator setpoint {d.regulator_setpoint/PSI:9.2f} psia   ({(d.regulator_setpoint-P_ATM)/PSI:.1f} psig, "
           f"{'fixed' if cfg.press.regulator_setpoint is not None else 'solved'}; zero-flow outlet with inlet at COPV "
           f"fill pressure)",
           f"  regulator outlet   {sol.pressure('reg_out')/PSI:9.2f} psia   at T-0 flow (droop "
           f"{sol.element_state('regulator')['droop']/PSI:.1f} psi)",
           *[f"  {p.upper()} ullage        {d.ullage_pressure[p]/PSI:9.2f} psia   "
             f"load {d.loads[p]:.2f} kg, ullage {100*(1 - d.loads[p]/sysm.liquid(p).rho/sysm.tank(p).volume):.0f}% "
             f"of {sysm.tank(p).volume*1e3:.2f} L ({sysm.tank(p).volume/circle_area(sysm.tank(p).inner_diameter)/INCH:.1f} in "
             f"long at {sysm.tank(p).inner_diameter/INCH:.3f} in ID)"
             for p in PROPS],
           f"  team ballpark      setpoint {cfg.press.flight_setpoint_estimate/PSI:.1f} psia, tanks "
           f"{cfg.press.flight_tank_estimate/PSI:.1f} psia during the burn "
           f"({(cfg.press.flight_setpoint_estimate - P_ATM)/PSI:.0f} / {(cfg.press.flight_tank_estimate - P_ATM)/PSI:.0f} "
           f"psig; tanks and routing not final)",
           f"  COPV              {cfg.copv.pressure/PSI:9.1f} psia, {cfg.copv.temperature:.0f} K, "
           f"{cfg.copv.volume*1e3:.1f} L",
           ""]
    titles = {"press_main": "Pressurant: COPV -> manifold", "press_lox": "Pressurant: manifold -> LOX tank",
              "press_ipa": "Pressurant: manifold -> IPA tank", "feed_lox": "LOX feed: tank outlet -> chamber",
              "feed_ipa": "IPA feed: tank outlet -> chamber"}
    for key, title in titles.items():
        out += [title, pressure_ladder(sol, sysm.branches[key]), ""]
    out += ["Engine closure", pressure_ladder(sol, [sysm.nozzle]), ""]
    if d.warnings:
        out += ["WARNINGS"] + [f"  ! {w}" for w in d.warnings]
    else:
        out += ["No warnings."]
    out.append(f"Network: {sysm.net.n_i} internal nodes, {sysm.net.n_e} elements, "
               f"{sysm.net.n} unknowns; residual {sol.residual_norm:.1e}")
    return "\n".join(out)


def blowdown_summary(res):
    t = res.t
    F, pc, mr = res["thrust"], res["p:chamber"], res["mixture_ratio"]
    lines = ["=" * 96, "BLOWDOWN".center(96), "=" * 96,
             f"  end: {res.end_reason}",
             f"  thrust   start {F[0]/LBF:7.1f}  end {F[-1]/LBF:7.1f}  min {F.min()/LBF:7.1f} lbf",
             f"  Pc       start {pc[0]/PSI:7.1f}  end {pc[-1]/PSI:7.1f}  min {pc.min()/PSI:7.1f} psia",
             f"  MR       start {mr[0]:7.3f}  end {mr[-1]:7.3f}",
             f"  impulse  {_trapz(F, t):.0f} N-s ({_trapz(F, t)/LBF:.0f} lbf-s)",
             f"  COPV     end {res['p:copv'][-1]/PSI:.0f} psia, {res['T_copv'][-1]:.1f} K",
             *[f"  {p.upper()} ullage end {res[f'p:{p}_ullage'][-1]/PSI:.1f} psia, "
               f"{res[f'T_ullage:{p}'][-1]:.1f} K"
               + (f"; min venturi cavitation margin {res[f'cav_margin:{p}_venturi'].min()/PSI:.1f} psi"
                  if f"cav_margin:{p}_venturi" in res.data else "") for p in PROPS]]
    modes = res["regulator_mode"]
    off = [i for i, m in enumerate(modes) if m != "regulating"]
    droop_model = res.design.cfg.press.regulator_droop
    chart = isinstance(droop_model, Aqua873Droop)
    basis = ("flow chart" if chart else
             f"{droop_model.psi_per_lps:g} psi per L/s of N2, cold-flow fit" if isinstance(droop_model, VolumeFlowDroop)
             else "droop model")
    lines.append(f"  regulator droop  T-0 {res['regulator_droop'][0]/PSI:.1f} psi, max "
                 f"{res['regulator_droop'].max()/PSI:.1f} psi ({basis})")
    frac = res["regulator_droop"] / (res.design.regulator_setpoint - 101325.0)
    beyond = [i for i, f in enumerate(frac) if f > 0.10]
    if chart and beyond:
        lines.append(f"  ! droop exceeds the chart's 10 % limit from t = {t[beyond[0]]:.2f} s "
                     f"(max {frac.max()*100:.0f} %) - quadratic extrapolation beyond manufacturer data")
    if off:
        lines.append(f"  regulator left regulation at t = {t[off[0]]:.2f} s ({modes[off[0]]})")
    rv = relief_settings(res.design.cfg)
    lines.append("  relief margins (min over burn, set - p):")
    for group, nodes in (("COPV RV", ["copv"]), ("downstream RVs", [n for n in rv if n != "copv"])):
        p_max = max(res[f"p:{n}"].max() for n in nodes)
        node = max(nodes, key=lambda n: res[f"p:{n}"].max())
        margin = rv[node] - p_max
        flag = "  ! RELIEF WOULD OPEN" if margin < 0 else ""
        lines.append(f"    {group:15s} set {rv[node]/PSI:7.1f} psia, peak {p_max/PSI:7.1f} psia at {node} "
                     f"-> margin {margin/PSI:6.1f} psi{flag}")
    return "\n".join(lines)


def _trapz(y, x):
    return float(sum(0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]) for i in range(len(x) - 1)))


# ---------------------------------------------------------------- plots / csv
def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=C_INK)
    ax.set_ylabel(ylabel, color=C_INK2, fontsize=9)
    ax.grid(True, color=C_GRID, linewidth=0.6)
    ax.tick_params(colors=C_INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)


def blowdown_figure(res, figsize=(12, 13)):
    """Blowdown small multiples as a backend-independent Figure (saved by the CLI, embedded by the GUI)."""
    t = res.t
    fig = Figure(figsize=figsize, layout="constrained")     # reflows when embedded and resized
    axs = fig.subplots(4, 2, sharex=True)
    lw = 2.0

    ax = axs[0, 0]
    ax.plot(t, res["p:copv"] / PSI, color=C_GAS, lw=lw, label="COPV")
    ax.plot(t, res["p:reg_out"] / PSI, color=C_GAS, lw=lw, ls="--", label="Regulator outlet")
    _style(ax, "Pressurant pressure", "psia")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[0, 1]
    for p in PROPS:
        ax.plot(t, res[f"p:{p}_ullage"] / PSI, color=COLOR[p], lw=lw, label=f"{p.upper()} ullage")
        ax.plot(t, res[f"p:{p}_manifold"] / PSI, color=COLOR[p], lw=lw, ls="--", label=f"{p.upper()} inj. manifold")
    ax.plot(t, res["p:chamber"] / PSI, color=C_INK, lw=lw, label="Chamber")
    _style(ax, "Feed system pressure", "psia")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))     # headroom for the legend
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center")

    ax = axs[1, 0]
    ax.plot(t, res["mdot:lox_tank_exit"], color=C_LOX, lw=lw, label="LOX")
    ax.plot(t, res["mdot:ipa_tank_exit"], color=C_IPA, lw=lw, label="IPA (core + film)")
    _style(ax, "Propellant mass flow", "kg/s")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[1, 1]
    ax.plot(t, res["mdot:copv_pt_tc"] * 1e3, color=C_GAS, lw=lw, label="COPV outflow")
    for p in PROPS:
        ax.plot(t, res[f"mdot:{p}_press_inlet"] * 1e3, color=COLOR[p], lw=lw, label=f"Into {p.upper()} ullage")
    _style(ax, "Pressurant mass flow", "g/s")
    ax.legend(fontsize=8, frameon=False)

    ax = axs[2, 0]
    ax.plot(t, res["thrust"] / LBF, color=C_INK, lw=lw)
    _style(ax, "Thrust", "lbf")

    ax = axs[2, 1]
    ax.plot(t, res["mixture_ratio"], color=C_INK, lw=lw)
    _style(ax, "Mixture ratio (O/F)", "-")

    ax = axs[3, 0]
    ax.plot(t, res["T_copv"], color=C_GAS, lw=lw, label="COPV gas")
    for p in PROPS:
        ax.plot(t, res[f"T_ullage:{p}"], color=COLOR[p], lw=lw, label=f"{p.upper()} ullage gas")
    _style(ax, "Gas temperature (adiabatic)", "K")
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("time [s]", color=C_INK2)

    ax = axs[3, 1]
    for p in PROPS:
        ax.plot(t, res[f"m_liquid:{p}"], color=COLOR[p], lw=lw, label=p.upper())
    _style(ax, "Propellant remaining", "kg")
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("time [s]", color=C_INK2)

    fig.suptitle(f"Blowdown - {res.end_reason}", x=0.01, ha="left", fontsize=11, color=C_INK)
    return fig


def plot_blowdown(res, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    blowdown_figure(res).savefig(path, dpi=150)
    return path


def save_csv(res, path):
    """All node pressures [Pa], element flows [kg/s] and states vs time (SI)."""
    keys = list(res.data)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + keys)
        for i, ti in enumerate(res.t):
            w.writerow([f"{ti:.4f}"] + [res.data[k][i] for k in keys])
    return path
