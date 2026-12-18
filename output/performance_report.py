"""Engine-performance (detailed CEA) and flight-trajectory text reports, figures and CSV."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from config.specs import FT, INCH, LBF, LBM, PSI
from flight.atmosphere import G0
from output.report import C_GAS, C_INK, C_INK2, C_IPA, C_LOX, _style

# sequential series colors for parameter sweeps (one hue family, ordered light -> dark)
_SWEEP = ["#9ec5f0", "#6ba5e6", "#3d86d9", "#2a6bb8", "#1d4f8a", "#13365e", "#0b223c"]


def _series(n):
    """n colors spread evenly over the ramp (light -> dark)."""
    if n == 1:
        return [_SWEEP[3]]
    return [_SWEEP[round(1 + i * (len(_SWEEP) - 2) / (n - 1))] for i in range(n)]


# ---------------------------------------------------------------- engine
def engine_point_summary(pt, design=None):
    lines = ["=" * 96, "ENGINE PERFORMANCE (NASA CEA, equilibrium, ideal)".center(96), "=" * 96,
             f"  operating point   Pc {pt.pc/PSI:.1f} psia, MR {pt.mr:.4f}, eps {pt.eps:g}, "
             f"CR {pt.contraction_ratio:g}, p_amb {pt.p_amb/PSI:.2f} psia",
             f"  geometry          throat {pt.throat_diameter/INCH:.4f} in, exit {pt.exit_diameter/INCH:.4f} in",
             f"  Isp vacuum        {pt.isp_vac:10.1f} s",
             f"  Isp ambient       {pt.isp_amb:10.1f} s   (c* C_F / g0)",
             f"  c*                {pt.cstar:10.1f} m/s",
             f"  C_F (ambient)     {pt.cf:10.4f}",
             f"  T_comb            {pt.t_comb:10.0f} K",
             f"  MW (throat)       {pt.mw_throat:10.2f} kg/kmol",
             f"  gamma (throat)    {pt.gamma_throat:10.4f}",
             f"  equivalence ratio r {pt.eq_ratio_r:.4f} (CEA)"
             + (f", phi {pt.eq_ratio_phi:.4f}" if pt.eq_ratio_phi else ""),
             f"  sonic velocity    throat {pt.a_throat:.0f} m/s, exit {pt.a_exit:.0f} m/s",
             f"  exit              Mach {pt.mach_exit:.3f}, velocity {pt.v_exit:.0f} m/s, "
             f"density {pt.rho_exit:.4f} kg/m^3",
             f"  throat density    {pt.rho_throat:.3f} kg/m^3",
             f"  ideal mdot        throat {pt.mdot_throat:.4f} kg/s, exit {pt.mdot_exit:.4f} kg/s (should match)",
             f"  ideal thrust      mdot*v_e {pt.thrust_momentum/LBF:.1f} lbf, mdot*c*C_F "
             f"{pt.thrust_cstar_cf/LBF:.1f} lbf"]
    if design is not None:
        e = design.cfg.engine
        lines += ["  network model (with efficiencies)",
                  f"    eta_c* {e.eta_cstar}, eta_CF {e.eta_cf} -> delivered Isp "
                  f"{design.thrust / (design.solution.flow('nozzle') * G0):.1f} s, "
                  f"mdot {design.solution.flow('nozzle'):.4f} kg/s, thrust {design.thrust/LBF:.1f} lbf"]
    if pt.t_comb > 1700:
        lines.append(f"  note: T_comb is above the {1700:.0f} K stainless reference line (cooling required)")
    return "\n".join(lines)


def cea_sweep_figure(cfg, design=None, figsize=(11, 4.5), pcs_psia=(750, 500, 250), eps_list=None,
                     mr_range=(0.5, 4.0), d_mr=0.05):
    from physics.engine_performance import STAINLESS_MELT_K, isp_sweep, tcomb_sweep
    e = cfg.engine
    mrs = np.arange(mr_range[0], mr_range[1] + 1e-9, d_mr)
    eps_list = eps_list or sorted({1.0, 2.0, 3.0, 4.0, float(e.expansion_ratio)}, reverse=True)
    pc_ref = design.chamber_pressure if design else (e.chamber_pressure or 500 * PSI)
    tc = tcomb_sweep(e.cea_ox, e.cea_fuel, e.contraction_ratio, e.expansion_ratio, [p * PSI for p in pcs_psia], mrs)
    isp = isp_sweep(e.cea_ox, e.cea_fuel, e.contraction_ratio, pc_ref, eps_list, mrs)

    fig = Figure(figsize=figsize, layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    for (pc, T), c in zip(sorted(tc.items()), _series(len(tc))):
        ax1.plot(mrs, T, color=c, lw=2, label=f"Pc {pc/PSI:.0f} psia")
    ax1.axhline(STAINLESS_MELT_K, color=C_IPA, lw=1.2, ls="--", label="stainless melt (~1700 K)")
    _style(ax1, f"Combustion temperature ({e.cea_ox}/{e.cea_fuel})", "K")
    ax1.set_xlabel("mixture ratio O/F", color=C_INK2)
    for (eps, I), c in zip(sorted(isp.items()), _series(len(isp))):
        ax2.plot(mrs, I, color=c, lw=2, label=f"eps {eps:g}")
    _style(ax2, f"Vacuum Isp at Pc {pc_ref/PSI:.0f} psia", "s")
    ax2.set_xlabel("mixture ratio O/F", color=C_INK2)
    if design is not None:
        for ax in (ax1, ax2):
            ax.axvline(design.mixture_ratio, color=C_INK, lw=1, ls=":")
        ax1.text(design.mixture_ratio, ax1.get_ylim()[0], f"  design MR {design.mixture_ratio:.3f}",
                 color=C_INK, fontsize=8, va="bottom")
    ax1.legend(fontsize=8, frameon=False)
    ax2.legend(fontsize=8, frameon=False)
    return fig


# ---------------------------------------------------------------- flight
def flight_summary(fr):
    s = fr.summary()
    b, v = s["burnout"], fr.vehicle
    src = "blowdown thrust curve" if len(fr.profile.t) > 2 else "constant thrust"
    return "\n".join([
        "=" * 96, "FLIGHT (1D vertical, ISA, Mach-dependent drag)".center(96), "=" * 96,
        f"  engine input      {src}: {fr.profile.burn_time:.2f} s, impulse {fr.profile.total_impulse:.0f} N-s "
        f"({fr.profile.total_impulse/LBF:.0f} lbf-s)",
        f"                    altitude thrust correction {'on' if v.altitude_thrust_correction else 'off'}",
        f"  vehicle           dry {v.dry_mass/LBM:.1f} lbm, wet {s['m_wet']/LBM:.1f} lbm, propellant "
        f"{fr.m_prop:.2f} kg ({fr.profile.propellant_used:.2f} kg burned)",
        f"                    diameter {v.diameter/INCH:.2f} in, drag model '{v.drag_model}' x{v.cd_scale:g}",
        f"  liftoff T/W       {s['twr_liftoff']:.2f}",
        f"  APOGEE            {s['apogee']:.0f} m  ({s['apogee']/FT:.0f} ft)  at t = {s['t_apogee']:.1f} s",
        f"  burnout           t {b['t']:.2f} s, h {b['h']:.0f} m, v {b['v']:.1f} m/s, Mach {b['mach']:.3f}",
        f"  max velocity      {s['v_max']:.1f} m/s (Mach {s['mach_max']:.3f})",
        f"  max q             {s['q_max']/1e3:.1f} kPa ({s['q_max']/PSI:.2f} psi) at t = {s['t_q_max']:.2f} s",
        f"  max acceleration  {s['accel_max_g']:.2f} g",
        f"  end               {fr.end_reason} at t = {s['t_end']:.1f} s (ballistic, no recovery)",
    ])


def flight_figure(fr, figsize=(6, 5)):
    t, d = fr.t, fr.data
    fig = Figure(figsize=figsize, layout="constrained")
    axs = fig.subplots(3, 2, sharex=True)
    tb = fr.profile.burn_time
    panels = [
        (axs[0, 0], d["h"] / 1e3, "Altitude", "km", C_INK),
        (axs[0, 1], d["v"], "Velocity", "m/s", C_INK),
        (axs[1, 0], d["mach"], "Mach number", "-", C_INK),
        (axs[1, 1], d["accel"] / G0, "Acceleration", "g", C_INK),
        (axs[2, 0], d["q"] / 1e3, "Dynamic pressure", "kPa", C_INK),
    ]
    for ax, y, title, unit, c in panels:
        ax.plot(t, y, color=c, lw=2)
        ax.axvline(tb, color=C_INK2, lw=0.8, ls=":")
        _style(ax, title, unit)
    ax = axs[2, 1]
    ax.plot(t, d["thrust"] / LBF, color=C_GAS, lw=2, label="thrust")
    ax.plot(t, d["drag"] / LBF, color=C_LOX, lw=2, label="drag")
    ax.axvline(tb, color=C_INK2, lw=0.8, ls=":")
    _style(ax, "Thrust and drag", "lbf")
    ax.legend(fontsize=8, frameon=False)
    for ax in axs[2]:
        ax.set_xlabel("time [s]", color=C_INK2)
    lo, hi = axs[0, 0].get_ylim()
    axs[0, 0].set_ylim(lo, hi + 0.15 * (hi - lo))
    axs[0, 0].annotate(f"apogee {fr.apogee:.0f} m ({fr.apogee/FT:.0f} ft)", (fr.t_apogee, fr.apogee / 1e3),
                       xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                       fontsize=8, color=C_INK)
    fig.suptitle(f"Flight - apogee {fr.apogee:.0f} m, burnout Mach {fr.burnout['mach']:.2f}  "
                 f"(dotted line: burnout)", x=0.01, ha="left", fontsize=11, color=C_INK)
    return fig


def save_flight_csv(fr, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(fr.data)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + keys)
        for i, ti in enumerate(fr.t):
            w.writerow([f"{ti:.3f}"] + [fr.data[k][i] for k in keys])
    return path


def burn_time_sweep_figure(burn_times, sweep, title_note="", figsize=(8, 9)):
    fig = Figure(figsize=figsize, layout="constrained")
    axs = fig.subplots(3, 1, sharex=True)
    axs[0].plot(burn_times, sweep["apogee"] / 1e3, "-o", color=C_INK, lw=2, ms=4, label="with drag")
    axs[0].plot(burn_times, sweep["analytic"] / 1e3, "--", color=C_INK2, lw=1.2, label="no drag (analytic)")
    _style(axs[0], "Apogee vs burn time" + title_note, "km")
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].plot(burn_times, sweep["v_burnout"], "-o", color=C_LOX, lw=2, ms=4)
    _style(axs[1], "Burnout velocity", "m/s")
    axs[2].plot(burn_times, sweep["mach_burnout"], "-o", color=C_IPA, lw=2, ms=4)
    _style(axs[2], "Burnout Mach", "-")
    axs[2].set_xlabel("burn time [s]", color=C_INK2)
    return fig


def thrust_sweep_figure(thrusts, burn_times, apogee, figsize=(9, 5.5)):
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    for F, row, c in zip(thrusts, apogee, _series(len(thrusts))):
        ax.plot(burn_times, row / 1e3, color=c, lw=2, label=f"{F/LBF:.0f} lbf")
    _style(ax, "Apogee vs burn time for different thrust levels (with drag)", "km")
    ax.set_xlabel("burn time [s]", color=C_INK2)
    ax.legend(fontsize=8, frameon=False, title="thrust", title_fontsize=8)
    return fig


def dry_mass_sweep_figure(dry_masses, result, figsize=(8, 10)):
    fig = Figure(figsize=figsize, layout="constrained")
    axs = fig.subplots(3, 1, sharex=True)
    cols = _series(len(result))
    for (tb, r), c in zip(sorted(result.items()), cols):
        axs[0].plot(dry_masses / LBM, r["apogee"] / 1e3, "-o", color=c, lw=2, ms=4, label=f"t_b {tb:.1f} s")
        axs[1].plot(dry_masses / LBM, r["v_burnout"], "-o", color=c, lw=2, ms=4)
        axs[2].plot(dry_masses / LBM, r["mach_burnout"], "-o", color=c, lw=2, ms=4)
    _style(axs[0], "Apogee vs dry mass", "km")
    _style(axs[1], "Burnout velocity", "m/s")
    _style(axs[2], "Burnout Mach", "-")
    axs[2].set_xlabel("dry mass [lbm]", color=C_INK2)
    axs[0].legend(fontsize=8, frameon=False)
    return fig


def optimum_figure(opt, figsize=(8, 4)):
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.subplots()
    ax.plot(opt["tb_grid"], opt["apogee_grid"] / 1e3, "-o", color=C_INK, lw=2, ms=3)
    ax.axvline(opt["t_b_opt"], color=C_IPA, ls="--", lw=1.2)
    ax.text(opt["t_b_opt"], ax.get_ylim()[0], f"  optimum {opt['t_b_opt']:.2f} s, {opt['apogee']:.0f} m",
            color=C_INK, fontsize=8, va="bottom")
    _style(ax, "Apogee vs burn time at fixed propellant mass", "km")
    ax.set_xlabel("burn time [s]", color=C_INK2)
    return fig
