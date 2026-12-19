"""
Regulator flow-droop data.

Aqua Environment drw 1034 "Regulator Flow Charts" (5/26/91), Model 873 series:
curves of maximum flow [SCFM, air/N2 near room temperature] that produce a
10 % drop below the zero-flow outlet setting, for 500 / 1500 / 3000 psi inlet.
Each curve ends on a straight outlet-limited line (Q_max proportional to outlet
pressure). The bulletin adds that half the maximum flow gives 2-3 % drop, so
droop is modeled as quadratic in flow:

    droop_fraction = 0.10 * (Q / Q_max(p_in, p_set))**2      (0.025 at Q_max/2)

Curves were digitized by eye from the scanned chart (+-5 %). Pressures are
gauge. Inlets above 3000 psi use the 3000 psi curve (conservative); at a
~600 psig setpoint every inlet >= ~1500 psi is on the outlet-limited line anyway.
The chart is for room-temperature gas; no correction is made for the colder
gas late in the blowdown.
"""

import numpy as np

PSI = 6894.757293168
P_ATM = 101325.0
SCFM_N2 = 101325.0 / (296.80 * 294.26) * 0.3048 ** 3 / 60.0     # kg/s per SCFM N2 (14.696 psia, 70 F)

# (inlet psig, [flow SCFM...], [outlet psig...]) digitized from the 873 chart
_873_CURVES = (
    (500.0, [0, 25, 66, 127, 188], [495, 470, 443, 341, 255]),
    (1500.0, [0, 25, 150, 300, 420, 480, 493], [1500, 1460, 1410, 1230, 1030, 825, 620]),
    (3000.0, [0, 100, 250, 450, 650, 800, 900, 950], [2965, 2870, 2700, 2470, 2140, 1800, 1450, 1180]),
)
_873_LINE_PSIG_PER_SCFM = 1.261     # outlet-limited boundary: Q_max = p_out / 1.261


def _curve_qmax(q, p, p_out_g):
    """Flow where an inlet curve reaches p_out (curves fall with flow); below its end -> line."""
    q_line = p_out_g / _873_LINE_PSIG_PER_SCFM
    if p_out_g >= p[0]:
        return 0.0
    if p_out_g <= p[-1]:
        return q_line
    return min(float(np.interp(p_out_g, p[::-1], q[::-1])), q_line)


def aqua873_qmax_scfm(p_in_g, p_out_g):
    """Max flow [SCFM] at 10 % droop for inlet / outlet setting [psig]."""
    inlets = [c[0] for c in _873_CURVES]
    qs = [_curve_qmax(np.array(c[1], float), np.array(c[2], float), p_out_g) for c in _873_CURVES]
    if p_in_g >= inlets[-1]:
        return qs[-1]
    if p_in_g <= inlets[0]:
        return qs[0] * max(p_in_g, 0.0) / inlets[0]
    return float(np.interp(p_in_g, inlets, qs))


class Aqua873Droop:
    """Callable droop model for elements.Regulator: returns outlet drop [Pa]."""

    def __init__(self, scfm_per_kgs=1.0 / SCFM_N2, drop_at_qmax=0.10):
        self.scfm_per_kgs = scfm_per_kgs
        self.drop_at_qmax = drop_at_qmax

    def qmax_kgs(self, p_in, p_set):
        return aqua873_qmax_scfm((p_in - P_ATM) / PSI, (p_set - P_ATM) / PSI) / self.scfm_per_kgs

    def __call__(self, p_in, mdot, p_set):
        q_max = max(self.qmax_kgs(p_in, p_set), 1e-6)
        x = max(mdot, 0.0) / q_max
        return self.drop_at_qmax * x * x * (p_set - P_ATM)


class VolumeFlowDroop:
    """Callable droop model for elements.Regulator: outlet drop [Pa] linear in the outlet volume flow.

    drop = psi_per_lps x Q, with Q [L/s] the N2 flow at the setpoint pressure and 300 K. Fitted to the
    10-24-26 cold flows (water, Tests 07-11) as one droop for the regulator and the press lines together,
    because no PT sat between the bottle and the tank ullages: 73.5 psi per L/s, about 130 psi at hotfire
    flow, against about 14 psi from the Aqua chart. A droop linear in N2 mass flow fitted worse.
    """
    T_REF = 300.0

    def __init__(self, psi_per_lps, gas_r):
        self.psi_per_lps, self.gas_r = psi_per_lps, gas_r

    def __call__(self, p_in, mdot, p_set):
        litres_per_s = max(mdot, 0.0) * self.gas_r * self.T_REF / p_set * 1e3
        return self.psi_per_lps * litres_per_s * PSI
