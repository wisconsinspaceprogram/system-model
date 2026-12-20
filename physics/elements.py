"""
Component (element) physics library.

Every element is a two-port branch between an upstream node and a downstream
node. The network solver only ever sees ONE scalar pressure-balance residual
per element,

    r = element.residual(p_up, p_dn, mdot, ctx)        [Pa]

so arbitrarily detailed physics can live inside an element without touching
the solver. Most elements are loss elements, r = p_up - p_dn - dp(mdot).

Conventions
-----------
* mdot > 0 flows from `up` to `dn`.
* Node pressures are stagnation (total) pressures; K-factor losses are
  total-pressure losses. In plenums (tank ullage, COPV, chamber) static ==
  stagnation. In lines, static = stagnation - rho*v^2/2, which is ~10-12 psi
  in the 1/2" propellant lines. The venturi throat static pressure is
  reported through `info()`.
* Gas elements use the incompressible loss form with the mean density of the
  two ports. This is accurate for low Mach / small dp/p; `info()` reports Mach
  and dp/p so the report can flag elements where it is not. The regulator uses
  a proper compressible orifice.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable

# Regularization of mdot|mdot| near zero flow [kg/s]. Keeps the Jacobian
# non-singular for branches that momentarily carry no flow.
M_EPS = 1e-4

# Cv (US gpm / sqrt(psi), water at 60F) -> effective flow area CdA [m^2]
_GPM = 6.30901964e-5
_PSI = 6894.757293168
CV_TO_CDA = _GPM * math.sqrt(999.0 / _PSI) / math.sqrt(2.0)

# Crane TP-410 90-degree bend resistance, K90 = k * f_T, versus r/D
_CRANE_BEND = [(1, 20), (1.5, 14), (2, 12), (3, 12), (4, 14), (6, 17), (8, 24),
               (10, 30), (12, 34), (14, 38), (16, 42), (20, 50)]


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------
def churchill_friction_factor(Re, rel_roughness):
    """Darcy friction factor, Churchill (1977). Smooth across laminar/turbulent."""
    Re = max(Re, 1e-9)
    A = (2.457 * math.log(1.0 / ((7.0 / Re) ** 0.9 + 0.27 * rel_roughness))) ** 16
    B = (37530.0 / Re) ** 16
    return 8.0 * ((8.0 / Re) ** 12 + (A + B) ** -1.5) ** (1.0 / 12.0)


def fully_turbulent_friction_factor(diameter, roughness):
    """Crane f_T used to scale fitting K values."""
    return 0.25 / math.log10(max(roughness, 1e-9) / (3.7 * diameter)) ** 2


def bend_K90(r_over_d, f_T):
    pts = _CRANE_BEND
    if r_over_d <= pts[0][0]:
        return pts[0][1] * f_T
    for (r0, k0), (r1, k1) in zip(pts, pts[1:]):
        if r_over_d <= r1:
            return (k0 + (k1 - k0) * (r_over_d - r0) / (r1 - r0)) * f_T
    return pts[-1][1] * f_T


def gradual_expansion_K(d_in, d_out, included_angle_deg):
    """Crane gradual-expansion loss, referenced to the INLET velocity."""
    beta2 = (d_in / d_out) ** 2
    theta = math.radians(included_angle_deg)
    if included_angle_deg <= 45.0:
        return 2.6 * math.sin(theta / 2.0) * (1.0 - beta2) ** 2
    return (1.0 - beta2) ** 2


def gas_orifice_mdot(cda, p0, p, T0, gas):
    """Isentropic compressible orifice flow with discharge coefficient folded into cda."""
    if p >= p0 or cda <= 0.0:
        return 0.0
    g = gas.gamma
    r_crit = (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    r = max(p / p0, r_crit)
    term = (2.0 * g / (g - 1.0)) * (r ** (2.0 / g) - r ** ((g + 1.0) / g))
    return cda * p0 * math.sqrt(max(term, 0.0) / (gas.R * T0))


def circle_area(d):
    return math.pi * d * d / 4.0


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
@dataclass
class FlowContext:
    """Information an element may need beyond its own port states."""
    T_gas: float                        # stagnation temperature of the gas network [K]
    accel: float                        # axial acceleration for hydrostatic terms [m/s^2]
    flow: Callable[[str], float]        # name -> mdot of another element (coupled elements)


class Element:
    """Two-port network element. Subclasses override `residual` or `dp`."""

    # Names of other elements whose mass flow this element's residual depends on.
    depends_on: tuple = ()

    def __init__(self, name, fluid=None):
        self.name = name
        self.fluid: Any = fluid         # physics.fluids.IdealGas or Liquid; set by the network if None here
        self.up = None
        self.dn = None

    def density(self, p_up, p_dn, ctx):
        if self.fluid.compressible:
            return self.fluid.density(max(0.5 * (p_up + p_dn), 1.0), ctx.T_gas)
        return self.fluid.rho

    def residual(self, p_up, p_dn, mdot, ctx):
        return p_up - p_dn - self.dp(p_up, p_dn, mdot, ctx)

    def dp(self, p_up, p_dn, mdot, ctx):
        raise NotImplementedError

    def info(self, p_up, p_dn, mdot, ctx):
        return {}

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"


class LossElement(Element):
    """dp = R * mdot|mdot| / (2 rho) + rho * a * rise, with R = K / A^2 [1/m^4]."""

    def __init__(self, name, flow_area, rise=0.0, fluid=None):
        super().__init__(name, fluid)
        self.flow_area = flow_area
        self.rise = rise    # z_out - z_in along the acceleration axis [m]

    def resistance(self, mdot, rho):
        raise NotImplementedError

    def dp(self, p_up, p_dn, mdot, ctx):
        rho = self.density(p_up, p_dn, ctx)
        q = mdot * math.sqrt(mdot * mdot + M_EPS * M_EPS)
        return self.resistance(mdot, rho) * q / (2.0 * rho) + rho * ctx.accel * self.rise

    def info(self, p_up, p_dn, mdot, ctx):
        rho = self.density(p_up, p_dn, ctx)
        v = mdot / (rho * self.flow_area) if self.flow_area else 0.0
        out = {"rho": rho, "velocity": v}
        d_h = math.sqrt(4.0 * self.flow_area / math.pi) if self.flow_area else 0.0
        if d_h:
            out["Re"] = abs(rho * v * d_h / self.fluid.mu)
        if self.fluid.compressible:
            out["mach"] = abs(v) / self.fluid.sound_speed(ctx.T_gas)
            out["dp_over_p"] = (p_up - p_dn) / max(p_up, 1.0)
        return out


# ---------------------------------------------------------------------------
# Lines and fittings
# ---------------------------------------------------------------------------
class Pipe(LossElement):
    """Straight tube (Darcy-Weisbach, Churchill f) with optional lumped bends."""

    def __init__(self, name, length, diameter, roughness=1.5e-6, n_bends=0,
                 bend_r_over_d=3.0, extra_K=0.0, rise=0.0, fluid=None):
        super().__init__(name, circle_area(diameter), rise, fluid)
        self.length = length
        self.diameter = diameter
        self.roughness = roughness
        self.n_bends, self.bend_r_over_d, self.extra_K = n_bends, bend_r_over_d, extra_K
        self.K_fittings = (n_bends * bend_K90(bend_r_over_d,
                                              fully_turbulent_friction_factor(diameter, roughness))
                           + extra_K)

    def resistance(self, mdot, rho):
        m_eff = math.sqrt(mdot * mdot + M_EPS * M_EPS)
        Re = 4.0 * m_eff / (math.pi * self.diameter * self.fluid.mu)
        f = churchill_friction_factor(Re, self.roughness / self.diameter)
        K = f * self.length / self.diameter + self.K_fittings
        return K / self.flow_area ** 2


class MinorLoss(LossElement):
    """Fixed K referenced to the velocity in `diameter` (entrances, exits, ...)."""

    def __init__(self, name, diameter, K, rise=0.0, fluid=None):
        super().__init__(name, circle_area(diameter), rise, fluid)
        self.K = K

    def resistance(self, mdot, rho):
        return self.K / self.flow_area ** 2


class Bend(MinorLoss):
    def __init__(self, name, diameter, angle_deg=90.0, r_over_d=3.0, roughness=1.5e-6, fluid=None):
        f_T = fully_turbulent_friction_factor(diameter, roughness)
        super().__init__(name, diameter, bend_K90(r_over_d, f_T) * angle_deg / 90.0, fluid=fluid)


class Tee(MinorLoss):
    """Crane tee: flow through run K = 20 f_T, through branch K = 60 f_T."""

    def __init__(self, name, diameter, path="run", roughness=1.5e-6, fluid=None):
        f_T = fully_turbulent_friction_factor(diameter, roughness)
        super().__init__(name, diameter, (20.0 if path == "run" else 60.0) * f_T, fluid=fluid)
        self.path = path


class InstrumentPort(MinorLoss):
    """PT and/or TC port on a run tee. A TC probe adds a cylinder-in-crossflow blockage loss."""

    def __init__(self, name, diameter, tc_probe_diameter=None, tc_insertion=None,
                 roughness=1.5e-6, fluid=None):
        f_T = fully_turbulent_friction_factor(diameter, roughness)
        K = 20.0 * f_T
        if tc_probe_diameter:
            insertion = tc_insertion if tc_insertion is not None else diameter / 2.0
            b = tc_probe_diameter * insertion / circle_area(diameter)    # blockage ratio
            K += 1.2 * b / (1.0 - b) ** 2
        super().__init__(name, diameter, K, fluid=fluid)
        self.has_tc = bool(tc_probe_diameter)


class Diffuser(LossElement):
    """Conical expansion. With `discharge_to_plenum` the outlet dynamic head is also lost
    (e.g. a pressurant diffuser dumping into tank ullage)."""

    def __init__(self, name, d_in, d_out, included_angle_deg=15.0, discharge_to_plenum=False, fluid=None):
        super().__init__(name, circle_area(d_in), 0.0, fluid)
        K = gradual_expansion_K(d_in, d_out, included_angle_deg)
        if discharge_to_plenum:
            K += (d_in / d_out) ** 4
        self.K = K

    def resistance(self, mdot, rho):
        return self.K / self.flow_area ** 2


# ---------------------------------------------------------------------------
# Valves, orifices, venturis
# ---------------------------------------------------------------------------
class Valve(LossElement):
    """Valve characterized by Cv (or K on the port diameter). `open_fraction` scales CdA."""

    def __init__(self, name, diameter, cv=None, K=None, open_fraction=1.0, fluid=None):
        super().__init__(name, circle_area(diameter), 0.0, fluid)
        if cv is None and K is None:
            raise ValueError(f"{name}: give cv or K")
        self.cda_full = cv * CV_TO_CDA if cv is not None else self.flow_area / math.sqrt(float(K))  # type: ignore[arg-type]
        self.open_fraction = open_fraction

    @property
    def cda(self):
        return self.cda_full * max(self.open_fraction, 1e-6)

    def resistance(self, mdot, rho):
        return 1.0 / self.cda ** 2


class CheckValve(Valve):
    """Valve with cracking pressure; reverse flow sees a near-infinite resistance."""

    def __init__(self, name, diameter, cv, crack_pressure=0.0, reverse_factor=1e6, fluid=None):
        super().__init__(name, diameter, cv=cv, fluid=fluid)
        self.crack_pressure = crack_pressure
        self.reverse_factor = reverse_factor

    def dp(self, p_up, p_dn, mdot, ctx):
        rho = self.density(p_up, p_dn, ctx)
        R = self.resistance(mdot, rho) * (1.0 if mdot >= 0.0 else self.reverse_factor)
        q = mdot * math.sqrt(mdot * mdot + M_EPS * M_EPS)
        return self.crack_pressure * math.tanh(mdot / 1e-3) + R * q / (2.0 * rho)


class Orifice(LossElement):
    """Sharp-edged orifice plate in a line. `d=None` means not installed (no loss).
    Permanent (unrecovered) loss uses the ISO 5167 approximation (1 - beta^1.9)."""

    def __init__(self, name, pipe_diameter, d=None, cd=0.61, permanent_loss=True, fluid=None):
        super().__init__(name, circle_area(pipe_diameter), 0.0, fluid)
        self.pipe_diameter = pipe_diameter
        self.d = d
        self.cd = cd
        self.permanent_loss = permanent_loss

    def resistance(self, mdot, rho):
        if not self.d:
            return 0.0
        beta = min(self.d / self.pipe_diameter, 0.99)
        cda = self.cd * circle_area(self.d)
        R = (1.0 - beta ** 4) / cda ** 2
        if self.permanent_loss:
            R *= 1.0 - beta ** 1.9
        return R


class OrificeArray(LossElement):
    """N parallel holes discharging into a plenum (injector face, pressurant diffuser)."""

    def __init__(self, name, n_holes, d, cd, fluid=None):
        super().__init__(name, n_holes * circle_area(d), 0.0, fluid)
        self.n_holes, self.d, self.cd = n_holes, d, cd
        self.cda = cd * self.flow_area

    def resistance(self, mdot, rho):
        return 1.0 / self.cda ** 2


class InjectorOrifices(OrificeArray):
    """Injector holes discharging into the chamber."""


class Venturi(LossElement):
    """Non-cavitating venturi flowmeter.

    Permanent loss = convergent loss (implied by Cd, which already reflects the
    inlet cone) + conical-diffuser loss, both referenced to throat velocity.
    `diffuser_angle_deg` is the INCLUDED cone angle. info() gives the measured
    (inlet-throat) differential and throat static pressure for cavitation checks.
    """

    def __init__(self, name, inlet_d, throat_d, cd=0.97, diffuser_angle_deg=15.0, fluid=None):
        super().__init__(name, circle_area(inlet_d), 0.0, fluid)
        self.inlet_d = inlet_d
        self.throat_d = throat_d
        self.cd = cd
        self.throat_area = circle_area(throat_d)
        self.diffuser_angle_deg = diffuser_angle_deg
        beta4 = (throat_d / inlet_d) ** 4
        self.R_measured = (1.0 - beta4) / (cd * self.throat_area) ** 2
        K_perm = (1.0 / cd ** 2 - 1.0) * (1.0 - beta4) + gradual_expansion_K(throat_d, inlet_d, diffuser_angle_deg)
        self.R_permanent = K_perm / self.throat_area ** 2

    def resistance(self, mdot, rho):
        return self.R_permanent

    def info(self, p_up, p_dn, mdot, ctx):
        out = super().info(p_up, p_dn, mdot, ctx)
        rho = self.density(p_up, p_dn, ctx)
        dp_meas = self.R_measured * mdot * abs(mdot) / (2.0 * rho)
        p_throat = p_up - dp_meas
        out.update(dp_measured=dp_meas, p_throat=p_throat,
                   throat_velocity=mdot / (rho * self.throat_area),
                   recovery=1.0 - (p_up - p_dn) / dp_meas if dp_meas > 0 else float("nan"))
        if not self.fluid.compressible:
            out["cavitation_margin"] = p_throat - self.fluid.p_vap
        return out


# ---------------------------------------------------------------------------
# Regulator
# ---------------------------------------------------------------------------
class Regulator(Element):
    """Dome/spring pressure regulator as a mixed-complementarity element.

    Valve opening x in [0, 1], mdot = x * mdot_cap(p_up, p_dn):
      locked up    : mdot = 0         and p_dn >= p_target
      regulating   : 0 < mdot < cap   and p_dn == p_target
      wide open    : mdot = cap       and p_dn <= p_target   (dropout -> orifice of `cda`)
    Residual: median(mdot*s, (mdot - cap)*s, p_dn - p_target) == 0.

    p_target = set_pressure - droop + spe*(p_in_ref - p_up)
      droop : outlet droop with flow; either linear [Pa per kg/s] or a callable
              droop(p_up, mdot, set_pressure) -> Pa (e.g. a manufacturer flow chart)
      spe   : supply-pressure effect [Pa outlet per Pa inlet decay]
    """

    S = 1e7     # Pa per kg/s, scaling of the flow-type residual branches

    def __init__(self, name, cda, set_pressure=None, droop=0.0, spe=0.0, p_in_ref=None, fluid=None):
        super().__init__(name, fluid)
        self.cda = cda
        self.set_pressure: float = set_pressure     # type: ignore[assignment]  None until the design solve sets it
        self.droop = droop
        self.spe = spe
        self.p_in_ref = p_in_ref

    def droop_dp(self, p_up, mdot):
        if callable(self.droop):
            return self.droop(p_up, mdot, self.set_pressure)
        return self.droop * mdot

    def target(self, p_up, mdot):
        p = self.set_pressure - self.droop_dp(p_up, mdot)
        if self.spe and self.p_in_ref is not None:
            p += self.spe * (self.p_in_ref - p_up)
        return p

    def capacity(self, p_up, p_dn, ctx):
        return gas_orifice_mdot(self.cda, p_up, p_dn, ctx.T_gas, self.fluid)

    def residual(self, p_up, p_dn, mdot, ctx):
        cap = self.capacity(p_up, p_dn, ctx)
        a, b, c = mdot * self.S, (mdot - cap) * self.S, p_dn - self.target(p_up, mdot)
        return max(min(a, b), min(max(a, b), c))

    def info(self, p_up, p_dn, mdot, ctx):
        cap = self.capacity(p_up, p_dn, ctx)
        if mdot <= 1e-7:
            mode = "locked up"
        elif mdot >= cap * (1.0 - 1e-6):
            mode = "wide open"
        else:
            mode = "regulating"
        return {"mode": mode, "capacity": cap, "p_target": self.target(p_up, mdot),
                "droop": self.droop_dp(p_up, mdot)}
