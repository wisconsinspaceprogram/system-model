"""
Detailed NASA CEA engine performance (port of the legacy Flight-Calculator
"HB engine CEA.py" / "Spaceshot engine CEA.py" scripts, kept verbatim in
legacy/flight_calculator/).

The network model only needs c* and C_F, which it reads from the cached CEA
tables (physics/engine.py). This module calls rocketcea directly for the
extra quantities those scripts printed: Isp, combustion temperature, molecular
weight, gamma, equivalence ratio, throat/exit sonic velocity, exit Mach,
velocity and density, and the mass-flow / thrust consistency checks. It also
produces the two diagnostic sweeps (T_comb vs MR at several Pc, Isp vs MR at
several expansion ratios).

All functions need rocketcea (they are not called inside the solver).
"""

import math
from dataclasses import dataclass

import numpy as np

from physics.engine import cea_object

G0 = 9.80665
STAINLESS_MELT_K = 1700.0    # reference line on the T_comb plot [FC-HB]


@dataclass
class EnginePoint:
    pc: float               # [Pa]
    mr: float
    eps: float
    contraction_ratio: float
    p_amb: float            # [Pa]
    throat_area: float      # [m^2]
    isp_vac: float          # [s], ideal equilibrium
    isp_amb: float          # [s], ideal, at p_amb (c* * C_F / g0)
    cstar: float            # [m/s], ideal
    cf: float               # at p_amb
    t_comb: float           # [K]
    mw_throat: float        # [kg/kmol]
    gamma_throat: float
    eq_ratio_r: float
    eq_ratio_phi: float
    a_throat: float         # sonic velocity [m/s]
    a_exit: float
    mach_exit: float
    v_exit: float           # [m/s]
    rho_throat: float       # [kg/m^3]
    rho_exit: float

    @property
    def throat_diameter(self):
        return math.sqrt(4.0 * self.throat_area / math.pi)

    @property
    def exit_area(self):
        return self.eps * self.throat_area

    @property
    def exit_diameter(self):
        return math.sqrt(4.0 * self.exit_area / math.pi)

    @property
    def mdot_throat(self):
        """rho* a* A_t: ideal mass flow (diagnostic, should equal mdot_exit)."""
        return self.rho_throat * self.a_throat * self.throat_area

    @property
    def mdot_exit(self):
        return self.rho_exit * self.v_exit * self.exit_area

    @property
    def thrust_momentum(self):
        """mdot * v_e (momentum thrust only; no pressure term)."""
        return self.mdot_exit * self.v_exit

    @property
    def thrust_cstar_cf(self):
        """mdot * c* * C_F (ideal, includes pressure thrust at p_amb)."""
        return self.mdot_exit * self.cstar * self.cf


def engine_point(ox, fuel, pc, mr, eps, contraction_ratio, p_amb, throat_area, cea=None):
    """Full CEA output at one operating point (equilibrium composition)."""
    cea = cea or cea_object(ox, fuel, contraction_ratio)
    isp_vac, cstar, tc, mw, gam = cea.get_IvacCstrTc_ThtMwGam(Pc=pc, MR=mr, eps=eps)
    r, phi = cea.get_eqratio(Pc=pc, MR=mr, eps=eps)
    cf = cea.get_PambCf(Pamb=p_amb, Pc=pc, MR=mr, eps=eps)[0]
    a = cea.get_SonicVelocities(Pc=pc, MR=mr, eps=eps, frozen=0, frozenAtThroat=0)
    rho = cea.get_Densities(Pc=pc, MR=mr, eps=eps, frozen=0, frozenAtThroat=0)
    mach = cea.get_MachNumber(Pc=pc, MR=mr, eps=eps, frozen=0, frozenAtThroat=0)
    return EnginePoint(pc=pc, mr=mr, eps=eps, contraction_ratio=contraction_ratio, p_amb=p_amb,
                       throat_area=throat_area, isp_vac=isp_vac, isp_amb=cstar * cf / G0, cstar=cstar,
                       cf=cf, t_comb=tc, mw_throat=mw, gamma_throat=gam, eq_ratio_r=r, eq_ratio_phi=phi,
                       a_throat=a[1], a_exit=a[2], mach_exit=mach, v_exit=mach * a[2],
                       rho_throat=rho[1], rho_exit=rho[2])


def design_engine_point(design):
    """EnginePoint at a solved DesignResult's chamber pressure and delivered MR."""
    e = design.cfg.engine
    return engine_point(e.cea_ox, e.cea_fuel, design.chamber_pressure, design.mixture_ratio,
                        e.expansion_ratio, e.contraction_ratio, e.ambient_pressure,
                        design.engine.throat_area)


def throat_diameter(thrust, pc, p_amb, ox, fuel, mr, contraction_ratio, eps, eta_cf=1.0):
    """Ideal throat diameter for a thrust: A_t = F / (eta_CF * C_F * Pc) [FC-HB]."""
    cea = cea_object(ox, fuel, contraction_ratio)
    cf = cea.get_PambCf(Pamb=p_amb, Pc=pc, MR=mr, eps=eps)[0]
    return math.sqrt(4.0 * thrust / (eta_cf * cf * pc) / math.pi)


# ---------------------------------------------------------------- sweeps
def tcomb_sweep(ox, fuel, contraction_ratio, eps, pcs, mrs):
    """{pc: array of T_comb [K] over mrs}."""
    cea = cea_object(ox, fuel, contraction_ratio)
    return {pc: np.array([cea.get_Tcomb(Pc=pc, MR=mr) for mr in mrs]) for pc in pcs}


def isp_sweep(ox, fuel, contraction_ratio, pc, eps_list, mrs, p_amb=None):
    """{eps: array of Isp [s] over mrs}: vacuum Isp, or ambient Isp when p_amb is given."""
    cea = cea_object(ox, fuel, contraction_ratio)
    out = {}
    for eps in eps_list:
        if p_amb is None:
            out[eps] = np.array([cea.get_Isp(Pc=pc, MR=mr, eps=eps) for mr in mrs])
        else:
            out[eps] = np.array([cea.estimate_Ambient_Isp(Pc=pc, MR=mr, eps=eps, Pamb=p_amb)[0]
                                 for mr in mrs])
    return out
