"""
Fluid property models.

Liquids are incompressible with constant properties (no heat transfer, so no
phase change). The pressurant is a calorically perfect ideal gas.
"""

from dataclasses import dataclass

R_UNIV = 8.31446261815324  # J/mol-K


@dataclass(frozen=True)
class Liquid:
    name: str
    rho: float      # density [kg/m^3]
    mu: float       # dynamic viscosity [Pa-s]
    p_vap: float    # vapor pressure at storage temperature [Pa] (cavitation checks only)

    compressible = False

    def density(self, p=None, T=None):
        return self.rho


@dataclass(frozen=True)
class IdealGas:
    name: str
    molar_mass: float   # [kg/mol]
    gamma: float        # cp/cv [-]
    mu: float           # dynamic viscosity [Pa-s]

    compressible = True

    @property
    def R(self):
        return R_UNIV / self.molar_mass

    @property
    def cv(self):
        return self.R / (self.gamma - 1.0)

    @property
    def cp(self):
        return self.gamma * self.cv

    def density(self, p, T):
        return p / (self.R * T)

    def sound_speed(self, T):
        return (self.gamma * self.R * T) ** 0.5
