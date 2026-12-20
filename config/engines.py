"""
Engines that can be mounted on the test stand.

An engine class holds hardware only (geometry, injector, propellants,
efficiencies), not operating conditions: chamber pressure, mixture ratio, flows
and thrust are outputs of the system model. Thrust is CEA C_F * Pc(t) * A_t,
evaluated instantaneously. The engine is rigid, with no structural or thermal model.

Source tags as in config/specs.py. [USER] here = team, Dec 2026.
"""

import math

from config.specs import INCH, P_ATM, PSI, InjectorSpec


class Engine:
    name = ""
    has_data = False            # False = placeholder that cannot be run

    # propellants (CEA names)
    cea_ox = "LOX"
    cea_fuel = "Isopropanol"
    # Documentation only: the model uses the constant properties in specs.Fluids
    # and CEA's default reactant enthalpies.
    lox_inlet_temperature = 90.0    # [K] [USER]
    ipa_inlet_temperature = 300.0   # [K] [USER]

    # geometry
    # None here; every engine sets them
    throat_diameter: float = None       # type: ignore[assignment]  [m]
    chamber_diameter: float = None      # type: ignore[assignment]  [m]
    expansion_ratio: float = None       # type: ignore[assignment]

    # performance
    eta_cstar = None
    eta_cf = 1.0
    mr_includes_film = False    # basis of the MR used to look up CEA c* and C_F

    # reference values: never solver inputs
    design_pc = None            # [Pa abs]
    tested_pc_range = None      # (min, max) [Pa]
    max_tested_burn_time = None     # [s]

    @classmethod
    def injector(cls):
        raise NotImplementedError(f"{cls.__name__} has no injector data")

    @classmethod
    def throat_area(cls):
        return math.pi / 4 * cls.throat_diameter ** 2

    @classmethod
    def contraction_ratio(cls):
        return (cls.chamber_diameter / cls.throat_diameter) ** 2

    @classmethod
    def apply_to(cls, cfg):
        """Mount this engine on a SystemConfig (throat fixed; Pc and thrust become outputs)."""
        if not cls.has_data:
            raise ValueError(f"{cls.name} is a placeholder with no engine data")
        e = cfg.engine
        e.chamber_pressure, e.throat_diameter = None, cls.throat_diameter
        e.expansion_ratio, e.contraction_ratio = cls.expansion_ratio, cls.contraction_ratio()
        e.eta_cstar, e.eta_cf = cls.eta_cstar, cls.eta_cf
        e.mr_includes_film = cls.mr_includes_film
        e.cea_ox, e.cea_fuel = cls.cea_ox, cls.cea_fuel
        cfg.injector = cls.injector()
        return cfg


class Flamingo1(Engine):
    name = "Flamingo-1"


class Flamingo2(Engine):
    """LOX/IPA, film cooled.

    Design intent ~500 psig, ~1000 lbf; total O/F 1.0 (runs nearer 1.1). Approx. total
    flows: 1 kg/s LOX and 1 kg/s IPA (about 0.1 kg/s of the IPA is film). The actual
    flows come from the system solve.
    """
    name = "Flamingo-2"
    has_data = True
    throat_diameter = 1.314 * INCH      # [USER]
    chamber_diameter = 3.5 * INCH       # [USER] CAD -> contraction ratio 7.09
    expansion_ratio = 5.0               # [USER]
    # c* efficiency on CEA c* at core MR (film counts toward flow, not MR): 0.71 measured on the 3-29-26
    # Flamingo-1 hotfire (same injector and throat; Run 2 0.71, Run 1 0.70; throat nominal after the
    # fires). Was 0.82 [USER]. CEA equilibrium C_F versus measured thrust still to check.
    eta_cstar = 0.71                    # [HF 3-29-26]
    design_pc = 500 * PSI + P_ATM       # [USER] 500 psig
    tested_pc_range = (450 * PSI + P_ATM, 500 * PSI + P_ATM)    # [USER] 450-500 psig
    max_tested_burn_time = 8.0

    @classmethod
    def injector(cls):                  # geometry [FC-FLAM]; Cd [CF] measured, design 0.61 / 0.58 (config/specs.py)
        return InjectorSpec(ox_holes=24, ox_d=1.7e-3, ox_cd=0.65026,
                            fuel_holes=24, fuel_d=1.85e-3, fuel_cd=0.65888,
                            film_holes=42, film_d=0.51e-3, film_cd=0.65888)


class Flamingo3(Engine):
    name = "Flamingo-3"


ENGINES = {c.name: c for c in (Flamingo1, Flamingo2, Flamingo3)}
