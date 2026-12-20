"""
Thrust chamber: NASA CEA (via rocketcea) performance tables, engine sizing and
the choked-throat network element.

The engine is steady-state. The throat chokes, so the chamber node closes the
network with

    p_c = eta_c* * c*(p_c, MR) * mdot_total / A_t

and thrust is F = eta_CF * C_F(p_c, MR, eps, p_amb) * p_c * A_t.

CEA is far too slow to call inside the Newton loop (~8 ms/call), so c* and C_F
are tabulated once over (p_c, MR), cached to disk, and interpolated with
bicubic splines (smooth derivatives for the solver).
"""

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from physics.elements import Element

_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cea_cache"

CEA_MISSING_MSG = (
    "rocketcea is not installed in this Python environment. It is only needed to build new CEA "
    "tables (cached in .cea_cache/) and for physics/engine_performance.py. Create this package's "
    "own environment with  setup_env.ps1  (Python 3.12) and run with  .venv/Scripts/python.exe")


def cea_object(ox, fuel, contraction_ratio=None):
    """rocketcea CEA object in SI units (Pa, K, m/s, kg/m^3). Imported lazily so cached
    tables work without rocketcea installed."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):     # rocketcea prints its config dir on import
            from rocketcea.cea_obj_w_units import CEA_Obj  # pyright: ignore[reportMissingImports]  (optional)
    except ImportError as exc:
        raise ImportError(CEA_MISSING_MSG) from exc
    return CEA_Obj(oxName=ox, fuelName=fuel, fac_CR=contraction_ratio,
                   isp_units='sec', cstar_units='m/sec', pressure_units='Pa',
                   temperature_units='K', sonic_velocity_units='m/sec',
                   enthalpy_units='kJ/kg', density_units='kg/m^3',
                   specific_heat_units='kJ/kg-K', viscosity_units='poise',
                   thermal_cond_units='mcal/cm-K-s')


class CEATables:
    def __init__(self, ox, fuel, eps, contraction_ratio, p_amb,
                 pc_range=(0.3e6, 7.0e6), mr_range=(0.5, 2.5), n_pc=27, n_mr=41):
        self.ox, self.fuel, self.eps, self.cr, self.p_amb = ox, fuel, eps, contraction_ratio, p_amb
        self.pc = np.linspace(pc_range[0], pc_range[1], n_pc)
        self.mr = np.linspace(mr_range[0], mr_range[1], n_mr)
        key = json.dumps([ox, fuel, eps, contraction_ratio, p_amb, pc_range, mr_range, n_pc, n_mr])
        path = _CACHE_DIR / f"cea_{hashlib.md5(key.encode()).hexdigest()[:12]}.npz"
        if path.exists():
            data = np.load(path)
            tables = {k: data[k] for k in data.files}
        else:
            tables = self._generate()
            _CACHE_DIR.mkdir(exist_ok=True)
            np.savez(path, **tables)  # pyright: ignore[reportArgumentType]  (keyword arrays, not allow_pickle)
        self.tables = tables
        self._spl = {k: RectBivariateSpline(self.pc, self.mr, v) for k, v in tables.items()}

    def _generate(self):
        cea = cea_object(self.ox, self.fuel, self.cr)
        print(f"Generating CEA tables ({len(self.pc)}x{len(self.mr)}) - cached after first run...")
        shape = (len(self.pc), len(self.mr))
        t = {k: np.empty(shape) for k in ("cstar", "cf", "isp_vac", "t_comb", "gamma_t")}
        for i, pc in enumerate(self.pc):
            for j, mr in enumerate(self.mr):
                isp_vac, cstar, tc, _, gam = cea.get_IvacCstrTc_ThtMwGam(Pc=pc, MR=mr, eps=self.eps)
                # C_F at ambient back-pressure (index 0 of get_PambCf)
                cf = cea.get_PambCf(Pamb=self.p_amb, Pc=pc, MR=mr, eps=self.eps)[0]
                t["cstar"][i, j], t["cf"][i, j] = cstar, cf
                t["isp_vac"][i, j], t["t_comb"][i, j], t["gamma_t"][i, j] = isp_vac, tc, gam
        return t

    def _eval(self, key, pc, mr):
        pc = min(max(pc, self.pc[0]), self.pc[-1])
        mr = min(max(mr, self.mr[0]), self.mr[-1])
        return float(self._spl[key](pc, mr)[0, 0])

    def cstar(self, pc, mr):
        return self._eval("cstar", pc, mr)

    def cf(self, pc, mr):
        return self._eval("cf", pc, mr)

    def t_comb(self, pc, mr):
        return self._eval("t_comb", pc, mr)

    def in_range(self, pc, mr):
        return self.pc[0] <= pc <= self.pc[-1] and self.mr[0] <= mr <= self.mr[-1]


@dataclass
class EngineDesign:
    thrust: float               # [N]
    chamber_pressure: float     # [Pa]
    mixture_ratio: float        # ox / fuel (basis per `mr_includes_film`)
    throat_area: float          # [m^2]
    cstar: float                # ideal CEA c* [m/s]
    cf: float                   # C_F at ambient
    mdot_total: float
    mdot_ox: float
    mdot_fuel_core: float
    mdot_fuel_film: float

    @property
    def throat_diameter(self):
        return math.sqrt(4.0 * self.throat_area / math.pi)

    @property
    def mdot_fuel(self):
        return self.mdot_fuel_core + self.mdot_fuel_film

    @property
    def isp(self):
        return self.thrust / (self.mdot_total * 9.80665)


def size_engine(spec, cea, film_ratio, mr):
    """Engine design point from thrust at mixture ratio `mr`.

    spec.chamber_pressure given  -> throat area sized for the thrust.
    spec.throat_diameter given   -> chamber pressure solved for the thrust.
    film_ratio = mdot_film / mdot_fuel_core (fixed by injector CdA ratio).
    Used for the initial estimate; the system solve then finds the MR the
    hardware actually delivers and re-sizes the throat consistently.
    """
    F = spec.thrust
    if spec.chamber_pressure is not None:
        pc = spec.chamber_pressure
        At = F / (spec.eta_cf * cea.cf(pc, mr) * pc)
    elif spec.throat_diameter is not None:
        At = math.pi * spec.throat_diameter ** 2 / 4.0
        pc = float(brentq(lambda p: spec.eta_cf * cea.cf(p, mr) * p * At - F, cea.pc[0], cea.pc[-1]))  # type: ignore[arg-type]
    else:
        raise ValueError("engine spec needs chamber_pressure or throat_diameter")
    if not cea.in_range(pc, mr):
        warnings.warn("design point outside CEA table range")
    cstar = cea.cstar(pc, mr)
    mdot = pc * At / (spec.eta_cstar * cstar)
    # mdot = ox + core*(1 + film_ratio); MR = ox/core or ox/(core+film)
    if spec.mr_includes_film:
        fuel = mdot / (1.0 + mr)
        core = fuel / (1.0 + film_ratio)
        ox = mr * fuel
    else:
        core = mdot / (mr + 1.0 + film_ratio)
        ox = mr * core
    return EngineDesign(F, pc, mr, At, cstar, cea.cf(pc, mr), mdot, ox, core, mdot - ox - core)


class ThrustChamber(Element):
    """Choked-throat closure from the chamber node to ambient.

    Residual [Pa]: p_c - eta_c* * c*(p_c, MR) * mdot / A_t. MR comes from the
    injector element flows (declared in depends_on so the solver differentiates it).
    """

    def __init__(self, name, cea, throat_area, eta_cstar, eta_cf,
                 ox_elements, fuel_core_elements, fuel_film_elements=(), mr_includes_film=False):
        super().__init__(name, fluid=None)
        self.cea, self.throat_area = cea, throat_area
        self.eta_cstar, self.eta_cf = eta_cstar, eta_cf
        self.ox, self.core, self.film = tuple(ox_elements), tuple(fuel_core_elements), tuple(fuel_film_elements)
        self.mr_includes_film = mr_includes_film
        self.depends_on = self.ox + self.core + self.film

    def mixture_ratio(self, ctx):
        ox = sum(ctx.flow(n) for n in self.ox)
        fuel = sum(ctx.flow(n) for n in self.core)
        if self.mr_includes_film:
            fuel += sum(ctx.flow(n) for n in self.film)
        return ox / fuel if fuel > 1e-9 else self.cea.mr[-1]

    def residual(self, p_up, p_dn, mdot, ctx):
        mr = self.mixture_ratio(ctx)
        return p_up - self.eta_cstar * self.cea.cstar(p_up, mr) * mdot / self.throat_area

    def thrust(self, pc, mr):
        return self.eta_cf * self.cea.cf(pc, mr) * pc * self.throat_area

    def info(self, p_up, p_dn, mdot, ctx):
        mr = self.mixture_ratio(ctx)
        F = self.thrust(p_up, mr)
        return {"mixture_ratio": mr, "thrust": F, "cstar": self.cea.cstar(p_up, mr),
                "cf": self.cea.cf(p_up, mr), "isp": F / (mdot * 9.80665) if mdot > 0 else 0.0,
                "t_comb": self.cea.t_comb(p_up, mr)}
