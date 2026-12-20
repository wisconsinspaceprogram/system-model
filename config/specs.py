"""
System specifications for the WISP pressure-fed LOX/IPA propulsion system.

All values are SI internally - enter them with the unit constants below
(e.g. `500 * PSI`, `0.5 * INCH`). Pressures are ABSOLUTE.

Source tags (provenance only - the values are copied here and this package has no
runtime dependence on any other folder):
  [FC-FLAM]  legacy/flight_calculator/FlamingoModel.py (superseded by this model)
  [FC-HB]    legacy/flight_calculator/HB engine CEA.py (ported to physics/engine_performance.py)
  [FC-MAIN]  Main_Flight_Calculator.py in the flight-sim repo, formerly Flight-Calculator
             (ported to flight/)
  [N2]       n2_blowdown/gas_blowdown.py, run_gas_blowdown.py
  [PID]      Rocket P&ID 4_15_26 (topology only)
  [USER]     Specified by the team (Nov 2026)
  [AE873]    Aqua Environment 873-1500 O&M manual drw 875-1500 (valvesandregulators.aquaenvironment.com)
  [AE873-FC] Aqua Environment drw 1034 Regulator Flow Charts (see regulator_charts.py)
  [SF3695]   Strataflo No. 3695RB check valve, 1/2" (strataflo.com/product/no-3695rb-check-valve)
  [HL410]    Ham-Let H-410-SS-N-1/2-1/3PSI check valve (distributor listing)
  [PDR]      Ullage Gas Diffuser PDR (G. Han)
  [VWF]      Test Data Analysis/Venturi Water Flow Analysis.ipynb (water tests, Feb 2026)
  [HF 3-29-26] Test Data Analysis: 3-29-26 Flamingo-1 hotfire (measured c* efficiency)
  [PH]       PLACEHOLDER - replace with real hardware data
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from physics.fluids import IdealGas, Liquid
from physics.regulator_charts import Aqua873Droop, VolumeFlowDroop

# ---------------------------------------------------------------- units
PSI = 6894.757293168
INCH = 0.0254
LBF = 4.4482216152605
LBM = 0.45359237
FT = 0.3048
G0 = 9.80665
P_ATM = 101325.0

ROUGHNESS_DRAWN_TUBE = 1.5e-6   # m, drawn stainless tube

# Common tube IDs (OD - 2*wall)
TUBE_1_4_ID = (0.250 - 2 * 0.035) * INCH    # 1/4" x 0.035"
TUBE_3_8_ID = (0.375 - 2 * 0.035) * INCH    # 3/8" x 0.035"
TUBE_1_2_ID = (0.500 - 2 * 0.049) * INCH    # 1/2" x 0.049"


@dataclass
class Line:
    length: float                   # [m]
    diameter: float                 # inner diameter [m]
    n_bends: int = 0                # number of 90-degree tube bends
    bend_r_over_d: float = 3.0
    rise: float = 0.0               # z_out - z_in along thrust axis [m]; negative = flowing "down" toward engine
    roughness: float = ROUGHNESS_DRAWN_TUBE
    extra_K: float = 0.0            # fittings and valves not modeled separately, on this line's velocity


# ---------------------------------------------------------------- fluids
@dataclass
class Fluids:
    pressurant: IdealGas = field(default_factory=lambda: IdealGas("N2", 28.0134e-3, 1.4, 1.8e-5))   # [N2]
    lox: Liquid = field(default_factory=lambda: Liquid("LOX", rho=1141.0, mu=1.9e-4, p_vap=1.0e5))   # rho [FC-FLAM]; mu, p_vap @ ~90 K
    ipa: Liquid = field(default_factory=lambda: Liquid("IPA", rho=786.0, mu=2.4e-3, p_vap=4.4e3))    # rho [Tank_Blowdown_Model]; mu, p_vap @ 20 C


# ---------------------------------------------------------------- engine
@dataclass
class EngineSpec:
    thrust: float = 1000 * LBF                      # [USER]
    chamber_pressure: Optional[float] = 500 * PSI + P_ATM   # [USER] 500 psig; set -> throat is sized for the thrust
    throat_diameter: Optional[float] = None         # set (and chamber_pressure=None) -> Pc solved from thrust
    # MR is an OUTPUT set by injector + feed hardware. This is only the starting guess
    # for the solver ([FC-FLAM] output, previously used as an input in [FC-MAIN]).
    mixture_ratio_guess: float = 1.066
    expansion_ratio: float = 5.0                    # [FC-FLAM]
    contraction_ratio: float = 5.2                  # [USER] (matches FC-HB 3 in chamber)
    eta_cstar: float = 0.90                         # [FC-FLAM]
    eta_cf: float = 1.0                             # [FC-FLAM] (no C_F efficiency applied there)
    ambient_pressure: float = P_ATM                 # sea-level static fire
    cea_ox: str = "LOX"
    cea_fuel: str = "Isopropanol"
    mr_includes_film: bool = False                  # [USER] MR = ox / core fuel; film adds to total flow only


@dataclass
class InjectorSpec:                                 # geometry [FC-FLAM]
    # Cd [CF]: measured on the 10-24-26 cold flows (water, Flamingo-2 injector; mean 0.650 LOX, 0.659 IPA), was the
    # design 0.61 / 0.58 [FC-FLAM]. The IPA value lumps core and film, so both carry it.
    ox_holes: int = 24
    ox_d: float = 1.7e-3
    ox_cd: float = 0.65026                          # [CF] 0.61 x 1.066
    fuel_holes: int = 24
    fuel_d: float = 1.85e-3
    fuel_cd: float = 0.65888                        # [CF] 0.58 x 1.136
    film_holes: int = 42
    film_d: float = 0.51e-3
    film_cd: float = 0.65888                        # [CF] as the core


# ---------------------------------------------------------------- pressurant side
@dataclass
class CopvSpec:
    volume: float = 5e-3            # [USER]
    pressure: float = 4000 * PSI    # [USER] fill pressure
    temperature: float = 300.0      # [N2]


@dataclass
class CheckValveSpec:
    cv: float
    crack_pressure: float


@dataclass
class DiffuserSpec:
    """In-tank pressurant diffuser: inlet bore (sudden expansion from the line) + radial holes."""
    body_d: float
    n_holes: int
    hole_d: float
    hole_cd: float


@dataclass
class PressSpec:
    tc_probe_d: float = 0.125 * INCH                        # [N2] "1/8in TC"
    hp_valve_cv: float = 10.0                               # [USER] HP N2 ball valve directly after the COPV
    hp_line: Line = field(default_factory=lambda: Line(0.4, TUBE_1_4_ID, n_bends=2))          # HP valve -> regulator [PH]
    regulator_cv: float = 0.8                               # [AE873] wide-open Cv (0.23 in orifice)
    # [USER] 732 psig, Dec 2026: the backsolve for 1000 lbf at Pc 500 psig with the measured Cd and the cold-flow
    # droop. None -> solved again. Zero-flow outlet with the inlet at the COPV fill pressure. Fixed, the throat is
    # still sized from thrust and Pc, so thrust and Pc land within about 0.1 % of their targets.
    regulator_setpoint: Optional[float] = 732 * PSI + P_ATM
    # [CF] linear in N2 volume flow, fitted to the 10-24-26 stand cold flows (physics.regulator_charts.VolumeFlowDroop).
    # The fit lumps the stand's press lines with the regulator, so it may overstate the flight droop. Aqua873Droop()
    # is the manufacturer chart [AE873-FC]; a number is Pa per kg/s.
    regulator_droop: object = field(default_factory=lambda: VolumeFlowDroop(73.5, Fluids().pressurant.R))
    regulator_spe: float = 0.035                            # [AE873] 35 psi outlet rise per 1000 psi inlet drop
    # [USER] Dec 2026 ballpark, reference only, from before the 732 psig default above: a flight thrust profile close to the
    # stand hotfire's. The flight feed lines are much shorter than the stand's, so far less is lost below the
    # regulator than on the stand (812 psig setpoint, ~680 psig tanks; config/stand.py). Flight tanks and fluid
    # routing are not final.
    flight_setpoint_estimate: float = 770 * PSI + P_ATM     # [USER] ~770 psig
    flight_tank_estimate: float = 630 * PSI + P_ATM         # [USER] ~630 psig in both tanks during the burn
    reg_out_line: Line = field(default_factory=lambda: Line(0.2, TUBE_3_8_ID, n_bends=1))     # [PH]
    manifold_line: Line = field(default_factory=lambda: Line(0.3, TUBE_3_8_ID, n_bends=1))    # [PH]
    ipa_check_valve: CheckValveSpec = field(default_factory=lambda: CheckValveSpec(
        cv=3.8, crack_pressure=1.5 * PSI))                  # [SF3695] Cv 3.8, crack 1-2 psi
    lox_check_valve: CheckValveSpec = field(default_factory=lambda: CheckValveSpec(
        cv=1.68, crack_pressure=PSI / 3))                   # [HL410] Cv 1.68, crack 1/3 psi
    ipa_line: Line = field(default_factory=lambda: Line(0.6, TUBE_3_8_ID, n_bends=2))         # manifold -> IPA tank [PH]
    lox_line: Line = field(default_factory=lambda: Line(1.2, TUBE_3_8_ID, n_bends=2))         # manifold -> LOX tank [PH]
    # None = plain tube discharging into the ullage (K = 1)
    lox_diffuser: Optional[DiffuserSpec] = field(default_factory=lambda: DiffuserSpec(
        body_d=1.0 * INCH, n_holes=40, hole_d=3.905e-3, hole_cd=0.61))                      # [PDR]
    ipa_diffuser: Optional[DiffuserSpec] = None             # [USER] no IPA diffuser


# ---------------------------------------------------------------- tanks and feed lines
TANK_ID = 8.0 * INCH - 2 * 3e-3    # [USER] 8 in OD, 3 mm wall


@dataclass
class TankSpec:
    inner_diameter: float = TANK_ID     # for liquid head (cylinder approximation)
    volume: Optional[float] = None      # None -> load volume / (1 - ops.initial_ullage_fraction)
    load: Optional[float] = None        # propellant mass [kg]; None -> burn_time * mdot * (1 + margin)
    ullage_temperature: float = 300.0   # [USER] initial ullage gas temperature


@dataclass
class VenturiSpec:
    """Test-stand flowmeter venturi (not on the flight vehicle). Angles are HALF-angles [USER]."""
    throat_d: float
    cd: float                           # [VWF] measured in water tests
    inlet_d: float = 0.5 * INCH         # [VWF]
    inlet_half_angle_deg: float = 6.5   # [USER] (enters the model only through Cd)
    diffuser_half_angle_deg: float = 10.5   # [USER]


@dataclass
class FeedSpec:
    tank_outlet_K: float = 0.5                  # sharp-edged tank outlet [PH]
    tank_to_valve: Line = field(default_factory=lambda: Line(0.5, TUBE_1_2_ID, n_bends=1))    # [PH]
    venturi: Optional[VenturiSpec] = None       # used only when ops.include_venturis (test stand)
    main_valve_cv: float = 15.0                 # main ball valve
    valve_to_injector: Line = field(default_factory=lambda: Line(0.4, TUBE_1_2_ID, n_bends=2, rise=-0.4))  # [PH]


# ---------------------------------------------------------------- vehicle / flight
@dataclass
class VehicleSpec:
    """1D vertical flight model inputs (flight/trajectory.py)."""
    dry_mass: float = 126.0 * LBM       # [FC-MAIN] OpenRocket, Recovery Calcs 02/14/26 (122 + 4 lbm)
    diameter: float = 8.0 * INCH        # [FC-MAIN] reference diameter for drag (0.2032 m)
    launch_altitude: float = 0.0        # [m] above sea level (ISA)
    drag_model: str = "mjolnir_extended"    # [FC-MAIN] "mjolnir_extended", "mjolnir" or "none"
    cd_scale: float = 1.0               # multiplier on the drag model
    altitude_thrust_correction: bool = True  # add (p_sl - p_amb(h)) * A_exit to the sea-level thrust


# ---------------------------------------------------------------- operations / solver
@dataclass
class OperationsSpec:
    include_venturis: bool = False      # False = flight vehicle; True = test-stand venturis in both feeds
    burn_time: float = 8.0              # [USER] propellant load sizing
    load_margin: float = 0.10           # [USER] 10% extra propellant
    initial_ullage_fraction: float = 0.10   # [USER] tank volume sizing when TankSpec.volume is None
    injector_stiffness_warn: float = 0.08   # warn below this dP/Pc ([USER] ~10% stable in hotfire)
    accel: float = G0                   # axial acceleration for liquid head (static fire = g0)
    residual_fraction: float = 0.02     # burn ends when a tank reaches this fraction of its load
    copv_relief_margin: Optional[float] = 250 * PSI # [USER] COPV RV = nominal COPV pressure + 250 psi (None = no RV)
    downstream_relief: float = 800 * PSI + P_ATM    # [USER] 800 psig RVs on tanks / everything after the reg
    relief_nodes: Optional[tuple] = None            # None -> DOWNSTREAM_RELIEF_NODES (flight vehicle)


DOWNSTREAM_RELIEF_NODES = ("reg_out", "reg_out_pt", "press_manifold", "lox_ullage", "ipa_ullage")


def relief_settings(cfg):
    """Node -> relief valve set pressure [Pa abs] (used for warnings and blowdown margins)."""
    out = {}
    if cfg.ops.copv_relief_margin is not None:
        out["copv"] = cfg.copv.pressure + cfg.ops.copv_relief_margin
    nodes = DOWNSTREAM_RELIEF_NODES if cfg.ops.relief_nodes is None else cfg.ops.relief_nodes
    out.update({n: cfg.ops.downstream_relief for n in nodes})
    return out


@dataclass
class SystemConfig:
    fluids: Fluids = field(default_factory=Fluids)
    engine: EngineSpec = field(default_factory=EngineSpec)
    injector: InjectorSpec = field(default_factory=InjectorSpec)
    copv: CopvSpec = field(default_factory=CopvSpec)
    press: PressSpec = field(default_factory=PressSpec)
    lox_tank: TankSpec = field(default_factory=TankSpec)
    ipa_tank: TankSpec = field(default_factory=TankSpec)
    lox_feed: FeedSpec = field(default_factory=lambda: FeedSpec(
        main_valve_cv=20.0,                                                                 # [USER]
        venturi=VenturiSpec(throat_d=9 / 32 * INCH, cd=0.964),     # [USER] throat; [VWF] mean of 6 tests, 0.93-0.99
        valve_to_injector=Line(0.6, TUBE_1_2_ID, n_bends=2, rise=-0.6)))                   # [PH]
    ipa_feed: FeedSpec = field(default_factory=lambda: FeedSpec(
        main_valve_cv=15.0,                                                                 # [USER]
        venturi=VenturiSpec(throat_d=5 / 16 * INCH, cd=0.989)))    # [USER] throat; [VWF] mean of 2 tests, 0.96-1.02
    ops: OperationsSpec = field(default_factory=OperationsSpec)
    vehicle: VehicleSpec = field(default_factory=VehicleSpec)
    stand: Any = None       # config.stand.StandSpec, set by stand_config for the test stand


def default_config():
    return SystemConfig()
