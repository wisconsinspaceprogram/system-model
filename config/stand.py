"""
Test-stand hardware, planned hotfire tests and valve sequence.

Pressures are SI absolute internally; the stand is specified in psig.
[USER] = team, Dec 2026.  [PH] = PLACEHOLDER, replace with a measurement.
[CF] = fitted to the 10-24-26 cold flows (water through the stand, Tests 07-11; see StandCalibration).
"""

from dataclasses import dataclass, field, replace

from config.specs import (INCH, P_ATM, PSI, CopvSpec, Line, TankSpec,
                          default_config)
from physics.regulator_charts import Aqua873Droop, VolumeFlowDroop

DESIGN_CD = {"ox": 0.61, "fuel": 0.58}              # [FC-FLAM] injector design Cd (film as fuel)
MEASURED_CD = {"ox": 0.65026, "fuel": 0.65888}      # [CF] the defaults in config/specs.py and config/engines.py


def psig(p):
    """Gauge psi -> Pa absolute."""
    return p * PSI + P_ATM


def to_psig(pa):
    return (pa - P_ATM) / PSI


@dataclass(frozen=True)
class StandCalibration:
    """[CF] Stand values fitted to the quasi-steady windows of the 10-24-26 cold flows (Tests 08-11, flow-squared
    weighted; Test 07 held back as a check). Each applies to the stand only, on top of the design values in
    config/specs.py and config/engines.py. The PTs split each leg into segments, so each value lumps every
    component between two PTs. StandCalibration.none() gives the design values.

    The measured injector Cd (0.650 LOX, 0.659 IPA, against the design 0.61 / 0.58) and the volume-flow droop are
    now the defaults in config/specs.py and config/engines.py, so they apply to flight as well. Here the Cd scales
    are 1 and the droop restates the default; none() gives the design Cd and the Aqua chart. K is on the 0.442 in
    tube.
    """
    lox_injector_cd_scale: float = 1.0          # injector Cd x this; the measured Cd is the engine's default
    ipa_injector_cd_scale: float = 1.0          # core and film
    lox_tank_exit_extra_K: float = 2.20         # tank to the venturi inlet PT, added at the tank exit
    ipa_tank_exit_extra_K: float = 2.01
    lox_injector_line_extra_K: float = 4.11     # venturi inlet PT to the manifold, added to the hardline
    ipa_injector_line_extra_K: float = 2.64
    regulator_droop_psi_per_lps: float = 73.5   # regulator and press lines, linear in N2 volume flow
                                                # (physics.regulator_charts.VolumeFlowDroop); 0 = Aqua chart

    @classmethod
    def none(cls):
        """The design values: no calibration"""
        return cls(DESIGN_CD["ox"] / MEASURED_CD["ox"], DESIGN_CD["fuel"] / MEASURED_CD["fuel"],
                   0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class StandSpec:
    # bottle: Airgas size 200 N2, ~44 L water volume, ~230 scf at 2265 psig, fresh for every test [USER]
    bottle_volume: float = 44e-3
    bottle_pressure: float = psig(2265)     # before tank pre-press
    bottle_temperature: float = 300.0
    regulator_setpoint: float = psig(812)   # [CF] 500 psig mean Pc over a 7 s burn with the cold-flow calibration
                                            # (was 650 [USER]); also the pre-press (lock-up) pressure
    target_pc: float = psig(500)            # [USER] reference only
    target_tank: float = psig(680)          # [CF] reference only: burn-mean tank pressure predicted at the 812
                                            # psig setpoint. 630 psig is the flight tank estimate (specs.PressSpec)

    npt_d: float = 0.5 * INCH               # [PH] bore of the 1/2" NPT tees / fittings
    press_valve_cv: float = 18.7            # [USER] McMaster / Keckley 1/2" class 900 2220 WOG
    ipa_main_cv: float = 18.7               # [USER] same valve
    lox_main_cv: float = 28.0               # [USER] Avco series 1100 1/2" ball valve
    flex_d: float = 0.5 * INCH              # [USER] smooth plastic liner
    flex_length: float = 0.9                # [USER]
    tube_d: float = 0.442 * INCH            # [USER]
    prevalve_length: float = 0.5            # [USER] approx., tank outlet -> main valve, tube only
    prevalve_bend_radius: float = 3.0 * INCH    # [USER]
    lox_hardline_length: float = 1.75       # [USER]
    ipa_hardline_length: float = 1.75       # [USER]
    tc_probe_d: float = 0.125 * INCH        # [PH] feed-line TC probe

    lox_tank_volume: float = 30.5e-3        # [CF] only 30-31 L runs dry when gas reached the venturi in both
                                            # cold-flow blowdowns (9.2 needs 30.1 L, 11.2 needs 30.9 L); was a
                                            # guess of 45 L. Not measured: check with a known fill of water
    lox_tank_id: float = 12.0 * INCH        # [USER] "like 12 in"
    lox_fill: float = 2.0 / 3.0             # [USER]
    ipa_tank_volume: float = 14e-3          # [USER] re-measured
    ipa_tank_id: float = 4.5 * INCH         # [USER]
    ipa_fill: float = 0.98                  # [USER] 2 % ullage
    ullage_temperature: float = 300.0       # [USER] relatively warm pressurant
    relief: float = psig(900)               # [USER] all RVs; tank MAWP >= 1500 psi
    calibration: StandCalibration = field(default_factory=StandCalibration)    # [CF]

    def prepress_bottle_pressure(self, gas):
        """Bottle pressure after pressing both ullages from ambient (isothermal)."""
        v_ull = (self.lox_tank_volume * (1 - self.lox_fill) + self.ipa_tank_volume * (1 - self.ipa_fill))
        return self.bottle_pressure - (self.regulator_setpoint - P_ATM) * v_ull / self.bottle_volume


def stand_config(engine, spec=None):
    """SystemConfig for `engine` mounted on the stand (see model/stand.py for the topology)."""
    s = spec or StandSpec()
    cfg = engine.apply_to(default_config())
    cfg.copv = CopvSpec(volume=s.bottle_volume, temperature=s.bottle_temperature,
                        pressure=s.prepress_bottle_pressure(cfg.fluids.pressurant))
    cfg.press.regulator_setpoint = s.regulator_setpoint
    cfg.press.lox_diffuser = None
    for p, vol, d, fill in (("lox", s.lox_tank_volume, s.lox_tank_id, s.lox_fill),
                            ("ipa", s.ipa_tank_volume, s.ipa_tank_id, s.ipa_fill)):
        setattr(cfg, f"{p}_tank", TankSpec(inner_diameter=d, volume=vol,
                                           load=vol * fill * getattr(cfg.fluids, p).rho,
                                           ullage_temperature=s.ullage_temperature))
        feed = getattr(cfg, f"{p}_feed")
        feed.main_valve_cv = getattr(s, f"{p}_main_cv")
        feed.tank_to_valve = Line(s.prevalve_length, s.tube_d, n_bends=1,
                                  bend_r_over_d=s.prevalve_bend_radius / s.tube_d)
        feed.valve_to_injector = Line(getattr(s, f"{p}_hardline_length"), s.tube_d, n_bends=2,
                                      extra_K=getattr(s.calibration, f"{p}_injector_line_extra_K"))
        feed.tank_outlet_K += getattr(s.calibration, f"{p}_tank_exit_extra_K")
    c = s.calibration
    cfg.injector = replace(cfg.injector, ox_cd=cfg.injector.ox_cd * c.lox_injector_cd_scale,
                           fuel_cd=cfg.injector.fuel_cd * c.ipa_injector_cd_scale,
                           film_cd=cfg.injector.film_cd * c.ipa_injector_cd_scale)
    cfg.press.regulator_droop = (VolumeFlowDroop(c.regulator_droop_psi_per_lps, cfg.fluids.pressurant.R)
                                 if c.regulator_droop_psi_per_lps else Aqua873Droop())
    cfg.ops.include_venturis = True
    cfg.ops.copv_relief_margin = None
    cfg.ops.downstream_relief = s.relief
    cfg.ops.relief_nodes = ("reg_out", "press_manifold", "lox_ullage", "ipa_ullage")
    cfg.stand = s
    return cfg


# ---------------------------------------------------------------- tests and sequence
@dataclass(frozen=True)
class HotfireTest:
    name: str
    burn_time: float        # [s] ideal LOX main open time (instant valves)


TESTS = (HotfireTest("Test 1", 2.0), HotfireTest("Test 2", 5.0), HotfireTest("Test 3", 7.0))

BURN = "burn"       # this wait is set from the test burn time

# The stand sequence as supplied [USER]; only the BURN wait changes between tests. It was supplied
# as 1.0 s (LOX open to close commands 1.5 s apart). Valves take ~0.6 s to move, so the team treats
# that as an ideal 2 s burn. HotfireTest.burn_time is the IDEAL duration: the model's close commands
# are VALVE_OFFSET later than the stand's.
VALVE_OFFSET = 0.5
SEQUENCE_WAIT_AS_SUPPLIED = 1.0
SEQUENCE = (
    ("Poll", ""), ("Wait", 1.0), ("Open", "LOX Purge"), ("Open", "IPA Purge"), ("Wait", 1.0), ("Poll", ""),
    ("Wait", 2.0), ("Close", "IPA Purge"), ("Wait", 0.5), ("Fire", "Pyro 0"), ("Wait", 0.5), ("Poll", ""),
    ("Wait", 0.5), ("Open", "IPA Main"), ("Wait", 0.25), ("Open", "LOX Main"), ("Close", "LOX Purge"),
    ("Wait", 0.5), ("Poll", ""), ("Wait", BURN), ("Close", "LOX Main"), ("Open", "LOX Purge"),
    ("Wait", 0.5), ("Poll", ""), ("Wait", 0.5), ("Close", "IPA Main"), ("Open", "IPA Purge"),
    ("Wait", 2.0), ("Poll", ""), ("Wait", 8.0), ("Close", "GN2 Main"), ("Wait", 1.0), ("Close", "IPA Purge"),
    ("Close", "LOX Purge"), ("Wait", 1.0), ("Poll", ""), ("Wait", 4.0), ("Open", "IPA Tank Vent"),
    ("Open", "LOX Tank Vent"),
)


def sequence_events(burn_time):
    """[(t, action, target)] with t = 0 at the LOX main open command. Polls take no time."""
    i_open = SEQUENCE.index(("Open", "LOX Main"))
    i_burn = SEQUENCE.index(("Wait", BURN))
    fixed = sum(float(a) for act, a in SEQUENCE[i_open:i_burn] if act == "Wait")
    if burn_time <= fixed:
        raise ValueError(f"burn time must exceed {fixed} s")
    t, out = 0.0, []
    for act, arg in SEQUENCE:
        if act == "Wait":
            t += burn_time - fixed if arg == BURN else float(arg)
        else:
            out.append((t, act, arg))
    t0 = next(t for t, act, arg in out if (act, arg) == ("Open", "LOX Main"))
    return [(t - t0, act, arg) for t, act, arg in out]


def stand_wait(burn_time):
    """The sequence's BURN wait as entered on the stand (2 s ideal burn <-> 1 s wait)."""
    i = SEQUENCE.index(("Open", "LOX Main"))
    fixed = sum(float(a) for act, a in SEQUENCE[i:SEQUENCE.index(("Wait", BURN))] if act == "Wait" and a != BURN)
    return burn_time - fixed - VALVE_OFFSET


def event_time(events, action, target):
    return next(t for t, a, g in events if (a, g) == (action, target))
