# system-model — LOX/IPA pressure-fed system fluids model

Nodal network model of the full Flamingo-1 propulsion system:
COPV → HP ball valve → regulator → tank ullages → feed lines → injector → choked throat.

You give it the thrust and Pc. It back-solves the regulator setpoint, both tank pressures and
the throat size, then runs a blowdown time history. The flight setpoint is now fixed by default
at 732 psig (see Confirmed specs); `run_model.py --solve-setpoint` back-solves it again. The mixture ratio is **not** an input. One
regulator sets both tank pressures, and the injector and feed hardware decide how much of each
propellant flows, so MR comes out of the solve.

This repo is self-contained: it does not import from, or need the environment of, any other
repo. The useful parts of the old `Flight-Calculator` scripts are ported here
(flight trajectory → `flight/`, detailed CEA output → `physics/engine_performance.py`).
The original engine and system scripts are kept verbatim in `legacy/flight_calculator/`.
The standalone vehicle flight simulation (1D now, 6DOF planned) lives in
[flight-sim](https://github.com/wisconsinspaceprogram/flight-sim), formerly Flight-Calculator.

## Setup (once)

The model needs Python 3.12 (rocketcea has no wheels for newer versions yet). From inside
the repo folder (`system-model`):

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1   # creates .venv and installs requirements.txt
```

## Run

Run everything from inside the repo folder:

```powershell
.venv\Scripts\python.exe run_gui.py                 # GUI (includes the P&ID viewer)
.venv\Scripts\python.exe run_model.py               # CLI, flight vehicle: design + blowdown + trajectory
.venv\Scripts\python.exe run_model.py --test-stand  # adds the test-stand venturis (no trajectory)
.venv\Scripts\python.exe run_model.py --help        # thrust, Pc, throat, COPV, setpoint, dry mass, ...
.venv\Scripts\python.exe run_engine.py              # detailed CEA performance + T_comb/Isp vs MR plots
.venv\Scripts\python.exe run_flight.py --all        # trajectory + burn-time/thrust/dry-mass sweeps, optimum burn time
.venv\Scripts\python.exe tests\verify.py            # conservation / sanity checks
```

The **GUI** edits the most-used inputs: thrust, Pc or throat, η_c\*, COPV fill/volume/
temperature, an optional fixed regulator setpoint, load sizing, vehicle dry mass and diameter,
and flight vs. test stand. Everything else still comes from `config/specs.py`. It shows headline
numbers (including apogee), the design-point pressure table, the detailed CEA engine output (with
an on-demand T_comb/Isp sweep plot), interactive blowdown plots (zoom/pan), the blowdown summary
and the flight trajectory. **Save outputs...** writes the same files as the CLI.

**Open P&ID viewer** (top right of the GUI) draws the nodal network as a P&ID. Click any
component or node to see its type, specifications (Cv, diameters, hole counts, K, setpoints,
tank volumes, relief settings...), what it connects to, and its solved state (pressures, flow,
velocity, Re, Mach, regulator mode...). Double-click a connection in the inspector to jump to
it; mouse wheel zooms, drag pans, **Find** searches by name. After a blowdown, the time slider
shows every node pressure, element flow and tank level at any time in the burn. Before any run
it shows the topology built from the current inputs (switching to test stand adds the venturis).
The layout is computed from the branch lists in `model/system.py`, so topology changes there
show up automatically.

The CLI writes `outputs/summary.txt`, `outputs/blowdown.png`, `outputs/blowdown.csv`
(every node pressure and element mass flow vs time, in SI), and `outputs/flight.png` /
`outputs/flight.csv`. The first run with a new engine configuration builds the CEA tables
(~10 s) and caches them in `.cea_cache/`. With a cached table the network model runs even
without rocketcea installed; only new tables and `run_engine.py` need it.

## Structure

| folder / file | role |
|---|---|
| `config/specs.py` | **All specs.** Every value is tagged with its source; `[PH]` = placeholder. |
| `physics/fluids.py` | Liquid and ideal-gas property models. |
| `physics/elements.py` | Component physics: pipe, bend, tee, PT/TC port, valve (Cv), check valve, orifice, orifice array (injector, diffuser holes), venturi, diffuser, regulator. |
| `physics/regulator_charts.py` | Digitized Aqua 873 flow chart → flow-droop model; the cold-flow-fitted volume-flow droop. |
| `physics/engine.py` | CEA tables, initial engine sizing, and the choked-throat element. |
| `physics/engine_performance.py` | Full CEA point (Isp, T_comb, MW, γ, exit Mach/velocity, ...) and T_comb / Isp vs MR sweeps. |
| `flight/atmosphere.py` | ISA atmosphere. |
| `flight/aero.py` | Mach/altitude-dependent drag coefficient models. |
| `flight/trajectory.py` | 1D vertical flight on the blowdown thrust curve (or constant thrust), sweeps, optimum burn time. |
| `solver/network.py` | Nodes and elements, the residual assembly, and the Newton solver. |
| `model/system.py` | P&ID topology: the order of components in each branch. |
| `model/design.py` | T-0 back-solve (thrust, Pc → setpoint, tank pressures, throat; MR is an output). |
| `model/blowdown.py` | Transient: COPV and ullage capacitances (ODE) plus the quasi-steady network. |
| `output/report.py` | Text reports, blowdown figure, CSV. |
| `output/performance_report.py` | Engine-performance and flight reports, figures, CSV. |
| `gui/app.py` | Tkinter GUI. |
| `gui/pid_view.py` | Interactive P&ID / nodal-network viewer. |
| `tests/verify.py` | Conservation and sanity checks. |
| `legacy/flight_calculator/` | Verbatim copies of the old Flight-Calculator engine and system scripts (reference only, not imported). |
| `run_gui.py`, `run_model.py`, `run_engine.py`, `run_flight.py` | Entry points. |
| `requirements.txt`, `setup_env.ps1` | This package's own Python environment. |

Dependencies point one way: `config`/`physics` → `solver` → `model` → `flight`/`output` → `gui`/CLI.

## Flight model (ported from the legacy Main_Flight_Calculator.py)

The original calculator is `Main_Flight_Calculator.py` in the
[flight-sim](https://github.com/wisconsinspaceprogram/flight-sim) repo. `flight/` here is the
port that flies the blowdown thrust curve, so fluids and vehicle performance can run together.


- 1D vertical, constant g0, layered ISA atmosphere, drag from the legacy "Mjolnir extended"
  Cd(M, h) fit on the 8 in body diameter. Dry mass 126 lbm (OpenRocket, 02/14/26) in
  `VehicleSpec`.
- Driven by the **blowdown** thrust and nozzle flow vs time (the legacy calculator assumed
  constant thrust). The loaded propellant, residuals included, is on board at liftoff.
- The blowdown thrust is at sea-level back-pressure; in flight it is corrected by
  (p_sl − p_amb(h))·A_exit (turn off with `VehicleSpec.altitude_thrust_correction`).
- The sweeps in `run_flight.py` use constant thrust and flow from the design point, like the
  legacy script. Before the drag-altitude fix below, the port reproduced the legacy apogee
  to 0.06 % with identical inputs (the difference is tighter integrator tolerances).
- The Cd altitude increment is evaluated in km (capped at 10 km). The legacy code passed
  metres, so its altitude term saturated 10 m above the pad; this port fixes that, so the
  apogee differs slightly from the legacy script.

## How the solver works

- **Unknowns:** the pressure at every internal node and the mass flow through every element.
- **Residuals:** mass conservation at each internal node, plus **one pressure-balance residual
  per element**, `element.residual(p_up, p_dn, mdot, ctx)`.
- **Solver:** damped Newton. The mass-balance rows of the Jacobian are exact. Each element
  row is finite-differenced only over the 3–5 unknowns that element touches.
- **Boundary nodes:** the COPV, the ullages, the tank outlets (ullage pressure + liquid head)
  and ambient. Their pressures come from the ODE states.
- **Engine closure:** the chamber node closes the network with
  `p_c = η_c* · c*(p_c, MR) · ṁ / A_t`, using CEA tables.

**Adding physics inside a component never touches the solver.** Subclass `Element`
(or `LossElement`), return a residual in Pa, and list any other flows it depends on in
`depends_on`. The `ThrustChamber` element is an example: it depends on the injector flows to
get MR. The solver can also take extra design unknowns and equations. `design.py` uses this
to solve [regulator setpoint, LOX ullage pressure, IPA ullage pressure, throat area] against
[thrust, Pc, LOX gas balance, IPA gas balance] in the same Newton system as the whole network.
Propellant loads and tank volumes depend on the solved flows, so they are iterated until
consistent.

## Physics and assumptions

- **Pressurant (GN2):** bulk ideal gas, γ = 1.4, no heat transfer anywhere. The COPV blows
  down adiabatically. The regulator and lines are isenthalpic, so gas reaches the tanks at
  T_COPV. The ullage uses ideal adiabatic mixing:
  `d(m c_v T)/dt = ṁ_in c_p T_COPV − p dV/dt`.
- **Pressure convention:** node pressures are stagnation (total) pressures, and K-factor losses
  are total-pressure losses. COPV, ullage and chamber pressures are also static, because the gas
  there is at rest. Line nodes (e.g. injector manifold, line PTs) are stagnation. A PT in a line
  reads static, which is lower by ρv²/2: about 10 psi in the LOX line and 12 psi in the IPA line
  at the design point.
- **Liquids:** incompressible, no phase change. Lines are quasi-steady (no inertance). The tank
  outlet sees ullage pressure + ρ·a·h.
- **Gas-line losses:** the incompressible loss form at mean density. The report flags any
  element with Mach > 0.3 or dp/p > 10 %. The regulator itself is a compressible orifice
  that, depending on flow, is locked up, regulating, or wide open (dropout). Its outlet target
  includes flow droop (by default the droop fitted to the cold flows, in flight and on the stand;
  the manufacturer's flow chart is the alternative) and the supply-pressure effect.
- **LOX pressurant diffuser:** a sudden expansion into the 1" bore, then 40 radial holes as an
  orifice array.
- **Venturis (test stand only, `--test-stand`):** non-cavitating flowmeters. The permanent loss
  is the Cd-implied convergent loss plus the Crane conical-diffuser loss. The report gives the
  throat static pressure and the cavitation margin.
- **Steady pressurant demand at T-0:** `ṁ_gas = p_ullage · Q_liquid / (R · T_in)`. This is
  exact for adiabatic mixing at constant ullage pressure.
- **Engine:** steady state from t = 0. The MR basis is core fuel only; film coolant adds to the
  throat flow only.
- **End of burn:** the run ends when either tank reaches `ops.residual_fraction` of its load.

## Confirmed specs (in `config.py`)

- **Engine:** 1000 lbf at Pc = 500 psig (514.7 psia; was 500 psia until Dec 2026), contraction ratio 5.2. MR excludes the film coolant
  and is set by the hardware. The injector was ~10% dP/Pc in hotfire with no chugging, so the
  model warns below 8%.
- **Regulator `[AE873]`:** Aqua Environment 873-1500. Cv 0.8, 0–1500 psi outlet, 6000 psi max
  inlet. Supply-pressure effect is a 35 psi outlet rise per 1000 psi inlet drop, modeled as
  linear. The setpoint is the zero-flow outlet pressure when the inlet is at COPV fill pressure.
- **Injector Cd `[CF]`:** 0.650 LOX, 0.659 IPA core and film, measured on the 10-24-26 cold flows
  (design 0.61 / 0.58 `[FC-FLAM]`). The default in `InjectorSpec` and `Flamingo2.injector()`, so
  flight uses it too. The higher Cd lowers injector dP: at the flight design point IPA dP/Pc is
  7.2 %, under the 8 % warning.
- **Regulator droop `[CF]`:** the cold-flow fit below (`VolumeFlowDroop`, 73.5 psi per L/s) is the
  `PressSpec` default, in flight as well. It lumps the stand's press lines with the regulator, so
  it may overstate the flight droop (about 126 psi at the flight T-0 flow).
- **Regulator droop chart `[AE873-FC]`** (`Aqua873Droop()`, the alternative): from the Aqua drw 1034 flow chart, digitized in
  `regulator_charts.py`. The chart gives Q_max (SCFM) for a 10 % outlet drop vs. inlet
  (500/1500/3000 psi) and outlet pressure, capped by an outlet-limited line
  (Q_max ≈ p_out / 1.26 psig per SCFM). Half of Q_max gives 2–3 % droop, so droop is modeled as
  `0.10 · (Q/Q_max)² · p_set,gauge`. Beyond 10 % droop this is an extrapolation, and the summary
  flags it. The chart is for room-temperature gas, with no correction for colder gas.
- **Test-stand calibration `[CF]` (`config/stand.py`, `StandCalibration`):** fitted to the
  10-24-26 cold flows (water through the stand, Tests 07–11; analysis in the data-analysis repo).
  The feed-line losses and the LOX tank volume apply to the stand only. The injector Cd and the
  droop are now the model defaults (above), so the stand's Cd scales are 1.
  `StandSpec(calibration=StandCalibration.none())` gives the design values (Cd 0.61 / 0.58, the
  Aqua chart, no added K).
  - Injector Cd: 0.650 LOX (design 0.61), 0.659 IPA core and film (design 0.58); see above.
  - Feed-line losses, on the 0.442" tube: K +2.20 LOX / +2.01 IPA at the tank exit (tank to
    venturi inlet PT), K +4.11 LOX / +2.64 IPA on the hardline (venturi inlet PT to manifold).
  - Regulator droop: 73.5 psi per L/s of N2 at the outlet, linear (`VolumeFlowDroop`), about
    130 psi at hotfire flow against about 14 psi from the Aqua chart. No PT sat between the
    bottle and the ullages, so this lumps the regulator and the press lines. Fitted at 70–490
    psig lock-up; the hotfire's regulator inlet and outlet PTs will check it.
  - LOX tank volume 30.5 L (was a guess of 45 L): only 30–31 L runs dry when gas reached
    the LOX venturi in both blowdowns. Not measured directly.
  - With these, a 500 psig mean Pc over a 7 s burn needs about an 812 psig setpoint (the
    design values gave 653 psig). 812 psig is now the stand's default setpoint (was 650).
- **Flight pressures, team ballpark `[USER]` (Dec 2026):** about 770 psig at the regulator and 630 psig
  in the tanks during the burn should give a thrust profile close to the stand hotfire's. The flight
  feed lines are much shorter, so far less is lost below the regulator than on the stand (812 psig
  setpoint, ~680 psig tanks). Reference only (`PressSpec.flight_setpoint_estimate`,
  `flight_tank_estimate`); the summary prints the ballpark beside the model's values. Flight tanks
  and routing are not final.
- **Flight regulator setpoint `[USER]` (Dec 2026): 732 psig**, the `PressSpec` default. It is the
  backsolve for 1000 lbf at Pc 500 psig with the measured Cd and the fitted droop. The throat is
  still sized from thrust and Pc, so at this fixed setpoint the T-0 point is 1000.0 lbf, Pc 499.8
  psig, LOX / IPA tanks 586 / 584 psig. `--solve-setpoint` (or `regulator_setpoint = None`)
  back-solves it again.
- **Relief valves `[USER]`:** COPV RV at nominal COPV pressure + 250 psi. 800 psig RVs on the
  tanks and everything downstream of the regulator. Margins are checked at T-0 and over the
  whole blowdown.
- **Valves (all ball valves):** HP N2 valve directly after the COPV Cv 10, IPA main Cv 15, LOX
  main Cv 20.
- **Check valves:**
  - IPA `[SF3695]`: Strataflo 3695RB 1/2", Cv 3.8, cracks at 1–2 psi (modeled at 1.5 psi).
  - LOX `[HL410]`: Ham-Let H-410-SS-N-1/2-1/3PSI, Cv 1.68, cracks at 1/3 psi.
- **LOX diffuser `[PDR]`:** 1" inlet bore, 40 × 3.905 mm holes, Cd 0.61. The IPA tank has no
  diffuser (plain tube discharge, K = 1).
- **COPV:** 5 L at 4000 psia, 300 K.
- **Tanks:** 8" OD with 3 mm wall, initial ullage gas at 300 K. The load is 8 s × solved flow
  × 1.10. Tank volume is the load volume / 0.90 (10 % initial ullage), modeled as a cylinder.
- **Venturis (test stand) `[VWF]`:** 0.5" inlet, 9/32" LOX and 5/16" IPA throats, 6.5° inlet,
  10.5° diffuser (half-angles). Cd comes from the Feb 2026 water tests: LOX 0.964
  (mean of 6, 0.93–0.99, rising with Re) and IPA 0.989 (mean of 2).

## Specs still needed (current `[PH]` placeholders in `config.py`)

1. **Line routing:** for every segment, the length, tube OD × wall, bends and elevation change.
   MR is now a model output, and these feed-line losses are now the largest drops between the
   tanks and the injector.
2. **Test-stand plumbing**, which differs from flight.
