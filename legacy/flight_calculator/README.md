# Legacy Flight-Calculator engine and system scripts

Verbatim copies of the engine and system-pressure scripts from the old
[Flight-Calculator](https://github.com/wisconsinspaceprogram/flight-sim) repo (now `flight-sim`),
taken at commit `cc6cd52` ("Update engine and flight parameters"). They were moved here when that
repo became the vehicle flight simulation, so the engine work lives with the system model.

They are kept for reference and comparison. The system model does not import them.

| script | superseded by (in this repo) | spec tag in `config/specs.py` |
|---|---|---|
| `FlamingoModel.py` | the whole nodal model (`model/`, `solver/`) | `[FC-FLAM]` |
| `HB engine CEA.py` | `physics/engine_performance.py`, `run_engine.py` | `[FC-HB]` |
| `Spaceshot engine CEA.py` | `physics/engine_performance.py`, `run_engine.py` | |
| `HB engine CoolProp (documentation).py` | (documentation example only) | |

The 1D flight calculator (`Main_Flight_Calculator.py`) stays in the
[flight-sim](https://github.com/wisconsinspaceprogram/flight-sim) repo. Its port is in `flight/`
(spec tag `[FC-MAIN]`).

## Running them

Each script is standalone. Run them from this folder with the system model's environment:

```powershell
..\..\.venv\Scripts\python.exe "HB engine CEA.py"
```

`HB engine CoolProp (documentation).py` also needs `CoolProp` and `pint`, which are not in
`requirements.txt`.
