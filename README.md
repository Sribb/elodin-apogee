# How well can Elodin predict a rocket's apogee?

A 6-DOF rocket simulation built on [Elodin](https://github.com/elodin-sys/elodin), checked against
**real altimeter data** from rockets other teams flew, then used to predict a small hobby rocket.

1. **Validate** ([VALIDATION.md](VALIDATION.md)): two university rockets that really flew, entered exactly as
   their teams described them, with the real weather for that hour. Elodin lands within **2.5%** of both
   altimeters with nothing tuned to the logs.

   | Rocket | Altimeter | This sim (Elodin) | Error |
   |---|---|---|---|
   | Bella Lui (EPFL, 2020, K828 motor) | 459 m | 448 m | -2.4% |
   | NDRT (Notre Dame, 2020, L1395 motor) | 1320 m | 1287 m | -2.5% |

   ![validation](plots/validation.png)

2. **Predict** ([RESULTS.md](RESULTS.md)): an Estes Alpha III on A8-3, B6-4 and C6-5 motors, with a
   Monte Carlo range (200 flights per motor) and a table of which inputs matter most.

## How it works

| File | What it does |
|---|---|
| `sim_elodin.py` | The flight in Elodin: thrust, gravity, drag, Barrowman normal force at the center of pressure, pitch damping, wind and air density that change with height, a launch rail, and mass and CG that change as the motor burns. RK4. Flies any rocket described as a set of tables. |
| `aero.py` | Barrowman stability (nose, transitions, fins) and a part-by-part drag estimate (skin friction, base, fin edges, lug), following the OpenRocket technical documentation. |
| `motors.py` | Reads `.eng` thrust curves and works out motor mass as the propellant burns. |
| `validation.py` | The two real flights: rocket data, ERA5 weather and altimeter logs from RocketPy's open validation set. |
| `rocket_config.py` | The Alpha III. Every number is tagged PUBLISHED, ESTIMATE or CHOICE. |
| `predict.py` | Alpha III nominal flights, Monte Carlo, sensitivity table, plots. |
| `check_1d.py` | An independent straight-up solver in plain NumPy. With no wind it must agree with Elodin within 1% (it agrees within 0.01%). |
| `compare.py` | If the Alpha III is ever flown with an altimeter: error and where the flight lands in the Monte Carlo spread. |

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python elodin polars matplotlib netCDF4
.venv/bin/python validation.py   # real flights, about 10 s
.venv/bin/python sim_elodin.py   # Alpha III nominal flights, about 6 s
.venv/bin/python check_1d.py     # cross-check
.venv/bin/python predict.py      # full prediction, about 20 min (MC_RUNS=50 for a quick one)
```

## Things I learned building it

- **Check the data files.** One of the two NAR A8 curves on ThrustCurve stops at 0.53 s (the motor burns
  0.73 s), and the B6 curve is from a B6-0 booster, which is 3.5 g lighter than the B6-4 you would fly.
- **The ejection charge fires before apogee** on all three Alpha III motors: the recommended delays are
  about 0.4 to 1.1 s short of the coast to apogee for this rocket.
- **Mass is the biggest lever on a small rocket.** Each gram costs the Alpha III 2 to 3 m; a 10 g altimeter
  costs 20 to 30 m. Wind barely matters for a stable rocket off a vertical rod.
- **Elodin notes (v0.16.2 from pip, Apple Silicon Mac):** the default IREE backend failed to load
  (`required module features [Ch]`), so this uses `backend="jax"`. One `World.run` works per process, so each
  flight runs in a fresh process with its own database port, which also makes the Monte Carlo parallel.

## Limits

No parachutes (the sims stop mattering at apogee). The Alpha III's fin and nose sizes are estimates
because I could not find them published; the validation rockets use their teams' own numbers. Drag
curves are converted from Mach with the ground speed of sound. Pitch inertia is a thin-rod estimate.

## Data and credits

- Validation rockets, drag curves, ERA5 weather and flight logs: [RocketPy](https://github.com/RocketPy-Team/RocketPy)
  (MIT license) `docs/examples` and `data/`, from the EPFL Rocket Team and the Notre Dame Rocketry Team.
- Model rocket thrust curves: [ThrustCurve.org](https://www.thrustcurve.org), from NAR certification data.
- Barrowman equations and drag build-up: Barrowman and Barrowman (1966); Niskanen, *OpenRocket technical documentation* (2013).
- Idea: Dan Driscoll at Elodin suggested predicting a rocket's apogee with the rocket example.
