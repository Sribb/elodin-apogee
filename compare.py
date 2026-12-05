"""After the flight: how did the prediction do?

  .venv/bin/python compare.py C6-5 352        # altimeter said 352 m
  .venv/bin/python compare.py C6-5 1150 ft    # or in feet

Prints the error against the nominal prediction and where the real flight falls among the
Monte Carlo runs (percentile). Appends the result to flights.csv so every flight is kept.
"""

import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FT = 0.3048


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    motor, value = argv[1], float(argv[2])
    measured = value * FT if len(argv) > 3 and argv[3].lower().startswith("f") else value
    res = json.loads((HERE / "results.json").read_text())["motors"]
    if motor not in res:
        sys.exit(f"unknown motor {motor}; choose from {', '.join(res)}")
    r = res[motor]
    mc = np.array(r["mc_apogees_m"])
    pct = float((mc < measured).mean() * 100)
    err = measured - r["nominal_apogee_m"]
    inside = r["mc_p05_m"] <= measured <= r["mc_p95_m"]
    print(f"{motor}: measured {measured:.1f} m ({measured / FT:.0f} ft)")
    print(f"  predicted {r['nominal_apogee_m']:.1f} m, so the error is {err:+.1f} m ({err / r['nominal_apogee_m'] * 100:+.1f}%)")
    print(f"  {pct:.0f}% of the {len(mc)} Monte Carlo flights went lower than this")
    print(f"  {'INSIDE' if inside else 'OUTSIDE'} the 90% range ({r['mc_p05_m']:.0f} to {r['mc_p95_m']:.0f} m)")
    if not inside:
        hint = "too much drag or mass in the model" if measured > r["mc_p95_m"] else "drag or mass is higher than modeled"
        print(f"  A miss this size usually means {hint}. Re-measure, then try cd_scale in rocket_config.py.")
    log = HERE / "flights.csv"
    new = not log.exists()
    with log.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "motor", "measured_m", "predicted_m", "error_m", "percentile", "inside_90"])
        w.writerow([dt.date.today().isoformat(), motor, round(measured, 1), r["nominal_apogee_m"],
                    round(err, 1), round(pct), inside])
    print(f"  saved to {log.name}")


if __name__ == "__main__":
    main(sys.argv)
