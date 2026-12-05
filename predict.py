"""Make the prediction: nominal apogee for each motor, a Monte Carlo range, and what each input is worth.

  .venv/bin/python predict.py            # about 3 minutes; writes RESULTS.md, results.json, plots/
  MC_RUNS=50 .venv/bin/python predict.py # quicker

Monte Carlo: every run draws the uncertain inputs at random (below) and flies the full 6-DOF sim.
The spread of apogees is the honest answer to "how high will it go": a range, not one number.
"""

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rocket_config import FLIGHTS, with_changes  # noqa: E402
from sim_elodin import fly_many  # noqa: E402

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
FT = 0.3048
RUNS = int(os.environ.get("MC_RUNS", "200"))
SEED = 20261205

# What I am unsure about, and how unsure. Shrink these once you measure the real rocket and launch day.
UNCERTAINTY = [
    ("drag estimate", "cd_scale", "normal, mean 1, sd 0.10 (component drag estimates are good to about 10%)"),
    ("motor thrust", "impulse_scale", "normal, mean 1, sd 0.04 (motor-to-motor variation)"),
    ("rocket mass", "rocket__dry_mass", "normal, 34 g, sd 1.5 g (glue and paint; weigh it to remove this)"),
    ("balance point", "rocket__dry_cg_from_nose", "normal, 17.5 cm, sd 1 cm (balance test removes this)"),
    ("wind", "site__wind_speed", "uniform 0 to 4 m/s (0 to 9 mph), any direction"),
    ("rod tilt", "site__rod_tilt_deg", "half-normal, sd 2 degrees, any direction"),
    ("air temperature", "site__temperature_c", "normal, 12 C, sd 4 C"),
]


def draw(rng, base):
    return with_changes(
        base,
        cd_scale=float(rng.normal(1.0, 0.10)),
        impulse_scale=float(rng.normal(1.0, 0.04)),
        rocket__dry_mass=float(rng.normal(0.034, 0.0015)),
        rocket__dry_cg_from_nose=float(rng.normal(0.175, 0.01)),
        site__wind_speed=float(rng.uniform(0.0, 4.0)),
        site__wind_heading_deg=float(rng.uniform(0, 360)),
        site__rod_tilt_deg=float(abs(rng.normal(0.0, 2.0))),
        site__rod_heading_deg=float(rng.uniform(0, 360)),
        site__temperature_c=float(rng.normal(12.0, 4.0)),
    )


# One-at-a-time changes from nominal: which measurement is worth the most?
SENSITIVITY = [
    ("+1 g of mass (an altimeter weighs 5 to 15 g)", dict(rocket__extra_mass=0.001)),
    ("+10 g altimeter in the nose", dict(rocket__extra_mass=0.010)),
    ("drag 10% higher", dict(cd_scale=1.10)),
    ("motor 4% weaker", dict(impulse_scale=0.96)),
    ("wind 2 m/s (4.5 mph)", dict(site__wind_speed=2.0)),
    ("wind 4 m/s (9 mph)", dict(site__wind_speed=4.0)),
    ("rod tilted 5 degrees", dict(site__rod_tilt_deg=5.0)),
    ("cold day, 0 C", dict(site__temperature_c=0.0)),
]


def at_time(r, key, t):
    return float(np.interp(t, r["t"], r[key]))


def main():
    PLOTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    names = list(FLIGHTS)
    jobs = [FLIGHTS[n] for n in names]
    sens_jobs = [(n, label, with_changes(FLIGHTS[n], **kw)) for n in names for label, kw in SENSITIVITY]
    mc_jobs = [(n, draw(rng, FLIGHTS[n])) for n in names for _ in range(RUNS)]
    print(f"flying {len(jobs)} nominal + {len(sens_jobs)} sensitivity + {len(mc_jobs)} Monte Carlo runs")
    every = fly_many(jobs + [j[2] for j in sens_jobs] + [j[1] for j in mc_jobs])
    nominal = dict(zip(names, every[: len(jobs)]))
    sens = every[len(jobs) : len(jobs) + len(sens_jobs)]
    mc = every[len(jobs) + len(sens_jobs) :]

    results = {"monte_carlo_runs_per_motor": RUNS, "seed": SEED, "motors": {}}
    for n in names:
        r = nominal[n]
        ap = np.array([m["apogee_m"] for (mn, _), m in zip(mc_jobs, mc) if mn == n])
        ej_t = r["ejection_time_s"]
        results["motors"][n] = {
            "nominal_apogee_m": round(r["apogee_m"], 1),
            "nominal_apogee_ft": round(r["apogee_m"] / FT),
            "apogee_time_s": round(r["apogee_time_s"], 2),
            "ejection_time_s": round(ej_t, 2),
            "speed_at_ejection_m_s": round(at_time(r, "speed", ej_t), 1),
            "height_at_ejection_m": round(at_time(r, "z", ej_t), 1),
            "max_speed_m_s": round(r["max_speed"], 1),
            "rod_exit_speed_m_s": round(r["rod_exit_speed"], 1),
            "stability_calibers": round(r["stability_cal"], 2),
            "liftoff_mass_g": round(r["liftoff_mass_g"], 1),
            "mc_median_m": round(float(np.median(ap)), 1),
            "mc_p05_m": round(float(np.percentile(ap, 5)), 1),
            "mc_p95_m": round(float(np.percentile(ap, 95)), 1),
            "mc_sd_m": round(float(ap.std()), 1),
            "mc_apogees_m": [round(float(x), 2) for x in ap],
            "sensitivity_m": {
                label: round(s["apogee_m"] - r["apogee_m"], 1) for (sn, label, _), s in zip(sens_jobs, sens) if sn == n
            },
        }
    (HERE / "results.json").write_text(json.dumps(results, indent=1))
    plot_flights(nominal)
    plot_monte_carlo(names, mc_jobs, mc, results)
    write_results_md(results)
    print((HERE / "RESULTS.md").read_text())


def plot_flights(nominal):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n, r in nominal.items():
        (line,) = ax.plot(r["t"], r["z"], label=f"{n}: {r['apogee_m']:.0f} m")
        ej = r["ejection_time_s"]
        ax.plot([ej], [at_time(r, "z", ej)], "o", color=line.get_color())
    ax.set_xlabel("time since ignition (s)")
    ax.set_ylabel("height above the pad (m)")
    ax.set_title("Estes Alpha III, predicted flights (dots = ejection charge fires)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "altitude_vs_time.png", dpi=150)
    plt.close(fig)


def plot_monte_carlo(names, mc_jobs, mc, results):
    fig, axes = plt.subplots(1, len(names), figsize=(12, 3.8))
    for ax, n in zip(axes, names):
        ap = [m["apogee_m"] for (mn, _), m in zip(mc_jobs, mc) if mn == n]
        res = results["motors"][n]
        ax.hist(ap, bins=25, color="#4a7bb7", alpha=0.85)
        for k, style in (("mc_p05_m", ":"), ("mc_median_m", "-"), ("mc_p95_m", ":")):
            ax.axvline(res[k], color="k", linestyle=style, linewidth=1)
        ax.set_title(f"{n}: {res['mc_p05_m']:.0f} to {res['mc_p95_m']:.0f} m")
        ax.set_xlabel("apogee (m)")
    axes[0].set_ylabel(f"runs (of {RUNS})")
    fig.suptitle("Monte Carlo: where 90% of the simulated flights topped out")
    fig.tight_layout()
    fig.savefig(PLOTS / "monte_carlo.png", dpi=150)
    plt.close(fig)


def write_results_md(res):
    m = res["motors"]
    out = ["# Predicted apogee: Estes Alpha III", "",
           "Generated by `predict.py`. Do not edit by hand; rerun it after measuring the rocket.", "",
           "## The prediction", "",
           "| Motor | Nominal apogee | 90% of Monte Carlo runs | Apogee at | Ejection at | Speed at ejection |",
           "|---|---|---|---|---|---|"]
    for n, r in m.items():
        out.append(f"| {n} | **{r['nominal_apogee_m']:.0f} m ({r['nominal_apogee_ft']} ft)** | "
                   f"{r['mc_p05_m']:.0f} to {r['mc_p95_m']:.0f} m | {r['apogee_time_s']:.2f} s | "
                   f"{r['ejection_time_s']:.2f} s | {r['speed_at_ejection_m_s']:.0f} m/s |")
    out += ["", f"Monte Carlo: {res['monte_carlo_runs_per_motor']} full 6-DOF flights per motor (seed {res['seed']}).", "",
            "## Flight details (nominal)", "",
            "| Motor | Liftoff mass | Off the rod at | Max speed | Stability |", "|---|---|---|---|---|"]
    for n, r in m.items():
        out.append(f"| {n} | {r['liftoff_mass_g']:.1f} g | {r['rod_exit_speed_m_s']:.1f} m/s | "
                   f"{r['max_speed_m_s']:.0f} m/s | {r['stability_calibers']:.2f} calibers |")
    out += ["", "## What each input is worth (change in apogee, meters)", "",
            "| Change from nominal | " + " | ".join(m) + " |", "|---|" + "---|" * len(m)]
    for label, _ in SENSITIVITY:
        out.append(f"| {label} | " + " | ".join(f"{m[n]['sensitivity_m'][label]:+.1f}" for n in m) + " |")
    out += ["", "## Uncertainties used in the Monte Carlo", ""]
    out += [f"- **{a}** ({b}): {c}" for a, b, c in UNCERTAINTY]
    out += ["", "![altitude](plots/altitude_vs_time.png)", "", "![monte carlo](plots/monte_carlo.png)", ""]
    (HERE / "RESULTS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
