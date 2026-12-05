"""Does the Elodin sim match real flights? Two university rockets that really flew, with their altimeter logs.

I can't fly a rocket myself yet, so the check is against rockets other teams flew and published.
The rocket descriptions, motors, drag curves, weather files and flight logs come from RocketPy's
open validation set (github.com/RocketPy-Team/RocketPy, MIT license, docs/examples and data/):

  Bella Lui  EPFL Rocket Team, Switzerland, 22 Feb 2020, AeroTech K828FJ
  NDRT       University of Notre Dame Rocketry Team, USA, 23 Feb 2020, Cesaroni L1395

Each rocket is entered exactly as its notebook describes it (mass, CG, geometry, drag curve, rail,
launch angle). Wind, temperature and air density come from the ERA5 weather file for that hour.
Then Elodin flies it and the result goes next to the altimeter log and RocketPy's own simulation.

  .venv/bin/python validation.py      # about 10 s; writes VALIDATION.md and plots/validation.png
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

import aero  # noqa: E402
import motors  # noqa: E402
from rocket_config import Site  # noqa: E402
from sim_elodin import fly_many  # noqa: E402

HERE = Path(__file__).resolve().parent
VAL = HERE / "data" / "validation"
G0 = 9.80665


def era5_air(path: Path, lat: float, lon: float, hour: int, elevation: float, top: float = 4000.0) -> dict:
    """Air density, speed of sound and wind versus height above the pad from an ERA5 pressure-level file,
    nearest grid point, at the launch hour."""
    d = netCDF4.Dataset(path)
    times = netCDF4.num2date(d["time"][:], d["time"].units)
    ti = [t.hour for t in times].index(hour)
    yi = int(np.argmin(abs(d["latitude"][:] - lat)))
    xi = int(np.argmin(abs(d["longitude"][:] - lon)))
    h = d["z"][ti, :, yi, xi] / G0 - elevation  # geopotential height -> meters above the pad
    temp = d["t"][ti, :, yi, xi]
    p = d["level"][:] * 100.0
    order = np.argsort(h)
    h, temp, p = np.asarray(h)[order], np.asarray(temp)[order], np.asarray(p)[order]
    u, v = np.asarray(d["u"][ti, :, yi, xi])[order], np.asarray(d["v"][ti, :, yi, xi])[order]
    grid = np.linspace(0.0, top, 81)
    t_g = np.interp(grid, h, temp)
    p_g = np.exp(np.interp(grid, h, np.log(p)))  # pressure falls exponentially, so interpolate its log
    return dict(air_h=grid, air_rho=p_g / (287.05 * t_g), air_a=np.sqrt(1.4 * 287.05 * t_g),
                wind_e=np.interp(grid, h, u), wind_n=np.interp(grid, h, v),
                ground_temp_c=float(t_g[0] - 273.15), ground_wind=float(math.hypot(np.interp(0, h, u), np.interp(0, h, v))))


def vehicle(name, motor, dry_mass, dry_cg, motor_dry_mass, motor_cg, length, d_ref, nose_length, fins,
            transitions, mach_cd, air, rail, inclination, heading_compass, dt=1 / 200, max_time=30.0):
    """A vehicle table for sim_elodin.build (same keys as sim_elodin.tables makes for the Alpha III)."""
    t = np.arange(0.0, max_time, dt / 2)
    thrust = np.interp(t, motor.time, motor.thrust, right=0.0)
    prop = motor.mass_at(t) - motor.total_mass + motor.propellant_mass  # propellant left
    mass = dry_mass + motor_dry_mass + prop
    cg = (dry_mass * dry_cg + (motor_dry_mass + prop) * motor_cg) / mass
    i_pitch = mass * length**2 / 12 + mass * (cg - length / 2) ** 2
    i_roll = 0.5 * mass * (d_ref / 2) ** 2
    a0 = float(air["air_a"][0])
    speeds = np.linspace(0.0, 400.0, 401)
    cd = np.interp(speeds / a0, *zip(*mach_cd))  # team curve is versus Mach; use ground speed of sound
    site = Site(rod_length=rail, rod_tilt_deg=90.0 - inclination, rod_heading_deg=90.0 - heading_compass)
    st = aero.barrowman_parts(d_ref=d_ref, nose_length=nose_length, fins=fins, transitions=transitions)
    keep = {k: air[k] for k in ("air_h", "air_rho", "air_a", "wind_e", "wind_n")}
    return dict(name=name, t=t, thrust=thrust, mass=mass, cg=cg, i_pitch=i_pitch, i_roll=i_roll, speeds=speeds,
                cd_coast=cd, cd_burn=cd, stab=st, burn_time=motor.burn_time, a_ref=math.pi * d_ref**2 / 4,
                d_ref=d_ref, site=site, dt=dt, max_time=max_time, **keep)


def bella_lui():
    # Notebook coordinates are measured from the rocket's CG (no motor), nose positive. Nose tip = 1.3 + 0.242.
    tip = 1.3 + 0.242
    air = era5_air(VAL / "bella_lui_weather_data_ERA5.nc", 47.213476, 9.003336, 13, elevation=407)
    motor = motors.load_path(VAL / "AeroTech_K828FJ.eng", total_mass=0.001 + 1.373, propellant_mass=1.373)
    fins = dict(n=3, root=0.280, tip=0.125, span=0.200, sweep=0.280 - 0.125,  # RocketPy default: straight trailing edge
                x_le=tip + 0.75, body_radius=0.078)
    v = vehicle(
        "Bella Lui (EPFL, 2020)", motor, dry_mass=18.226, dry_cg=tip, motor_dry_mass=0.001,
        motor_cg=tip + 1.1356 - 0.3, length=tip + 1.1356, d_ref=0.156, nose_length=0.242, fins=fins,
        transitions=((tip + 1.0856, 0.156, 0.135, 0.050),),
        mach_cd=[(0.0, 0.51), (0.01, 0.51), (0.02, 0.46), (0.04, 0.43), (0.28, 0.43), (0.29, 0.44), (0.45, 0.44), (0.49, 0.46), (2.0, 0.46)],
        air=air, rail=4.2, inclination=89.0, heading_compass=45.0)
    log = np.loadtxt(VAL / "bella_lui_flight_data_filtered.csv", skiprows=1, delimiter=",", usecols=(2, 3))[:573]
    return v, air, log[:, 0], log[:, 1], 460.50  # RocketPy's simulated apogee (docs/examples/index.rst)


def ndrt():
    # Notebook coordinates are measured from the nose tip.
    air = era5_air(VAL / "ndrt_2020_weather_data_ERA5.nc", 41.775447, -86.572467, 16, elevation=206)
    motor = motors.load_path(VAL / "Cesaroni_4895L1395-P.eng", total_mass=1.848 + 2.475, propellant_mass=2.475)
    fins = dict(n=4, root=0.152, tip=0.0762, span=0.165, sweep=0.165 * math.tan(math.radians(13)),
                x_le=3.050, body_radius=0.0775)
    v = vehicle(
        "NDRT (Notre Dame, 2020)", motor, dry_mass=18.998, dry_cg=1.3, motor_dry_mass=1.848,
        motor_cg=3.391 - 0.35, length=3.391, d_ref=0.203, nose_length=0.610, fins=fins,
        transitions=((1.2, 0.203, 0.155, 0.127),),
        mach_cd=[(0.0, 0.44), (2.0, 0.44)],
        air=air, rail=3.353, inclination=90.0, heading_compass=181.0)
    log = np.loadtxt(VAL / "ndrt_2020_flight_data.csv", skiprows=1, delimiter=",", usecols=(3, 4))
    return v, air, log[:, 0], log[:, 1] * 0.3048, 1296.77


def main():
    cases = [bella_lui(), ndrt()]
    sims = fly_many([c[0] for c in cases])
    rows, fig, axes = [], *plt.subplots(1, 2, figsize=(12, 4.3))
    for (v, air, lt, lz, rocketpy_apogee), r, ax in zip(cases, sims, axes):
        measured = float(lz.max())
        t_meas = float(lt[np.argmax(lz)])
        err = (r["apogee_m"] - measured) / measured * 100
        rp_err = (rocketpy_apogee - measured) / measured * 100
        rows.append((v["name"], measured, t_meas, r["apogee_m"], r["apogee_time_s"], err, rocketpy_apogee, rp_err,
                     air["ground_wind"], air["ground_temp_c"], r["stability_cal"], r["max_mach"]))
        ax.plot(lt, lz, color="k", linewidth=2, label=f"altimeter: {measured:.0f} m")
        ax.plot(r["t"], r["z"], color="#d1495b", label=f"Elodin (mine): {r['apogee_m']:.0f} m ({err:+.1f}%)")
        ax.axhline(rocketpy_apogee, color="#4a7bb7", linestyle="--", linewidth=1,
                   label=f"RocketPy apogee: {rocketpy_apogee:.0f} m ({rp_err:+.1f}%)")
        ax.set_title(v["name"])
        ax.set_xlabel("time (s)")
        ax.set_xlim(0, max(t_meas, r["apogee_time_s"]) * 1.4)
        ax.set_ylim(0, measured * 1.12)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("height above the pad (m)")
    fig.suptitle("Real flights vs my Elodin simulation (after apogee the real rockets open parachutes; the sim does not)")
    fig.tight_layout()
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / "validation.png", dpi=150)
    write_md(rows)
    print((HERE / "VALIDATION.md").read_text())


def write_md(rows):
    out = ["# Validation: Elodin vs real altimeter data", "",
           "Generated by `validation.py`. Rockets, drag curves, weather and flight logs are from RocketPy's open",
           "validation set (MIT license). RocketPy's apogees are from its docs/examples/index.rst.", "",
           "| Rocket | Altimeter apogee | Elodin (mine) | Error | RocketPy | RocketPy error |", "|---|---|---|---|---|---|"]
    for n, meas, tm, sim, ts, err, rp, rp_err, *_ in rows:
        out.append(f"| {n} | {meas:.0f} m at {tm:.1f} s | {sim:.0f} m at {ts:.1f} s | **{err:+.1f}%** | {rp:.0f} m | {rp_err:+.1f}% |")
    out += ["", "| Rocket | Ground wind (ERA5) | Ground temp | Stability | Max Mach |", "|---|---|---|---|---|"]
    for n, *_, wind, temp, stab, mach in rows:
        out.append(f"| {n} | {wind:.1f} m/s | {temp:.1f} C | {stab:.2f} cal | {mach:.2f} |")
    out += ["", "![validation](plots/validation.png)", "",
            "Notes: the teams' drag curves are versus Mach; I convert with the ground speed of sound. Pitch inertia",
            "uses a thin-rod estimate. Motor masses follow each notebook. Nothing was tuned to the logs.", ""]
    (HERE / "VALIDATION.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
