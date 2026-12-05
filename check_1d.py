"""An independent check on the Elodin sim: the same rocket flown straight up (no wind, no tilt),
written from scratch with a plain RK4 loop in NumPy. It shares only the input tables (thrust,
mass, drag), not any of the 6-DOF code. With no wind the rocket never tilts, so the two must agree
closely. If they don't, one of them has a bug.

  .venv/bin/python check_1d.py
"""

import numpy as np

from rocket_config import FLIGHTS
from sim_elodin import G, fly, tables


def fly_1d(f, dt=1e-3):
    tb = tables(f)
    a_ref = np.pi * f.rocket.body_diameter**2 / 4
    burn = tb["burn_time"]
    t0_k = f.site.temperature_c + 273.15

    def rho(h):  # written out again here on purpose, not read from the sim's table
        alt = f.site.elevation_m + h
        return 101325.0 * (1 - 0.0065 * alt / 288.15) ** 5.2559 / (287.05 * (t0_k - 0.0065 * h))

    def accel(t, h, v):
        thrust = np.interp(t, tb["t"], tb["thrust"])
        mass = np.interp(t, tb["t"], tb["mass"])
        cd = np.interp(abs(v), tb["speeds"], tb["cd_burn"] if t < burn else tb["cd_coast"])
        drag = 0.5 * rho(h) * v * abs(v) * a_ref * cd
        a = (thrust - drag) / mass - G
        if h <= 0 and v <= 0 and a < 0:  # still sitting on the pad
            return 0.0
        return a

    t, h, v, best = 0.0, 0.0, 0.0, (0.0, 0.0)
    while t < burn + 0.5 or v > 0:
        k1 = (v, accel(t, h, v))
        k2 = (v + dt / 2 * k1[1], accel(t + dt / 2, h + dt / 2 * k1[0], v + dt / 2 * k1[1]))
        k3 = (v + dt / 2 * k2[1], accel(t + dt / 2, h + dt / 2 * k2[0], v + dt / 2 * k2[1]))
        k4 = (v + dt * k3[1], accel(t + dt, h + dt * k3[0], v + dt * k3[1]))
        h += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        t += dt
        if h > best[0]:
            best = (h, t)
    return best


if __name__ == "__main__":
    print(f"{'flight':6s} {'Elodin 6-DOF':>13s} {'1-D check':>10s} {'diff':>7s}")
    worst = 0.0
    for name, f in FLIGHTS.items():
        e = fly(f)["apogee_m"]
        c, _ = fly_1d(f)
        diff = (e - c) / c * 100
        worst = max(worst, abs(diff))
        print(f"{name:6s} {e:11.1f} m {c:8.1f} m {diff:+6.2f}%")
    assert worst < 1.0, "Elodin and the 1-D check disagree by more than 1%"
    print("OK: they agree within 1%")
