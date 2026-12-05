"""Read a motor's thrust curve (RASP .eng file from ThrustCurve.org) and work out its mass over time.

The .eng header line is:  name  diameter_mm  length_mm  delays  propellant_kg  total_kg  maker
The data lines are:       time_s  thrust_N
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"

# Loaded mass and propellant mass (kg) of the motor you actually buy, from the ThrustCurve.org motor
# database (searched 2026-12-05). The .eng files can be off: the B6 curve is from a B6-0 booster, which
# has no delay or ejection charge, so it is 3.5 g lighter than a B6-4. Thrust is the same for every delay.
MASS_OVERRIDE = {"A8": (0.0163, 0.0033), "B6": (0.0191, 0.0056), "C6": (0.0241, 0.0108)}


@dataclass(frozen=True)
class Motor:
    name: str
    diameter: float  # m
    length: float  # m
    propellant_mass: float  # kg
    total_mass: float  # kg, loaded
    time: np.ndarray  # s, starts at 0 with 0 thrust
    thrust: np.ndarray  # N

    @property
    def burn_time(self) -> float:
        return float(self.time[-1])

    @property
    def total_impulse(self) -> float:
        return float(np.trapezoid(self.thrust, self.time))

    def mass_at(self, t: np.ndarray) -> np.ndarray:
        """Propellant burns in proportion to impulse delivered so far (the usual assumption, same as OpenRocket)."""
        burned = np.interp(t, self.time, self._impulse_so_far()) / self.total_impulse
        return self.total_mass - self.propellant_mass * np.clip(burned, 0.0, 1.0)

    def _impulse_so_far(self) -> np.ndarray:
        steps = np.diff(self.time) * (self.thrust[1:] + self.thrust[:-1]) / 2
        return np.concatenate(([0.0], np.cumsum(steps)))


def load(name: str) -> Motor:
    """One of the model rocket motors in data/, with the database masses."""
    return load_path(DATA / f"{name}.eng", *MASS_OVERRIDE.get(name, (None, None)), name=name)


def load_path(path: Path, total_mass: float | None = None, propellant_mass: float | None = None,
              name: str | None = None) -> Motor:
    """Any .eng file. Masses default to the file's header."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(";")]
    head = lines[0].split()
    pts = np.array([[float(x) for x in ln.split()[:2]] for ln in lines[1:]])
    t, f = pts[:, 0], pts[:, 1]
    if t[0] > 0:  # the curve starts at ignition with zero thrust
        t, f = np.concatenate(([0.0], t)), np.concatenate(([0.0], f))
    if f[-1] != 0:
        raise ValueError(f"{name}: thrust curve must end at 0 N")
    total = total_mass if total_mass is not None else float(head[5])
    prop = propellant_mass if propellant_mass is not None else float(head[4])
    return Motor(
        name=name or head[0],
        diameter=float(head[1]) / 1000,
        length=float(head[2]) / 1000,
        propellant_mass=prop,
        total_mass=total,
        time=t,
        thrust=f,
    )


if __name__ == "__main__":
    for n in ("A8", "B6", "C6"):
        m = load(n)
        print(
            f"{m.name:4s} impulse {m.total_impulse:5.2f} N*s  burn {m.burn_time:4.2f} s  "
            f"peak {m.thrust.max():5.2f} N  mass {m.total_mass * 1000:4.1f} g -> "
            f"{m.mass_at(np.array([m.burn_time]))[0] * 1000:4.1f} g"
        )
