"""Aerodynamics of a small model rocket, worked out from its shape.

1. Stability (Barrowman equations, Barrowman & Barrowman 1966; same as OpenRocket and the rocket-barrowman
   example in Elodin): how hard the air pushes sideways when the rocket tilts (normal force slope CN_alpha)
   and WHERE it pushes (center of pressure, CP). If the CP is behind the center of gravity (CG), the rocket
   turns back into the wind and flies straight. The gap, measured in body diameters ("calibers"), is the
   stability margin. 1 to 2 calibers is the usual target.

2. Drag coefficient Cd, built up part by part the way OpenRocket's technical documentation does it
   (Niskanen 2013, chapter 3), for speeds well below Mach 0.3, which is all these motors reach:
     - skin friction on the tube, nose and fins (depends on speed through the Reynolds number)
     - base drag: the low-pressure wake behind the flat tail (smaller while the motor's exhaust fills it)
     - fin trailing-edge base drag (flat plastic edges)
     - the launch lug
All coefficients use the body tube's cross-section as the reference area.
"""

import math
from dataclasses import dataclass

import numpy as np

from rocket_config import Rocket

MU_AIR = 1.79e-5  # dynamic viscosity of air, Pa*s


@dataclass(frozen=True)
class Stability:
    cn_alpha: float  # per radian, whole rocket
    cp_from_nose: float  # m
    parts: tuple  # ((name, cn_alpha, x_cp), ...) used for pitch damping


def ref_area(r: Rocket) -> float:
    return math.pi * r.body_diameter**2 / 4


def barrowman(r: Rocket) -> Stability:
    return barrowman_parts(
        d_ref=r.body_diameter, nose_length=r.nose_length,
        fins=dict(n=r.fin_count, root=r.fin_root_chord, tip=r.fin_tip_chord, span=r.fin_span,
                  sweep=r.fin_sweep, x_le=r.fin_root_le_from_nose, body_radius=r.body_diameter / 2),
    )


def barrowman_parts(d_ref: float, nose_length: float, fins: dict, transitions: tuple = ()) -> Stability:
    """Barrowman for an ogive nose, any number of conical transitions (shoulders or boattails:
    (x_start, d_fore, d_aft, length)), and one set of trapezoidal fins. x is measured from the nose tip."""
    # Nose cone (ogive): CN_alpha = 2, CP at 0.466 of its length
    parts = [("nose", 2.0, 0.466 * nose_length)]
    for i, (x0, d1, d2, length) in enumerate(transitions):
        cn = 2 * ((d2 / d_ref) ** 2 - (d1 / d_ref) ** 2)  # negative for a boattail
        x = x0 + length / 3 * (1 + (1 - d1 / d2) / (1 - (d1 / d2) ** 2)) if d1 != d2 else x0
        parts.append((f"transition {i + 1}", cn, x))
    cr, ct, s, xr, n, rad = (fins[k] for k in ("root", "tip", "span", "sweep", "n", "body_radius"))
    mid_chord_line = math.hypot(s, xr + ct / 2 - cr / 2)
    cn_fins = (4 * n * (s / d_ref) ** 2) / (1 + math.sqrt(1 + (2 * mid_chord_line / (cr + ct)) ** 2))
    cn_fins *= 1 + rad / (s + rad)  # fin-body interference
    x_fins = fins["x_le"] + xr * (cr + 2 * ct) / (3 * (cr + ct)) + ((cr + ct) - cr * ct / (cr + ct)) / 6
    parts.append(("fins", cn_fins, x_fins))
    cn = sum(p[1] for p in parts)
    cp = sum(p[1] * p[2] for p in parts) / cn
    return Stability(cn_alpha=cn, cp_from_nose=cp, parts=tuple(parts))


def _skin_friction(reynolds: np.ndarray, length: float, roughness: float) -> np.ndarray:
    # Fully turbulent boundary layer, as OpenRocket assumes: the nose joint, fin can and lug trip the flow early.
    re = np.maximum(reynolds, 1e4)
    turbulent = 1.0 / (1.50 * np.log(re) - 5.6) ** 2
    rough_limit = 0.032 * (roughness / length) ** 0.2  # a rough surface cannot get smoother than this
    return np.maximum(turbulent, rough_limit)


def drag_table(r: Rocket, motor_diameter: float, speeds: np.ndarray, rho: float = 1.2) -> dict:
    """Cd versus airspeed, coasting and burning. Returns {'speed', 'cd_coast', 'cd_burn', 'parts'}."""
    a_ref = ref_area(r)
    d, L = r.body_diameter, r.length
    v = np.maximum(speeds, 0.1)
    mach = v / 340.0
    re = rho * v * L / MU_AIR
    cf = _skin_friction(re, L, r.surface_roughness)

    # wetted areas
    s_nose = 0.75 * math.pi * d * r.nose_length  # ogive is a bit less than a cylinder of the same length
    s_body = math.pi * d * (L - r.nose_length)
    fin_area = (r.fin_root_chord + r.fin_tip_chord) / 2 * r.fin_span
    s_fins = 2 * r.fin_count * fin_area
    fineness = L / d
    mean_chord = (r.fin_root_chord + r.fin_tip_chord) / 2
    cd_friction = cf * (
        (1 + 1 / (2 * fineness)) * (s_nose + s_body) + (1 + 2 * r.fin_thickness / mean_chord) * s_fins
    ) / a_ref

    base_k = 0.12 + 0.13 * mach**2
    cd_base_coast = base_k  # whole tail is a flat base (the spent motor's nozzle end)
    cd_base_burn = base_k * (1 - (motor_diameter / d) ** 2)  # exhaust fills the motor's part of the base
    cd_fin_te = base_k * (r.fin_count * r.fin_span * r.fin_thickness) / a_ref
    cd_lug = 1.0 * (math.pi * r.lug_outer_diameter**2 / 4) / a_ref

    common = cd_friction + cd_fin_te + cd_lug
    return {
        "speed": speeds,
        "cd_coast": common + cd_base_coast,
        "cd_burn": common + cd_base_burn,
        "parts": {
            "skin friction": cd_friction,
            "base (coasting)": cd_base_coast * np.ones_like(v),
            "fin trailing edges": cd_fin_te,
            "launch lug": cd_lug * np.ones_like(v),
        },
    }


if __name__ == "__main__":
    r = Rocket()
    st = barrowman(r)
    print(f"CN_alpha {st.cn_alpha:.2f}/rad, CP {st.cp_from_nose * 100:.1f} cm from nose")
    for name, cn, x in st.parts:
        print(f"  {name:5s} CN_alpha {cn:5.2f}  at {x * 100:5.1f} cm")
    t = drag_table(r, 0.018, np.array([20.0, 50.0, 100.0]))
    for i, v in enumerate(t["speed"]):
        parts = ", ".join(f"{k} {p[i]:.3f}" for k, p in t["parts"].items())
        print(f"{v:5.0f} m/s  Cd coast {t['cd_coast'][i]:.3f}  burn {t['cd_burn'][i]:.3f}   ({parts})")
