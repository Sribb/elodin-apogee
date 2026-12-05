"""Six-degree-of-freedom flight of the rocket in Elodin, from ignition to apogee and a little past it.

Forces each step: gravity, motor thrust along the rocket's axis, drag along the axis, and the
sideways (normal) force from Barrowman acting at the center of pressure. Torques: that normal force
about the center of gravity (this is what makes the rocket weathercock into the wind), plus pitch damping.
The launch rod holds the rocket straight until it has travelled the rod's length.
Mass, center of gravity and moments of inertia change as the motor burns.

Body frame: x points out the nose. Elodin integrates with RK4.
Run the three nominal flights:  .venv/bin/python sim_elodin.py   (or name some: FLIGHTS=C6-5)
"""

import logging
import math
import os
import typing as ty
from dataclasses import field

os.environ.setdefault("RUST_LOG", "error")
logging.getLogger("elodin").setLevel(logging.ERROR)

import elodin as el  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import aero  # noqa: E402
import motors  # noqa: E402
from rocket_config import Flight  # noqa: E402

G = 9.80665

SimTime = ty.Annotated[jax.Array, el.Component("sim_time", el.ComponentType.F64)]
Thrust = ty.Annotated[jax.Array, el.Component("thrust", el.ComponentType.F64)]
CgFromNose = ty.Annotated[jax.Array, el.Component("cg_from_nose", el.ComponentType.F64)]
AeroOut = ty.Annotated[
    jax.Array,
    el.Component("aero_out", el.ComponentType(el.PrimitiveType.F64, (4,)),
                 metadata={"element_names": "alpha_deg,airspeed,cd,mach"}),
]
StartPos = ty.Annotated[jax.Array, el.Component("start_pos", el.ComponentType(el.PrimitiveType.F64, (3,)))]


@el.dataclass
class RocketState(el.Archetype):
    sim_time: SimTime = field(default_factory=lambda: jnp.float64(0.0))
    thrust: Thrust = field(default_factory=lambda: jnp.float64(0.0))
    cg_from_nose: CgFromNose = field(default_factory=lambda: jnp.float64(0.2))
    aero_out: AeroOut = field(default_factory=lambda: jnp.zeros(4))
    start_pos: StartPos = field(default_factory=lambda: jnp.zeros(3))


def _quat_x_to(direction: np.ndarray) -> np.ndarray:
    """Quaternion [x, y, z, w] turning body +x onto `direction`."""
    a = np.array([1.0, 0.0, 0.0])
    b = direction / np.linalg.norm(direction)
    axis = np.cross(a, b)
    w = 1.0 + float(a @ b)
    q = np.array([*axis, w])
    return q / np.linalg.norm(q)


def _rod_direction(site) -> np.ndarray:
    tilt, head = math.radians(site.rod_tilt_deg), math.radians(site.rod_heading_deg)
    return np.array([math.sin(tilt) * math.cos(head), math.sin(tilt) * math.sin(head), math.cos(tilt)])


def tables(f: Flight) -> dict:
    """Everything that only depends on time or speed, worked out once in NumPy."""
    r, s = f.rocket, f.site
    m = motors.load(f.motor)
    t = np.arange(0.0, m.burn_time + f.delay_s + 4.0, f.dt / 2)
    thrust = np.interp(t, m.time, m.thrust, right=0.0) * f.impulse_scale
    motor_mass = m.mass_at(t)
    motor_x = r.length - m.length / 2  # motor sits flush with the tail
    dry = r.dry_mass + r.extra_mass
    dry_x = (r.dry_mass * r.dry_cg_from_nose + r.extra_mass * r.extra_mass_from_nose) / max(dry, 1e-9)
    mass = dry + motor_mass
    cg = (dry * dry_x + motor_mass * motor_x) / mass
    # Inertia: treat the rocket as a thin rod (pitch) and a tube (roll), about the current CG
    i_pitch = mass * r.length**2 / 12 + mass * (cg - r.length / 2) ** 2
    i_roll = 0.5 * mass * (r.body_diameter / 2) ** 2
    speeds = np.linspace(0.0, 200.0, 201)
    dt_ = aero.drag_table(r, m.diameter, speeds)
    st = aero.barrowman(r)
    return dict(t=t, thrust=thrust, mass=mass, cg=cg, i_pitch=i_pitch, i_roll=i_roll, speeds=speeds,
                cd_coast=dt_["cd_coast"] * f.cd_scale, cd_burn=dt_["cd_burn"] * f.cd_scale,
                stab=st, burn_time=m.burn_time, ejection_time=m.burn_time + f.delay_s,
                a_ref=aero.ref_area(r), d_ref=r.body_diameter, site=s, dt=f.dt,
                max_time=m.burn_time + f.delay_s + 3.0, **standard_air(s))


def standard_air(s, top_m: float = 3000.0) -> dict:
    """Air density, speed of sound and wind versus height above the pad, from a standard atmosphere
    (temperature falls 6.5 C per km) starting at the site's ground temperature, with a constant wind."""
    h = np.linspace(0.0, top_m, 61)
    alt = s.elevation_m + h
    temp = s.temperature_c + 273.15 - 0.0065 * h
    p = 101325.0 * (1 - 0.0065 * alt / 288.15) ** 5.2559
    wh = math.radians(s.wind_heading_deg)
    return dict(air_h=h, air_rho=p / (287.05 * temp), air_a=np.sqrt(1.4 * 287.05 * temp),
                wind_e=np.full_like(h, s.wind_speed * math.cos(wh)), wind_n=np.full_like(h, s.wind_speed * math.sin(wh)))


def build(tb: dict):
    """Build the Elodin world from a vehicle table (see tables(); validation.py builds its own)."""
    s = tb["site"]
    T, THRUST, MASS, CG = (jnp.array(tb[k]) for k in ("t", "thrust", "mass", "cg"))
    IP, IR = jnp.array(tb["i_pitch"]), jnp.array(tb["i_roll"])
    SPD, CDC, CDB = jnp.array(tb["speeds"]), jnp.array(tb["cd_coast"]), jnp.array(tb["cd_burn"])
    burn_end = float(tb["burn_time"])
    st = tb["stab"]
    cn_alpha, x_cp = st.cn_alpha, st.cp_from_nose
    damp_parts = [(cn, x) for _, cn, x in st.parts]
    a_ref = tb["a_ref"]
    AH, ARHO, AA = jnp.array(tb["air_h"]), jnp.array(tb["air_rho"]), jnp.array(tb["air_a"])
    WE, WN = jnp.array(tb["wind_e"]), jnp.array(tb["wind_n"])
    rod_dir_np = _rod_direction(s)
    rod_dir = jnp.array(rod_dir_np)
    rod_len = s.rod_length

    def air(h):
        """density, speed of sound and wind (east, north, up) at height h above the pad"""
        wind = jnp.array([jnp.interp(h, AH, WE), jnp.interp(h, AH, WN), 0.0])
        return jnp.interp(h, AH, ARHO), jnp.interp(h, AH, AA), wind

    @el.system
    def clock(tick: el.Query[el.SimulationTick], dt: el.Query[el.SimulationTimeStep],
              q: el.Query[SimTime]) -> el.Query[SimTime]:
        t = tick[0] * dt[0]
        return q.map(SimTime, lambda _: t)

    @el.map
    def motor(t: SimTime) -> tuple[Thrust, CgFromNose, el.Inertia]:
        m = jnp.interp(t, T, MASS)
        inertia = el.SpatialInertia(m, jnp.array([jnp.interp(t, T, IR), jnp.interp(t, T, IP), jnp.interp(t, T, IP)]))
        return jnp.interp(t, T, THRUST), jnp.interp(t, T, CG), inertia

    @el.map
    def gravity(f_: el.Force, i: el.Inertia) -> el.Force:
        return f_ + el.SpatialForce(linear=jnp.array([0.0, 0.0, -G]) * i.mass())

    @el.map
    def apply_thrust(th: Thrust, p: el.WorldPos, f_: el.Force) -> el.Force:
        return f_ + el.SpatialForce(linear=p.angular() @ jnp.array([th, 0.0, 0.0]))

    @el.map
    def aerodynamics(p: el.WorldPos, v: el.WorldVel, t: SimTime, cg: CgFromNose,
                     f_: el.Force) -> tuple[el.Force, AeroOut]:
        rho, a_sound, wind = air(p.linear()[2])
        q_rot = p.angular()
        v_b = q_rot.inverse() @ (v.linear() - wind)  # air-relative velocity in body frame
        speed = jnp.sqrt(jnp.sum(v_b**2) + 1e-12)
        q_dyn = 0.5 * rho * speed**2
        cd = jnp.where(t < burn_end, jnp.interp(speed, SPD, CDB), jnp.interp(speed, SPD, CDC))
        axial = -jnp.sign(v_b[0]) * q_dyn * a_ref * cd
        lateral = jnp.array([0.0, v_b[1], v_b[2]])
        alpha = jnp.arctan2(jnp.sqrt(jnp.sum(lateral**2) + 1e-12), v_b[0])
        lat_dir = lateral / jnp.sqrt(jnp.sum(lateral**2) + 1e-12)
        normal = -q_dyn * a_ref * cn_alpha * jnp.sin(alpha) * lat_dir  # opposes the sideways flow
        force_b = jnp.array([axial, 0.0, 0.0]) + normal
        arm = jnp.array([cg - x_cp, 0.0, 0.0])  # CP relative to CG (negative = behind the CG)
        torque_b = jnp.cross(arm, normal)
        # Pitch damping (Barrowman): each part resists the rotation, proportional to its arm squared
        w_b = q_rot.inverse() @ v.angular()
        w_perp = jnp.array([0.0, w_b[1], w_b[2]])
        c_damp = sum(cn * (x - cg) ** 2 for cn, x in damp_parts)
        torque_b = torque_b - 0.5 * rho * speed * a_ref * c_damp * w_perp
        out = jnp.array([jnp.degrees(alpha), speed, cd, speed / a_sound])
        return f_ + el.SpatialForce(linear=q_rot @ force_b, torque=q_rot @ torque_b), out

    @el.map
    def launch_rod(p: el.WorldPos, v: el.WorldVel, start: StartPos, f_: el.Force) -> el.Force:
        along = jnp.dot(p.linear() - start, rod_dir)
        on_rod = along < rod_len
        f_lin = f_.force()
        f_along = jnp.dot(f_lin, rod_dir)
        # sitting on the pad: the pad holds the rocket up until thrust beats weight
        f_along = jnp.where((along <= 1e-6) & (jnp.dot(v.linear(), rod_dir) <= 0.0), jnp.maximum(f_along, 0.0), f_along)
        held = el.SpatialForce(linear=rod_dir * f_along, torque=jnp.zeros(3))
        return jax.lax.cond(on_rod, lambda: held, lambda: f_)

    w = el.World()
    start = jnp.array([0.0, 0.0, 0.0])
    w.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(angular=el.Quaternion(jnp.array(_quat_x_to(rod_dir_np))), linear=start),
                inertia=el.SpatialInertia(float(tb["mass"][0]), jnp.array([tb["i_roll"][0], tb["i_pitch"][0], tb["i_pitch"][0]])),
            ),
            RocketState(start_pos=start),
        ],
        name="rocket",
        id="rocket",
    )
    effectors = gravity | apply_thrust | aerodynamics | launch_rod
    system = clock | motor | el.six_dof(sys=effectors, integrator=el.Integrator.Rk4)
    return w, system


def fly(f: Flight) -> dict:
    """Run one flight in a fresh process (Elodin 0.16 can only run one world per process)."""
    return fly_many([f])[0]


def fly_many(flights: list, workers: int | None = None) -> list:
    """Run many flights in parallel, one fresh process each. Results come back in the same order."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or max(1, min(len(flights), (os.cpu_count() or 2) - 1))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        return list(ex.map(_fly_here, flights))


def _fly_here(job) -> dict:
    """Run one flight in this process. `job` is a Flight, or a vehicle table dict (see tables()).
    Returns arrays (t, x, y, z, speed, alpha_deg, cd, thrust) plus summary numbers."""
    import socket
    import sys

    tb = tables(job) if isinstance(job, Flight) else job
    w, system = build(tb)
    dt = tb["dt"]
    max_ticks = int(tb["max_time"] / dt)
    rows = []

    def post_step(tick, ctx):
        d = ctx.component_batch_operation(reads=["rocket.world_pos", "rocket.world_vel", "rocket.aero_out", "rocket.thrust"])
        pos, vel = np.asarray(d["rocket.world_pos"]).ravel(), np.asarray(d["rocket.world_vel"]).ravel()
        ao = np.asarray(d["rocket.aero_out"]).ravel()
        rows.append(((tick + 1) * dt, *pos[4:7], *vel[3:6], *ao, float(np.asarray(d["rocket.thrust"]).ravel()[0])))

    with socket.socket() as sock:  # each process gets its own free port for Elodin's built-in database
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    saved_argv, sys.argv = sys.argv, [sys.argv[0], "run", f"127.0.0.1:{port}"]  # Elodin reads its own command line
    try:
        w.run(system, sim_time_step=dt, max_ticks=max_ticks, post_step=post_step, interactive=False, backend="jax")
    finally:
        sys.argv = saved_argv
    a = np.array(rows)
    out = dict(t=a[:, 0], x=a[:, 1], y=a[:, 2], z=a[:, 3], vx=a[:, 4], vy=a[:, 5], vz=a[:, 6],
               alpha_deg=a[:, 7], speed=a[:, 8], cd=a[:, 9], mach=a[:, 10], thrust=a[:, 11])
    i = int(np.argmax(out["z"]))
    if i == len(out["z"]) - 1:
        raise RuntimeError("still climbing when the sim stopped; raise max_ticks")
    st = tb["stab"]
    cg0 = float(tb["cg"][0])
    out.update(
        apogee_m=float(out["z"][i]),
        apogee_time_s=float(out["t"][i]),
        ejection_time_s=tb.get("ejection_time", float("nan")),
        max_speed=float(out["speed"].max()),
        max_mach=float(out["mach"].max()),
        rod_exit_speed=float(np.interp(tb["site"].rod_length, np.linalg.norm(np.c_[out["x"], out["y"], out["z"]], axis=1), out["speed"])),
        drift_at_apogee_m=float(math.hypot(out["x"][i], out["y"][i])),
        stability_cal=(st.cp_from_nose - cg0) / tb["d_ref"],
        liftoff_mass_g=float(tb["mass"][0] * 1000),
        burn_time_s=tb["burn_time"],
    )
    return out


if __name__ == "__main__":
    from rocket_config import FLIGHTS

    import os as _os

    names = _os.environ.get("FLIGHTS", ",".join(FLIGHTS)).split(",")
    for name, r in zip(names, fly_many([FLIGHTS[n] for n in names])):
        print(f"{name}: apogee {r['apogee_m']:.1f} m ({r['apogee_m'] / 0.3048:.0f} ft) at {r['apogee_time_s']:.2f} s, "
              f"ejection at {r['ejection_time_s']:.2f} s, max speed {r['max_speed']:.1f} m/s, "
              f"off the rod at {r['rod_exit_speed']:.1f} m/s, stability {r['stability_cal']:.2f} cal, "
              f"liftoff mass {r['liftoff_mass_g']:.1f} g")
