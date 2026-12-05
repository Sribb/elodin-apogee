"""The rocket, the launch site, and where every number came from.

Every value has a SOURCE tag:
  PUBLISHED  from Estes or the NAR motor certification data
  ESTIMATE   my best guess until I measure the real kit (see FLIGHT_PLAN.md, "Measure")
  CHOICE     a setting I picked for the simulation

Units are SI everywhere: meters, kilograms, seconds, newtons.
Positions along the rocket are measured from the nose tip, toward the tail.
"""

from dataclasses import dataclass, field, replace

IN = 0.0254  # meters per inch


@dataclass(frozen=True)
class Rocket:
    name: str = "Estes Alpha III"
    # Body
    body_diameter: float = 0.976 * IN  # PUBLISHED: BT-50 tube outer diameter (24.8 mm)
    length: float = 12.25 * IN  # PUBLISHED: 12.1 to 12.3 in depending on source; MEASURE
    nose_length: float = 0.070  # ESTIMATE: plastic ogive nose cone; MEASURE
    # Fins: 3 fins on a one-piece plastic fin can
    fin_count: int = 3  # PUBLISHED
    fin_root_chord: float = 0.060  # ESTIMATE: where the fin meets the tube; MEASURE
    fin_tip_chord: float = 0.025  # ESTIMATE: outer edge; MEASURE
    fin_span: float = 0.045  # ESTIMATE: tube surface to fin tip; MEASURE
    fin_sweep: float = 0.035  # ESTIMATE: root leading edge to tip leading edge, along the tube; MEASURE
    fin_thickness: float = 0.002  # ESTIMATE; MEASURE
    fin_root_le_from_tail: float = 0.060  # ESTIMATE: fin root leading edge, measured up from the tail; MEASURE
    # Launch lug (the little tube that slides over the launch rod)
    lug_outer_diameter: float = 0.005  # ESTIMATE
    surface_roughness: float = 20e-6  # ESTIMATE: smooth plastic and paper tube (OpenRocket "smooth paint" is 20 um)
    # Mass of the rocket WITHOUT a motor
    dry_mass: float = 0.034  # PUBLISHED: Estes lists 1.2 oz (34 g); WEIGH YOURS
    dry_cg_from_nose: float = 0.175  # ESTIMATE: balance point without a motor; MEASURE (balance test)
    extra_mass: float = 0.0  # CHOICE: altimeter, clay, tape; add what you actually fly with
    extra_mass_from_nose: float = 0.040  # CHOICE: where that extra mass sits (near the nose)

    @property
    def fin_root_le_from_nose(self) -> float:
        return self.length - self.fin_root_le_from_tail


@dataclass(frozen=True)
class Site:
    elevation_m: float = 200.0  # CHOICE: about Frisco, Texas ground level
    temperature_c: float = 12.0  # CHOICE: a December afternoon; set it on launch day
    wind_speed: float = 0.0  # CHOICE: m/s; 1 m/s is about 2.2 mph
    wind_heading_deg: float = 0.0  # CHOICE: direction the wind blows TOWARD, degrees from +x
    rod_length: float = 0.90  # ESTIMATE: Estes 1/8 in rod (two pieces); MEASURE
    rod_tilt_deg: float = 0.0  # CHOICE: tilt from vertical
    rod_heading_deg: float = 0.0  # CHOICE: direction the rod leans toward


@dataclass(frozen=True)
class Flight:
    motor: str = "C6"  # which data/<motor>.eng file to fly
    delay_s: float = 5.0  # PUBLISHED: the number after the dash, e.g. C6-5
    rocket: Rocket = field(default_factory=Rocket)
    site: Site = field(default_factory=Site)
    cd_scale: float = 1.0  # CHOICE: multiply my drag estimate (Monte Carlo varies this)
    impulse_scale: float = 1.0  # CHOICE: multiply the motor's thrust (motors vary from the average)
    dt: float = 1.0 / 400.0  # CHOICE: simulation step, s


# The three motors the Alpha III is rated for, with the delays Estes recommends for it.
FLIGHTS = {
    "A8-3": Flight(motor="A8", delay_s=3.0),
    "B6-4": Flight(motor="B6", delay_s=4.0),
    "C6-5": Flight(motor="C6", delay_s=5.0),
}


def with_changes(f: Flight, **kw) -> Flight:
    """Copy a Flight, changing rocket.*, site.* or flight fields by name, e.g. rocket__dry_mass=0.036."""
    rocket_kw = {k[8:]: v for k, v in kw.items() if k.startswith("rocket__")}
    site_kw = {k[6:]: v for k, v in kw.items() if k.startswith("site__")}
    flight_kw = {k: v for k, v in kw.items() if "__" not in k}
    return replace(f, rocket=replace(f.rocket, **rocket_kw), site=replace(f.site, **site_kw), **flight_kw)
