# Optional: fly the Alpha III yourself

Not needed for the project: the sim is already checked against real flights in VALIDATION.md.
This is the plan if I ever get to fly one. The order matters: lock in the prediction, then fly.

## 1. Buy

| Item | Notes |
|---|---|
| Estes Alpha III kit (#1256) or the launch set (#1427, includes pad and controller) | about $20 kit / $45 set |
| Motors: A8-3, B6-4, C6-5 | buy at least 2 of each if you can, so you have repeat flights |
| Recovery wadding | the motor packs usually include it |
| A small altimeter | It must fit inside a 24.8 mm (BT-50) tube or ride in a payload section. Check the size and weight before buying. Weight matters: 10 g costs about 20 to 30 m of altitude (see RESULTS.md). |
| Kitchen scale that reads to 0.1 g | for step 2 |

An Alpha III has no payload bay. Options: a small altimeter that fits inside the body tube above the
wadding (check its size), or an Estes payload section kit that fits BT-50. Either way, **the
altimeter's weight goes into the model** as `extra_mass` in `rocket_config.py`.

## 2. Measure the real rocket (this is what makes the prediction yours)

Build the kit first, then measure. Each line in `rocket_config.py` tagged **ESTIMATE** gets replaced:

- [ ] **Weigh it** with no motor (and with the altimeter, separately). `dry_mass`, `extra_mass`
- [ ] **Balance point**: with no motor, balance it on a ruler edge; measure from the nose tip. `dry_cg_from_nose`
- [ ] **Overall length** nose tip to tail. `length`
- [ ] **Nose cone** length of the part that sticks out. `nose_length`
- [ ] **Fins** with a ruler: root chord, tip chord, span, sweep, thickness, and how far the fin starts from the tail
- [ ] **Launch rod** length. `rod_length` in Site

Then rerun: `.venv/bin/python predict.py`. **Save that RESULTS.md and commit it before you fly.** The
git timestamp proves the prediction came first.

Bonus check: with a C6-5 loaded, balance it again. The simulation's loaded CG is in `results.json`
(stability is CP minus CG). If your measured loaded balance point is close, the mass model is right.

## 3. Launch day

- [ ] Follow the NAR Model Rocket Safety Code and the Alpha III instructions. Launch only where it is legal and allowed, with an adult if your area requires it.
- [ ] Write down: air temperature, wind speed (a phone weather app is fine), rod tilt, time
- [ ] Put temperature and wind into `Site` in `rocket_config.py` and rerun `predict.py` (2 minutes with `MC_RUNS=50`) **before each flight**
- [ ] Fly, recover, read the altimeter's **peak altitude**
- [ ] `.venv/bin/python compare.py C6-5 <meters>` (add `ft` if the altimeter reads feet)

## 4. What counts as a good result

- **Inside the 90% range** means the model's uncertainty was honest.
- **Error under 5%** on the nominal is good for a hand-built drag model.
- **A consistent miss on all three motors** in the same direction points at drag (tune `cd_scale` once, using one motor, then see if it predicts the other two). That last test is the real one: calibrate on one motor, predict the others.

## 5. What the sim already says to watch for

- The ejection charge fires **before** apogee on all three motors (see RESULTS.md): the parachute comes
  out while the rocket is still rising at about 4 to 11 m/s. That is normal for these delays and it
  means the altimeter's peak may be a little lower than a clean coast would give.
- Off the rod at about 16 to 18 m/s with these motors, above the usual 15 m/s guideline, so weathercocking stays small.
