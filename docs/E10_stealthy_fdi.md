# E10: stealthy false data injection and an authenticated-meter defence

The benchmark's FDI biases one measurement, which breaks the measurement model and is caught on its residuals.
Prior work shows that *stealthy* FDI — forged data that satisfy the measurement model — defeats residual-based
detectors ([prior_art.md](prior_art.md), refs [1, 6, 7]). E10 reproduces that vulnerability on this system and
measures how far authenticating a fraction of the meters closes it.

Source: `src/attacks/stealthy_fdi.py`, `src/evaluation/stealthy_fdi.py`. Reproduce with
`python main.py stealthy-fdi` then `python scripts/make_e10_figures.py`. Results:
`data/results/stealthy_fdi/` (`e10_1_vulnerability.csv`, `e10_2_defense.csv`, `e10_summary.json`).

![E10](images/e10_stealthy_fdi.png)

## The attack

A stealthy attacker who knows the network model shifts the control centre's *state estimate* from x̂ to a chosen
x_fake and falsifies every reading consistently: `z_attacked = z + h(x_fake) - h(x̂)`. The estimator then
converges to x_fake with the same residuals as a clean run, so bad-data detection sees nothing. Two variants:

- **stealthy_local** — the textbook attack (Liu et al. 2009, AC form): shift only the target bus voltage. Few
  readings change, but on a distribution feeder the implied power readings are absurd.
- **stealthy_load** — forge a *consistent fake load change* at the target. Every forged reading stays within
  normal operating bounds, at the cost of touching more field devices (the whole feeder path to the target).

The attack ramps up and down over 20 s so it never produces a voltage step, and it is applied to the observed
telemetry exactly as the field devices would report it (voltage, power and line-current readings).

## E10.1 — the vulnerability

Every load bus (32) is attacked three ways at a matched −3 % target-voltage falsification (the `stealthy_load`
case uses a ×3 fake load change). The frozen `challenge_full` pipeline classifies each run.

| Attack | Runs flagged by TEG-COR | Median physical events | Median J/dof | Worst forged load | Field devices moved |
|---|---|---|---|---|---|
| Naive (forge one meter) | **100 %** (32/32) | 37 | 3.05 | unchanged (×1.0) | 1 |
| Stealthy, minimal (local) | **0 %** (0/32) | 0 | 0.87 | **×652** / down to −19 MW | 3 |
| Stealthy, plausible (load) | **0 %** (0/32) | 0 | 0.89 | **×3.0**, all positive | 28 |

The naive forgery is caught on every bus. Both stealthy forgeries pass the physical detector on every bus and
are classified BENIGN — the residual χ²/dof stays at its benign level (~0.9). The difference between the two
stealthy attacks is plausibility: the minimal attack hides only by posting impossible load readings (tens to
hundreds of times nominal, or negative); the load-change attack keeps every reading realistic but must forge
far more meters, which is exactly what the defence exploits.

## E10.2 — authenticating a fraction of the meters

Defence: a fraction of the IEDs are authenticated end to end (e.g. IEC 62351), so the attacker cannot forge
them. The control centre cross-checks the trusted meters against its state estimate *without* letting bad-data
removal discard them (trusted readings are known-good, so a large residual on one cannot be explained away).
A stealthy attack that needs to move a trusted meter therefore either leaves an irremovable residual (detected)
or cannot move the target at all (prevented).

The plausible `stealthy_load` attack is run on the 11 buses where it displaces the target voltage by ≥ 1 %
(a real threat), with random meter placement, 8 placements per fraction (616 runs). An attack *succeeds* only
if it both stays hidden and still displaces the control centre's belief by ≥ 1 %.

| IEDs authenticated | Attack succeeds (hidden & effective) | Defence holds (detected or prevented) | of which: detected |
|---|---|---|---|
| 0 % | 90.9 % | 9.1 % | 0 % |
| 10 % | 46.6 % | 53.4 % | 35 % |
| 20 % | 38.6 % | 61.4 % | 40 % |
| 30 % | 18.2 % | 81.8 % | 58 % |
| 50 % | 8.0 % | 92.0 % | 59 % |
| 75 % | 4.5 % | 95.5 % | 52 % |
| 100 % | 0 % | 100 % | 0 % |

Authenticating 30 % of the meters cuts the attack's success rate from 91 % to 18 %; 50 % brings it to 8 %. At
low coverage the defence works mostly by *detection* (a trusted meter near the target carries a large forged
change and raises a residual); at full coverage it works entirely by *prevention* (nothing can be forged, so
the "detected" share falls back to 0). Random placement means a budget-limited defender does not know which
meters matter, so the curve is the expected result over placements, not a best case.

## E10.3 — an aware (adaptive) attacker

E10.2 assumes the attacker does not know which meters are authenticated. A sophisticated attacker does, and
routes around them: it looks for a state shift that moves the target bus's voltage while leaving every
authenticated reading unchanged. Such a shift exists iff the target-voltage direction is not fully determined by
the authenticated measurements — a rank test on their Jacobian, evaluated over the same buses, fractions and
random placements as E10.2 (`python main.py aware-attacker`; `data/results/stealthy_fdi/e10_3_aware.csv`).

![Aware attacker](images/e10_aware_attacker.png)

| IEDs authenticated | Naive attacker succeeds (E10.2) | Aware attacker still has a feasible attack |
|---|---|---|
| 0 % | 90.9 % | 100 % |
| 10 % | 46.6 % | 85.2 % |
| 20 % | 38.6 % | 78.4 % |
| 30 % | 18.2 % | 65.9 % |
| 50 % | 8.0 % | 33.0 % |
| 75 % | 4.5 % | 4.5 % |
| 100 % | 0 % | 0 % |

The defence is far weaker against the aware attacker: authenticating 30 % of the meters cuts the naive attack to
18 % but still leaves the aware attacker a feasible attack on 66 % of buses, and roughly 75 % coverage is needed
before the two converge. Two things still hold for every attacker: full authentication blocks everything, and
**authenticating a target bus's own meter always blocks the attack on that bus** — so meter placement matters as
much as coverage. (This models feasibility, not plausibility: a feasible aware attack may still have to post
unusual loads, as the minimal attack in E10.1 does.)

## Caveats

- The attacker is assumed to know the network model and the live state, and to be able to forge any un-authenticated
  meter — the standard strong-attacker assumption for this threat. A real attacker's reach is usually narrower.
- E10.3 tests whether a stealthy aware attack *exists* (first-order feasibility), not how plausible its forged
  loads are; combining the feasibility test with the load-plausibility bound of E10.1 is the natural next step.
- Everything is on one feeder with one load profile. The numbers show the mechanism, not grid-wide rates.
