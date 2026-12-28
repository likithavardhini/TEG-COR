# Cross-feeder generalization: IEEE 33-bus model on the IEEE 69-bus feeder

The benchmark trains and tests on one feeder, so a fair question is whether the model learned the incident
*physics* or just that feeder. This experiment answers it: the frozen `challenge_full` model — trained only on
the IEEE 33-bus feeder — classifies incidents on the **IEEE 69-bus** feeder, which it has never seen. Nothing is
retrained or re-tuned: the same LightGBM model, the same rules and stacker, and the same detector thresholds.

Run with `python main.py generalize` then `python scripts/make_generalization_figures.py`. Results:
`data/results/generalization/` (`runs.csv`, `confusion.csv`, `summary.json`).

![Generalization](images/generalization_ieee69.png)

## Why this is possible without retraining

Every TEG-COR feature is a topology-agnostic summary — counts, maxima, fractions, hop-spans — and no feature
names a specific bus or device. The localizer is already bus-agnostic. So the only work needed was to let the
pipeline run on a different-sized feeder: the network loader, device map, state estimator and feature
normalizations now take their sizes from the loaded network rather than hard-coding 33 buses. The 33-bus path is
unchanged (all 140 original tests still pass).

The IEEE 69-bus feeder (Baran & Wu 1989) is twice the size, with a different topology and impedances, and — unlike
the 33-bus case — has 20 zero-injection buses with no load. Those make the state estimator unobservable unless
their known-zero injection is added as a pseudo-measurement, which is the one substantive change the second feeder
required. The built network reproduces the textbook base case exactly (total load 3.80 MW, minimum voltage
0.909 p.u. at BUS-65).

## Result

99 runs across the four incident classes (3 seeds each). **Accuracy 89.9%**, against 92.1% on the feeder the model
was trained on — a drop of about two points onto a feeder it has never seen.

| True \ Predicted | Benign | Fault | Attack | Cyber-physical | Recall |
|---|---|---|---|---|---|
| **Benign** | 15 | 0 | 0 | 0 | 100% |
| **Physical fault** | 0 | 18 | 0 | 3 | 86% |
| **Cyberattack** | 1 | 0 | 47 | 0 | 98% |
| **Cyber-physical** | 0 | 0 | 6 | 9 | 60% |

What holds up and what does not:

- **The fault-vs-attack boundary is intact: no attack is called a plain fault, and no fault is called a plain
  attack.** This is the property the whole system exists to protect, and it transfers to the new feeder.
- **Benign (100%) and cyberattack (98%) recall are essentially unchanged** from the trained feeder.
- **The errors are all between adjacent classes.** Three pure faults (near the substation) are called
  cyber-physical, and six coordinated fault+FDI incidents are called pure cyberattacks — in both cases the model
  sees the real components but weighs the mix differently on the larger feeder. The cyber-physical (mixed) class,
  already the hardest, takes the biggest hit (60%).
- **One DoS attack is missed** (called benign). Mild DoS is the known-weak case on the 33-bus feeder too
  (~49% recall), so this is consistent, not new.

## Caveats

- One second feeder, with scenario templates chosen by the author; the numbers show that the learned behaviour
  transfers, not a grid-wide generalization rate.
- The detector thresholds are the 33-bus-calibrated values, applied unchanged. Re-calibrating on the 69-bus feeder
  would likely recover some of the lost accuracy, but the point here is zero re-tuning.
- The second feeder is radial with a single substation, like the first; a meshed or multi-substation network would
  need more than size parameterization.
