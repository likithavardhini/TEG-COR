# TEG-COR: cross-layer incident classification on a simulated distribution feeder

*Technical report, December 2026.*

## Abstract

Distribution-grid operators see alerts from three places that are usually monitored apart: the field network
(packets), the control system (breaker commands, relay messages) and the physical measurements (voltages, power
flows). A voltage sag can be a short circuit, a load change, or falsified data; a tripped breaker can be genuine
protection or a forged command. TEG-COR fuses the three layers to classify each burst of alerts as *no incident*,
*physical fault*, *cyberattack* or *mixed cyber-physical*, to locate it on the grid, and to explain the verdict.
The hypothesis was that a typed temporal event graph linking alerts across layers would improve classification.
On a 1,200-run benchmark built on the IEEE 33-bus feeder, the full system reaches 92.1% accuracy (95% CI
88.2–95.6%) and macro-F1 0.933, against 0.761 for hand-weighted rules. **The event graph adds no measurable
benefit**: a version without it scores 0.940 and timestamp-only fusion 0.934, both within interval of the full
system. Machine learning over rules, combining layers, and training on fault/attack look-alikes are what matter.
A bus-agnostic localizer ranks the right bus first 97.9% of the time, and 96–100% on buses held out of training.

## 1. Problem

For each window of alerts, decide among four classes and report the affected buses and lines:

| Class | Meaning |
|---|---|
| BENIGN | normal operation, load changes, authorized switching, network congestion |
| PHYSICAL_FAULT | a short circuit tripped by a protection relay |
| CYBER_ATTACK | FDI, DoS, replay or control injection (attack type also reported) |
| MIXED_CYBER_PHYSICAL | an attack with a physical effect, or a fault during an attack |

The hard cases are look-alikes: a fault whose relay report never arrived resembles a forged command; a forged
relay trip resembles a fault; mild DoS resembles congestion.

## 2. Simulation

- **Grid.** pandapower `case33bw` (12.66 kV), quasi-static AC power flow at 1 s steps for 180 s, voltage limits
  0.95–1.05 p.u.
- **Telemetry.** Gaussian sensor noise (0.003 p.u. voltage, 1.5% relative for P, Q, I). A Python OT emulator maps
  every bus and line to an IED/RTU and produces a packet log with latency, jitter, loss, sequence numbers,
  timestamps and clock error.
- **Scenarios.** Faults with configurable protection delay and lost pickup/trip reports; load steps and ramps;
  authorized reconfiguration; network congestion; FDI (relative, additive, ramp; 1/3/6% intensity); DoS; replay;
  control injection, optionally forging the relay's own trip.
- **Separation.** Each run writes `observed/` (what the control centre receives) and `ground_truth/`. Detectors,
  features and the analyzer read only `observed/`.

## 3. Method

**Detectors.**
*Physical:* Gauss-Newton weighted least-squares AC state estimation from 97 measurements per step; normalized
residuals and the J statistic; threshold τ = 4.41 from a Šidák correction (α = 0.001 per step), confirmed
empirically (4.36) on benign runs; three consecutive exceedances to alert. Voltage steps, supply loss and power
residuals are also reported.
*Cyber:* per-device loss, latency, replay, sequence/timestamp and unauthorized-source metrics over 5 s windows.
*Control:* unauthorized commands, commands without a physical response, state changes without a command,
protection pickup and trip.

**Incident windows.** A window spans 15 s before to 30 s after the first alert; the verdict is issued when it
closes. A new alert after 10 s of quiet elsewhere opens its own window.

**Temporal event graph.** Alerts become nodes anchored to buses, lines and devices. Edges of ten types
(`PRECEDES`, `CONFLICTS_WITH`, `CORRELATES_WITH`, `OBSERVED_ON`, `MEASURES`, `CONTROLS`, ...) are weighted by
temporal decay (τ = 10 s), spatial decay (λ = 2 hops) and a tolerance for the two events' combined clock
uncertainty. The strongest component gives a score S_G and structural features.

**Fusion.** 12 hand-weighted rules give a score S_R per class. LightGBM is trained on 83 layer, rule and graph
features with a 5-fold grouped cross-validated grid. A logistic stacker combines clipped logits of the LightGBM
probability, S_R and S_G; temperature scaling calibrates it. The system returns *Uncertain* if the top probability
is below 0.55 or the normalized entropy above 0.80.

**Localization.** A gradient-boosted ranker scores each bus from features that never name the bus (hop distance to
alerts, alert counts and types nearby, supply loss downstream), so it can be tested on unseen buses.

**Explanation.** Each incident record carries SHAP values of the LightGBM score, the stacker's per-component
log-odds, the strongest graph evidence paths and a plain-language narrative; it exports to JSON, CSV and PDF.

## 4. Data and protocol

Two datasets of 1,200 runs each, split by run 70/15/15 (842/179/179). The easy set (`pilot_full`) reached 98.4%
accuracy, so a harder set (`challenge_full`) was generated with distractor events, overlapping DoS and congestion
severities, 30% lost relay reports and 40% forged relay trips. All results below are on its test split (202 alert
windows, 107 incidents). Benchmark variants are means over 5 training seeds; intervals are 95% bootstrap intervals
over runs. The test split was scored once before the benchmark, and nothing was tuned afterwards.

## 5. Results

**Classification.** Accuracy 0.921, macro-F1 0.930–0.933, incident recall 0.91, false-alarm rate on harmless
windows 0.053, expected calibration error 0.025. Of 27 faults, 96% were called faults; of 80 attacks, none were.

**Ablations (macro-F1).**

| Variant | Macro-F1 (95% CI) |
|---|---|
| A1 Rules only | 0.761 (0.686–0.828) |
| Cyber-only classifier | 0.430 |
| Physical-only classifier | 0.830 |
| A2 Rules + physical | 0.917 |
| A3 Rules + cyber | 0.863 |
| A4 Rules + event graph | 0.862 |
| A5 Rules + LightGBM, no graph | 0.940 (0.909–0.966) |
| A6 Full, trained without look-alikes | 0.851 (0.788–0.907) |
| **A7 Full TEG-COR** | **0.933 (0.896–0.963)** |
| Timestamp-only fusion | 0.934 (0.901–0.960) |

A5 − A7 = +0.007 (−0.008 to +0.027); timestamp-only − A7 = +0.001 (−0.013 to +0.020). Both intervals include
zero and bound any graph benefit at about 0.01. Differences that exclude zero: ML over rules (A1, −0.172),
combining layers (cyber-only −0.503, physical-only −0.104), look-alike training (A6, −0.082).

**Per scenario.** Replay, control injection and the coordinated scenarios are detected 89–100%; FDI 73%;
DoS 49%, because mild DoS overlaps network congestion by design. Each row has only 9–11 incidents.

**Grouping.** Linking alerts by the graph's strongest component is more precise than taking the whole window
(0.75 vs 0.60) but splits incidents (recall 0.67 vs 1.00), for similar F1 (0.71 vs 0.75).

**False alarms.** 0.61 per hour over 3.6 benign hours, all from congestion runs.

**Localization.** Bus F1 0.911, top bus correct 97.9%, mean hop error 0.22. Holding groups of buses out of
training costs 1–3 points of class accuracy and leaves top-bus accuracy at 96–100%.

**Robustness.** With clock errors of 50 ms or more and the cyber detector's default 50 ms tolerance, almost every
benign window becomes a false alarm and accuracy falls to 0.12–0.13. Setting the tolerance to four standard
deviations of the clock error keeps accuracy at 0.90–0.91 up to 500 ms. Removing or corrupting 20% of the asset
map barely changes classification but lowers top-bus accuracy to 0.85–0.87.

**Runtime.** Detectors 3.5 ms per step; graph, classification and localization 20 ms per window (median), 51 ms
(95th percentile); 354 MB peak, well within a 1 s sampling interval.

## 6. Discussion

The graph's lack of benefit has a likely cause: the hand-built layer features already encode what the graph was
meant to add (supply loss downstream of a trip, sag before outage, hop span of alerts). A fair test of the graph
would remove those features from the no-graph baseline. The graph remains useful for presentation: the evidence
paths make a verdict auditable.

The value of look-alike training is the most practical finding. A model that has only seen clean faults and
clean attacks confuses the two once relay reports go missing or are forged.

The clock-error result is an operational warning: a cross-layer detector must be configured with each site's
clock quality, or timestamp checks turn ordinary skew into alarms.

## 7. Limitations and next steps

- Simulation only, one feeder, one fixed split; the authors chose scenario difficulty, so absolute numbers do not
  transfer to real grids.
- Stealthy FDI that keeps state-estimation residuals small defeats the physical detector, confirmed here in
  experiment E10 ([E10_stealthy_fdi.md](E10_stealthy_fdi.md)): a naive forgery is caught on every bus, a stealthy
  one on none. Authenticating a fraction of the meters and cross-checking them cuts the attack's success rate from
  91% to 18% at 30% coverage. An adaptive attacker that routes around the authenticated meters is far harder to
  stop — still feasible on 66% of buses at 30% coverage, needing roughly 75% to converge (E10.3).
- A second feeder tested without retraining shows the model generalizes beyond the IEEE 33-bus topology: on the
  unseen IEEE 69-bus feeder it classifies at 89.9% (vs 92.1%), with the fault-vs-attack boundary intact
  ([generalization.md](generalization.md)). Both feeders are radial and single-substation.
- Related work was reviewed in a focused, not systematic, way ([prior_art.md](prior_art.md)).

## Reproducing

See the README. `python main.py benchmark --batch challenge_full` regenerates every number in Section 5 from the
generated dataset; [M8_results.md](M8_results.md) has the full tables.
