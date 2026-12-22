# M8 evaluation results

Batch `challenge_full` (1,200 runs, harder scenarios). Test split: 179 runs, 202 scored windows, 107 incidents.
Values are means over 5 training seeds on one fixed split; intervals are 95% bootstrap intervals over runs.
Source files: `data/results/challenge_full/m8/` (`results.json`, `variants.csv`, `robustness.csv`, `predictions.parquet`).
Reproduce with `python main.py benchmark --batch challenge_full`.

## Main finding

**The primary hypothesis (spec 12.4) is not supported on this dataset.** Full TEG-COR (A7) does not classify
better than the same model without the event graph (A5), or than fusion by timestamps alone.

| Comparison | Macro-F1 difference | 95% interval |
|---|---|---|
| No graph (A5) minus full (A7) | +0.007 | -0.008 to +0.027 |
| Timestamp-only minus full (A7) | +0.001 | -0.013 to +0.020 |

Both intervals include zero. They also rule out a large benefit: at most about 0.01 macro-F1 in the graph's favour.

## E8: ablations and baselines

| Variant | Macro-F1 | 95% interval | Difference to A7 (95% interval) |
|---|---|---|---|
| A1 Rules only | 0.761 | 0.686-0.828 | -0.172 (-0.246 to -0.104) |
| A2 Rules + physical | 0.917 | 0.880-0.948 | -0.016 (-0.041 to +0.011) |
| A3 Rules + cyber | 0.863 | 0.807-0.909 | -0.070 (-0.114 to -0.035) |
| A4 Rules + event graph | 0.862 | 0.807-0.909 | -0.072 (-0.117 to -0.032) |
| A5 Rules + LightGBM, no graph | 0.940 | 0.909-0.966 | +0.007 (-0.008 to +0.027) |
| A6 Full, trained without look-alikes | 0.851 | 0.788-0.907 | -0.082 (-0.138 to -0.035) |
| **A7 Full TEG-COR** | **0.933** | 0.896-0.963 | reference |
| Cyber-only classifier | 0.430 | 0.364-0.492 | -0.503 (-0.570 to -0.439) |
| Physical-only classifier | 0.830 | 0.773-0.878 | -0.104 (-0.157 to -0.053) |
| Timestamp-only fusion | 0.934 | 0.901-0.960 | +0.001 (-0.013 to +0.020) |
| LightGBM, layer features only | 0.935 | 0.898-0.964 | +0.002 (-0.026 to +0.030) |

Graph only (S_G threshold, incident vs. benign): F1 0.828, recall 0.766, false-alarm rate 0.095.

What does help, with intervals that exclude zero: machine learning over fixed rules, combining layers over any
single layer, and training on fault/attack look-alikes.

A6 is our reading of "without fault-vs-attack contrastive training", which the spec does not define: training
without injected trips that pose as the relay and without genuine faults whose trip report never arrived.

## E1 and E2: detection by scenario (A7)

| Scenario | Test incidents | Detected | Class correct | Median alert delay |
|---|---|---|---|---|
| FDI | 11 | 73% | 73% | 0 s |
| DoS | 11 | 49% | 49% | 1 s |
| Replay | 11 | 100% | 100% | 0 s |
| Control injection | 11 | 100% | 100% | 0 s |
| Control injection + FDI | 9 | 100% | 89% | 0.3 s |
| Control injection + replay | 9 | 100% | 100% | 0 s |
| Fault + DoS | 9 | 100% | 100% | 1 s |
| Multi-bus FDI | 9 | 73% | 73% | 0 s |

The delay is from onset to the first alert. The class verdict follows up to 30 s later, when the window closes.
Each row has only 9-11 incidents, so one incident moves a percentage by about 10 points.

**Grouping (E2), 36 coordinated incidents.** Share of the incident's alerts collected, and how many collected alerts belong:

| | Precision | Recall | F1 |
|---|---|---|---|
| Event graph (strongest component) | 0.75 | 0.67 | 0.71 |
| Timestamps only (whole window) | 0.60 | 1.00 | 0.75 |

The graph leaves out more unrelated alerts but also splits incidents: 56% had all their alerts in one component.
Every strongest component spanned at least two layers.

## E3: faults vs. attacks

27 faults: 96% called a fault, 4% called an attack. 80 attacks: none called a fault.

## E4: false alarms

0.61 per hour over 3.6 benign hours. All come from network congestion runs (4.9 per hour over 0.45 hours);
none from normal operation, load changes or reconfiguration.

## Localization and E6

Test split: bus F1 0.911; the top-ranked bus is correct for 97.9% of alerted incidents; mean hop error 0.22.

| Held-out target buses | Runs | Class accuracy, unseen / seen | Bus F1, unseen / seen | Top bus correct, unseen / seen |
|---|---|---|---|---|
| Group 1 | 215 | 0.907 / 0.921 | 0.911 / 0.917 | 0.986 / 0.986 |
| Group 2 | 221 | 0.887 / 0.905 | 0.894 / 0.905 | 0.963 / 0.972 |
| Group 3 | 175 | 0.880 / 0.891 | 0.925 / 0.929 | 0.977 / 0.977 |
| Group 4 | 210 | 0.876 / 0.910 | 0.878 / 0.917 | 0.976 / 0.975 |
| Group 5 | 224 | 0.897 / 0.915 | 0.914 / 0.933 | 0.986 / 0.986 |
| BUS-18 | 26 | 0.885 / 0.885 | 0.912 / 0.910 | 1.000 / 1.000 |

"Seen" scores the same runs with models whose training included those buses (cross-validation over all splits).
Holding buses out costs 1-3 points of class accuracy in the five groups.

## E5: clock errors

| Clock error (standard deviation) | Accuracy, detector told | Accuracy, detector not told |
|---|---|---|
| 10 ms | 0.916 | 0.916 |
| 50 ms | 0.911 | **0.130** |
| 100 ms | 0.911 | **0.126** |
| 250 ms | 0.906 | **0.124** |
| 500 ms | 0.896 | **0.121** |

Reference 0.921. With its default 50 ms timestamp tolerance, the cyber detector treats a skewed clock as a
sequence/timestamp anomaly and almost every benign window becomes a false alarm. The tolerance must be set to
match the site's clock quality ("told" = tolerance of 4 standard deviations, at least 50 ms).

## E7: broken asset mapping

| Mapping entries affected | Accuracy, missing / wrong | Bus F1, missing / wrong | Top bus correct, missing / wrong |
|---|---|---|---|
| 5% | 0.916 / 0.921 | 0.859 / 0.858 | 0.933 / 0.904 |
| 10% | 0.921 / 0.916 | 0.865 / 0.830 | 0.933 / 0.904 |
| 20% | 0.911 / 0.916 | 0.760 / 0.775 | 0.865 / 0.846 |

Classification barely changes; localization degrades steadily.

## E9: runtime

Single process: detectors 3.5 ms per 1 s step; graph, classification and localization 20 ms per window (median),
51 ms (95th percentile), 160 ms (maximum). Peak memory 354 MB. Well inside a 1 s sampling interval.

## Limits

- Everything is simulated, on one feeder and one fixed split. Scenario difficulty was chosen by us, so absolute scores do
  not transfer to a real grid.
- Seeds vary the model training only, not the data split.
- The test split was scored once for M7 before this benchmark. No model or setting was changed in response.
- The hand-built layer features already include outage, sag and hop-span evidence, which may leave the graph
  little to add. This was not tested separately.
