# TEG-COR: telling cyberattacks from physical faults on a power grid

[![tests](https://github.com/likithavardhini/TEG-COR/actions/workflows/tests.yml/badge.svg)](https://github.com/likithavardhini/TEG-COR/actions/workflows/tests.yml)

**TEG-COR** (Temporal Event Graph CORrelation) watches a simulated power-distribution grid and, whenever alerts
start to fire, decides what is happening:

| Verdict | Example |
|---|---|
| **No incident** | load changes, authorized switching, network congestion |
| **Physical fault** | a short circuit cleared by a protection relay |
| **Cyberattack** | false data injection (FDI), denial of service (DoS), replay, forged breaker commands |
| **Cyber-physical** | an attack with a physical effect, or a fault during an attack |

It combines evidence from three layers that are usually monitored separately (**network packets**, **breaker
commands and relays**, and **voltages and power flows**), says *where* on the grid the incident is, and explains
its verdict. Everything runs in simulation: a pandapower model of the IEEE 33-bus feeder plus a Python emulator of
the field network.

![The dashboard classifying a physical fault, a cyberattack, and a cyber-physical incident](docs/images/dashboard_demo.gif)

*The dashboard verdict for a physical fault, a cyberattack (FDI), and a combined cyber-physical incident — each with its location on the feeder and a plain-language explanation.*

## Results at a glance

Held-out test split of the harder benchmark dataset (1,200 simulated runs; 179 test runs, 202 alert windows):

| Metric | Result |
|---|---|
| Accuracy, 4 classes | **92.1%** (95% CI 88.2–95.6%) |
| Macro-F1 | **0.93** (rules alone: 0.76) |
| Faults vs attacks | 96% of faults called faults; **no attack called a fault** |
| Localization | correct bus ranked first **97.9%** of the time; **96–100% on buses never seen in training** |
| False alarms | 0.61 per hour, all from network congestion |
| Speed | ~20 ms per alert window (median), 3.5 ms per detector step |

![Ablation study](docs/images/ablations.png)

**Main finding: an honest negative result.** The temporal event graph, the method's original hypothesis, does
*not* improve classification. A model without it (A5) or simple timestamp-based fusion scores the same within
confidence intervals. What does help, with intervals that exclude zero: **machine learning over fixed rules**,
**combining layers** rather than using any single one, and **training on look-alikes** (faults whose relay
report was lost; attacks that forge relay trips).

**Why gradient boosting, not a neural network?** On the same 83 features and the same split, a plain neural
network (MLP) scores **0.843** macro-F1 vs LightGBM's **0.935** — tree ensembles beat neural nets on tabular
features, as the literature finds. Run `python main.py nn-baseline`.

![Neural-network baseline](docs/images/nn_baseline.png)

<p float="left">
  <img src="docs/images/confusion.png" width="38%" alt="Confusion matrix" />
  <img src="docs/images/by_scenario.png" width="60%" alt="Detection by attack scenario" />
</p>

![Clock error robustness](docs/images/clock_errors.png)

Full tables, including robustness to broken asset maps and runtime: [docs/M8_results.md](docs/M8_results.md).
Write-up: [docs/technical_report.md](docs/technical_report.md).

## How it works

```mermaid
flowchart LR
    subgraph SIM["Simulation (ground truth hidden from the detectors)"]
        A["IEEE 33-bus feeder<br/>pandapower, 1 s steps"] --> B["Sensor noise +<br/>OT network emulator"]
        X["Scenario: faults, load changes,<br/>FDI, DoS, replay, command injection"] --> A
        X --> B
    end
    B --> P["Physical detector<br/>state estimation residuals"]
    B --> C["Cyber detector<br/>loss, latency, replay, sequence"]
    B --> K["Control validator<br/>commands vs. breaker states"]
    P & C & K --> G["Typed temporal<br/>event graph"]
    P & C & K --> F["Incident features"]
    G --> F
    F --> R["Rules"] & L["LightGBM"]
    G --> S
    R & L --> S["Calibrated stacker<br/>(abstains when unsure)"]
    S --> O["Verdict + location +<br/>SHAP & evidence paths"]
    O --> D["Streamlit dashboard<br/>and JSON / CSV / PDF reports"]
```

- **Simulation.** Each run is 180 s of the IEEE 33-bus feeder. Every run writes what the control centre would see
  (`observed/`) separately from the truth (`ground_truth/`); detectors and the model never read the truth.
- **Three detectors.** Weighted least-squares state estimation with normalized residuals and a calibrated
  threshold (physical); per-device packet loss, latency, replay and sequence checks (cyber); command/response and
  protection checks (control).
- **Event graph.** Alerts become nodes linked by time, grid distance and type (`PRECEDES`, `CONFLICTS_WITH`,
  `CORRELATES_WITH`, ...), with decay over time and hops and tolerance for clock uncertainty.
- **Fusion.** Hand-weighted rules and a LightGBM model (grouped cross-validation) are combined by a calibrated
  logistic stacker. Low confidence returns *Uncertain* instead of a guess.
- **Localization.** A bus-agnostic model ranks the affected buses, so it works on parts of the grid it never
  trained on.
- **Benchmark.** Two datasets of 1,200 runs each: an easy one, and a harder one with distractor events, mild
  DoS that looks like congestion, lost relay reports and forged relay trips. Ablations A1–A7 and experiments
  E1–E9 cover classification, grouping, false alarms, clock errors, unseen buses, broken asset maps and runtime.

## Extension: stealthy FDI (E10)

The benchmark's FDI biases one reading, which breaks the measurement model and is caught on its residuals. A
*stealthy* attacker who knows the grid forges a self-consistent set of readings instead, so the state estimator
sees no residual. E10 reproduces this known vulnerability on this system and tests a defence.

![Stealthy FDI and the authenticated-meter defence](docs/images/e10_stealthy_fdi.png)

- **The attack works.** Across all 32 buses, a naive forgery is caught **100%** of the time; the stealthy
  forgery is caught **0%** of the time. A plausible version (forging a fake load change) keeps every reading
  within normal bounds — no load above ×3 nominal — while still fooling the detector.
- **A defence that scales.** Authenticating a fraction of the meters end to end (e.g. IEC 62351) and cross-checking
  them against the state estimate cuts the attack's success rate from **91% to 18% at 30% of meters**, and to 0%
  at full coverage — partly by detecting the attack, partly by preventing it.
- **But a smart attacker needs much more.** An *adaptive* attacker that knows which meters are authenticated and
  routes around them still has a feasible attack on **66% of buses at 30% coverage** (vs 18% for a naive one);
  roughly 75% coverage is needed to stop it, and authenticating a bus's own meter always blocks the attack there.

Run `python main.py stealthy-fdi` (and `python main.py aware-attacker`). Details and tables:
[docs/E10_stealthy_fdi.md](docs/E10_stealthy_fdi.md).

## Extension: a second feeder, no retraining

Does the model learn incident physics, or just one feeder? To find out, the frozen `challenge_full` model —
trained only on the IEEE 33-bus feeder — classifies incidents on the **IEEE 69-bus** feeder it has never seen,
with nothing retrained or re-tuned.

![Generalization to the IEEE 69-bus feeder](docs/images/generalization_ieee69.png)

- **89.9% accuracy on the unseen feeder**, against 92.1% on the feeder it trained on — a two-point drop onto a
  grid twice the size, with a different topology and impedances.
- **The safety boundary transfers:** no attack is called a plain fault, and no fault a plain attack. Benign (100%)
  and cyberattack (98%) recall are essentially unchanged.
- This works because every feature is a topology-agnostic summary; only the pipeline's hard-coded "33 buses" had
  to become the loaded feeder's actual size. The 33-bus results are unchanged (all 140 original tests still pass).

Run it with `python main.py generalize`. Details: [docs/generalization.md](docs/generalization.md).

## Quick start

Requires Python 3.12. The trained models are included, so nothing has to be generated first.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python main.py demo        # simulates 6 scenarios (~1 minute) and classifies each
python main.py dashboard   # opens http://localhost:8501; choose Dataset = "My own runs"
```

Expected demo output:

```
OK  demo_1_load_change         expected No incident     got No incident         -  -
OK  demo_2_fault               expected Physical fault  got Physical fault   100%  BUS-9
OK  demo_3_fdi                 expected Cyberattack     got Cyberattack      100%  BUS-18
OK  demo_4_replay              expected Cyberattack     got Cyberattack       99%  BUS-4
OK  demo_5_control_injection   expected Cyberattack     got Cyberattack       99%  BUS-23
OK  demo_6_fault_plus_dos      expected Cyber-physical  got Cyber-physical   100%  BUS-9
```

### Your own scenario

Copy `config/my_fault.yaml`, edit its `actions:` list (commented examples of every action type are inside) and run:

```bash
python main.py simulate --config config/my_fault.yaml --out data/simulated/custom
```

The run then appears in the dashboard under *My own runs*.

### Reproducing the benchmark

The generated datasets (~1.3 GB) are not stored in the repository. To rebuild them and every number above:

```bash
python main.py generate --dataset-config config/dataset_config_hard.yaml --name challenge_full --scale 1.0
python main.py train --batch challenge_full
python main.py benchmark --batch challenge_full   # ablations, experiments, localizer
python main.py evaluate --batch challenge_full
python scripts/make_figures.py
```

The stealthy-FDI extension (E10) needs only the trained model, not the datasets:

```bash
python main.py stealthy-fdi            # writes data/results/stealthy_fdi/
python scripts/make_e10_figures.py
python main.py aware-attacker          # E10.3 adaptive attacker
python scripts/make_aware_figure.py
python main.py nn-baseline             # neural network vs LightGBM
python scripts/make_nn_figure.py
python main.py generalize              # IEEE 69-bus, writes data/results/generalization/
python scripts/make_generalization_figures.py
```

### Tests

```bash
python -m pytest -q
```

Tests that need the full generated dataset skip themselves when it is absent.

## Repository layout

```
main.py              command line: demo, simulate, detect, graph, generate, train, evaluate, benchmark, dashboard
config/              grid, detector, graph, model and dataset settings; my_fault.yaml scenario template
src/topology/        IEEE 33-bus and 69-bus networks, bus/line <-> field-device mapping
src/simulation/      scenario runner, disturbances, power flow, load profiles
src/attacks/         FDI, stealthy (residual-evading) FDI, DoS, replay, control injection
src/telemetry/       sensor noise and OT packet emulator
src/detection/       physical, cyber and control detectors
src/graph/           typed temporal event graph and its features
src/correlation/     rules, hybrid fusion, incident windows, localizer
src/training/        dataset generation, features, LightGBM, stacker, calibration
src/evaluation/      benchmark, ablations, robustness, stealthy-FDI and cross-feeder experiments, metrics
src/incident/        run analysis, incident reports, JSON/CSV/PDF export
src/dashboard/       Streamlit app and figures
models/              trained models used by the demo and dashboard
data/processed/      dataset labels and manifests
data/results/        test metrics, predictions, SHAP summaries, benchmark tables
docs/                results, technical report, dashboard guide, related work
tests/               pytest suite
```

## Limitations

- Everything is simulated, with one fixed data split and scenario difficulty chosen by the author, so absolute
  scores do not transfer to a real grid. The model is trained on the IEEE 33-bus feeder; it also classifies the
  unseen IEEE 69-bus feeder at 89.9% ([docs/generalization.md](docs/generalization.md)), but both are radial,
  single-substation feeders.
- Stealthy (residual-evading) FDI defeats the physical detector (shown in [E10](docs/E10_stealthy_fdi.md)); the
  only mitigation evaluated is authenticating a fraction of the meters, and an adaptive attacker that routes
  around them needs ~75% coverage to stop. The benchmark classifier itself is not hardened against stealthy FDI.
- Mild DoS is detected only about half the time, and all false alarms come from network congestion.
- The cyber detector must be told the field devices' clock quality (see the clock-error chart).

Related work and what is and is not new here: [docs/prior_art.md](docs/prior_art.md).
