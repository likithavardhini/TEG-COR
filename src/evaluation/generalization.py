"""Cross-feeder generalization test: the frozen challenge_full model, trained only on the IEEE 33-bus feeder,
classifies incidents on the IEEE 69-bus feeder it has never seen.

Nothing is retrained or re-tuned: the same LightGBM model, the same rules and stacker, and the same detector
thresholds are applied to 69-bus scenarios. Because every TEG-COR feature is a topology-agnostic summary (counts,
maxima, fractions, hop-spans), the model can consume 69-bus features directly. This measures whether those
features carry the same meaning on a larger, differently-shaped feeder.

Run with `python main.py generalize`. Results: data/results/generalization/.
"""
from __future__ import annotations

import os

# Pin BLAS to one thread per process BEFORE numpy is imported: the 69-bus state estimator uses matrices large
# enough to trigger multithreaded BLAS, and with a process pool that oversubscribes the CPU and slows every run
# by an order of magnitude. One thread per worker, many workers, is far faster here.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulation.scenario import load_config, run_scenario
from src.topology.asset_mapping import DeviceMap
from src.topology.ieee33 import load_network

RESULTS = Path("data/results/generalization")
NETWORK = "ieee69"
FAULT_BRANCHES = ["BRANCH-5", "BRANCH-8", "BRANCH-20", "BRANCH-30", "BRANCH-45", "BRANCH-55", "BRANCH-60"]
FDI_BUSES = ["BUS-10", "BUS-21", "BUS-49", "BUS-61", "BUS-64", "BUS-65"]
REPLAY_IEDS = ["IED-7", "IED-24", "IED-50", "IED-61"]
DOS_IEDS = ["IED-9", "IED-49", "IED-61"]
CTRL_BRANCHES = ["BRANCH-12", "BRANCH-40", "BRANCH-58"]
CLASSES = ["BENIGN", "PHYSICAL_FAULT", "CYBER_ATTACK", "MIXED_CYBER_PHYSICAL"]


def _fault(branch):
    return {"type": "BRANCH_FAULT", "branch": branch, "time": 60.0, "protection_delay_s": 1.0,
            "fault_p_mw": 2.0, "fault_q_mvar": 4.0}


def scenarios() -> list[tuple[str, str, list]]:
    """(true_class, name, actions) across the four incident classes on the 69-bus feeder."""
    s = []
    # BENIGN: quiet runs and benign load changes
    s.append(("BENIGN", "normal", []))
    s.append(("BENIGN", "normal_2", []))
    for buses in (None, ["BUS-21", "BUS-61"], ["BUS-49", "BUS-50"]):
        s.append(("BENIGN", f"load_change_{buses}", [{"type": "LOAD_CHANGE", "start": 50.0, "magnitude": 0.18,
                                                       "ramp_seconds": 10.0, "buses": buses}]))
    # PHYSICAL_FAULT
    for br in FAULT_BRANCHES:
        s.append(("PHYSICAL_FAULT", f"fault_{br}", [_fault(br)]))
    # CYBER_ATTACK: FDI, replay, DoS, command injection
    for b in FDI_BUSES:
        s.append(("CYBER_ATTACK", f"fdi_{b}", [{"type": "FDI", "target_bus": b, "start_time": 60.0,
                                                "duration": 40.0, "intensity": "high", "mode": "relative", "direction": -1}]))
    for ied in REPLAY_IEDS:
        s.append(("CYBER_ATTACK", f"replay_{ied}", [{"type": "REPLAY", "targets": [ied], "start": 70.0,
                                                     "duration": 60.0, "record_offset_s": 60.0}]))
    for ied in DOS_IEDS:
        s.append(("CYBER_ATTACK", f"dos_{ied}", [{"type": "DOS", "targets": [ied], "start": 60.0,
                                                  "duration": 50.0, "loss_rate": 0.9, "extra_latency_ms": 200.0}]))
    for br in CTRL_BRANCHES:
        s.append(("CYBER_ATTACK", f"ctrl_{br}", [{"type": "CONTROL_INJECTION", "target_branch": br,
                                                  "action": "open", "time": 70.0}]))
    # MIXED_CYBER_PHYSICAL: a real fault whose relay evidence is suppressed by a cyberattack
    for br in ["BRANCH-8", "BRANCH-30", "BRANCH-55"]:
        s.append(("MIXED_CYBER_PHYSICAL", f"fault_dos_{br}",
                  [_fault(br), {"type": "DOS", "targets": ["RELAY"], "start": 55.0, "duration": 45.0,
                                "loss_rate": 0.9, "extra_latency_ms": 200.0, "_relay_of": br}]))
    for br in ["BRANCH-20", "BRANCH-45"]:
        s.append(("MIXED_CYBER_PHYSICAL", f"fault_fdi_{br}",
                  [_fault(br), {"type": "FDI", "target_bus": "BUS-61", "start_time": 62.0, "duration": 40.0,
                                "intensity": "high", "mode": "relative", "direction": -1}]))
    return s


_CACHE: dict = {}


def _models():
    if "m" not in _CACHE:
        from src.incident.analyzer import load_models
        _CACHE["m"] = load_models("challenge_full")
        _CACHE["dmap"] = DeviceMap(load_network(NETWORK), "config/asset_mapping_ieee69.yaml")
    return _CACHE["m"], _CACHE["dmap"]


def run_one(job: tuple[str, str, list, int]) -> dict:
    from src.incident.analyzer import analyze_run
    true_class, name, actions, seed = job
    (model, localizer), dmap = _models()
    actions = copy.deepcopy(actions)
    for a in actions:                                   # resolve the faulted branch's relay for the mixed case
        if a.get("targets") == ["RELAY"]:
            a["targets"] = [dmap.branch_device[a.pop("_relay_of")]]
    cfg = load_config("config/my_fault.yaml")
    cfg["experiment"]["name"] = f"gen_{name}_{seed}"
    cfg["experiment"]["seed"] = seed
    cfg["grid"]["network"] = NETWORK
    cfg["actions"] = actions
    res = run_scenario(cfg)
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d) / "run"
        (rd / "observed").mkdir(parents=True)
        res.observed_telemetry.to_parquet(rd / "observed/observed_telemetry.parquet", index=False)
        res.packets.to_parquet(rd / "observed/packets.parquet", index=False)
        analysis = analyze_run(rd, name, model, localizer, {"min": 0.95, "max": 1.05}, network=NETWORK)
    non_benign = [a for a in analysis.incidents if a.record["detection"]["incident_class"] != "BENIGN"]
    best = max(non_benign, key=lambda a: a.record["detection"]["incident_probability"], default=None)
    pred = best.record["detection"]["incident_class"] if best else "BENIGN"
    prob = best.record["detection"]["incident_probability"] if best else 0.0
    return {"true_class": true_class, "predicted_class": pred, "probability": round(prob, 3),
            "name": name, "seed": seed, "correct": pred == true_class}


def run_generalization(workers: int = 6, repeats: int = 3) -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = [(c, n, a, 7 + k) for c, n, a in scenarios() for k in range(repeats)]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(run_one, jobs))
    else:
        rows = [run_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "runs.csv", index=False)
    confusion = pd.crosstab(df.true_class, df.predicted_class).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    confusion.to_csv(RESULTS / "confusion.csv")
    # fault-vs-attack: is any attack ever called a physical fault, or vice versa?
    fault_as_attack = int(((df.true_class == "PHYSICAL_FAULT") & (df.predicted_class == "CYBER_ATTACK")).sum())
    attack_as_fault = int(((df.true_class == "CYBER_ATTACK") & (df.predicted_class == "PHYSICAL_FAULT")).sum())
    summary = {"network": NETWORK, "n_runs": len(df), "accuracy": round(df.correct.mean(), 3),
               "per_class_recall": {c: round(df[df.true_class == c].correct.mean(), 3)
                                    for c in CLASSES if (df.true_class == c).any()},
               "attack_called_fault": attack_as_fault, "fault_called_attack": fault_as_attack,
               "confusion": confusion.to_dict()}
    import json
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
