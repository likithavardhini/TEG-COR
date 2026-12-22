"""Turns a generated batch into the incident table: detectors -> windows -> graphs -> X_t + labels.

Detectors and features read only observed/. Labels are joined afterwards, per window, in `label_windows`.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

META = ["run_id", "campaign_id", "family", "subtype", "split", "window_start", "trigger_time", "window_end",
        "triggered", "role", "y_class", "y_attack"]
# Events each attack type creates directly at the attacked asset (event_role labels, spec Section 10.2).
PRIMARY_TYPES = {"FDI": {"voltage_residual_high", "power_residual_high", "voltage_step"},
                 "DOS": {"packet_drop_spike", "latency_spike"},
                 "REPLAY": {"replay_suspected", "sequence_timestamp_anomaly"},
                 "CONTROL_INJECTION": {"unauth_command"}}


def load_model_config(path: str = "config/model_config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _num(x):
    return None if x is None or x != x else float(x)


def label_windows(windows, label: dict, cfg: dict) -> list[str]:
    """Role of each window: 'incident' (the one scored), 'benign', or 'excluded'.

    incident: first window that sees at least min_observed_seconds after onset.
    benign:   window that ends before the onset, or any window of a benign run.
    excluded: window that barely touches the onset (ambiguous), or one after the incident window, which
              would belong to the already open incident.
    """
    onset = _num(label["onset_time"])
    if onset is None:
        return ["benign"] * len(windows)
    end = _num(label["end_time"])
    end = onset if end is None else end          # an injected command is instantaneous
    roles, found = [], False
    for w in windows:
        if found:
            roles.append("excluded")
        elif w.end < onset:
            roles.append("benign")
        elif onset <= w.end - cfg["min_observed_seconds"] and end >= w.start:
            roles.append("incident")
            found = True
        else:
            roles.append("excluded")
    return roles


def event_role(e, label: dict, actions: list[dict], dmap) -> str:
    onset, end = _num(label["onset_time"]), _num(label["end_time"])
    if onset is None:
        return "BENIGN_CONTEXT" if actions else "UNRELATED_EVENT"
    if e.event_time < onset - 1.0:
        return "UNRELATED_EVENT"
    for a in actions:
        primary = {"protection_pickup", "protection_trip"} if a.get("forge_relay") else PRIMARY_TYPES.get(a["type"], ())
        if e.event_type not in primary:
            continue
        targets = ({a["target_bus"]} if a["type"] == "FDI" else {a["target_branch"]} if a["type"] == "CONTROL_INJECTION"
                   else set(a["targets"]))
        if a["type"] == "CONTROL_INJECTION":
            targets.add(dmap.branch_device[a["target_branch"]])
        if {e.bus_id, e.branch_id, e.asset_id} & targets:
            return "PRIMARY_ATTACK_EVENT"
    if e.event_type == "command_issued":
        return "BENIGN_CONTEXT"
    if e.layer == "cyber":                       # cyber alert away from every attacked device
        return "UNRELATED_EVENT"
    return "SECONDARY_SYMPTOM" if end is None or e.event_time <= end + 35.0 else "UNCERTAIN"


def process_run(job: tuple) -> list[dict]:
    """Detect, window, featurize and label one run. Runs in a worker process."""
    from src.detection.pipeline import _static, load_detector_config, load_threshold, run_detectors
    from src.graph.graph_builder import load_correlation_config

    run_dir, events_path, label, cfg = job
    det, corr = load_detector_config(), load_correlation_config()
    net, dmap = _static()
    observed = pd.read_parquet(Path(run_dir) / "observed" / "observed_telemetry.parquet")
    packets = pd.read_parquet(Path(run_dir) / "observed" / "packets.parquet")
    res = run_detectors(observed, packets, det, load_threshold(det), run_tag=label["campaign_id"])
    rows, roles = rows_from_detection(res, label, cfg, float(observed.time.max()), net, dmap, corr)
    actions = json.loads(label["actions"])
    with open(events_path, "w", encoding="utf-8") as f:
        for e in res.events:
            f.write(json.dumps({**e.model_dump(mode="json"), "event_role": event_role(e, label, actions, dmap)}) + "\n")
    return rows


def rows_from_detection(res, label: dict, cfg: dict, t_max: float, net, dmap, corr) -> tuple[list[dict], list[str]]:
    """Window, featurize and label one run's detector output."""
    from src.correlation.incident_features import incident_features
    from src.correlation.temporal_correlator import candidate_windows, sampled_window

    windows = candidate_windows(res.events, cfg["windows"], t_max)
    if not windows:
        windows = [sampled_window(np.random.default_rng([label["seed"], 11]), cfg["windows"], t_max)]

    # ---- labels enter only below this line ----
    roles = label_windows(windows, label, cfg["windows"])
    if not windows[0].triggered and label["incident_class"] != "BENIGN":
        roles = ["missed"]                       # no alert at all: never classified, counted as a miss
    rows = []
    for w, role in zip(windows, roles):
        feats, _ = incident_features(res.events, res.residuals, res.cyber_features, w, net, dmap, corr, cfg["rules"])
        inc = role in ("incident", "missed")
        rows.append({**{k: label[k] for k in ("run_id", "campaign_id", "family", "subtype", "split")},
                     "window_start": w.start, "trigger_time": w.trigger, "window_end": w.end, "triggered": w.triggered,
                     "role": role,
                     "y_class": label["incident_class"] if inc else "BENIGN" if role == "benign" else None,
                     "y_attack": label["attack_type"] if inc else "NONE" if role == "benign" else None, **feats})
    if label["incident_class"] != "BENIGN" and not any(r["role"] in ("incident", "missed") for r in rows):
        rows.append({**rows[-1], "role": "missed", "triggered": False, "y_class": label["incident_class"],
                     "y_attack": label["attack_type"]})   # alerts fired, but none of them covers the incident
    return rows, roles


def build_features(batch: str, cfg: dict, workers: int = 6, sim_root="data/simulated", events_root="data/events",
                   processed_root="data/processed", log=print) -> pd.DataFrame:
    labels = pd.read_parquet(Path(processed_root) / batch / "labels.parquet")
    ev_dir = Path(events_root) / batch
    ev_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(Path(sim_root) / batch / r["run_id"]), str(ev_dir / f"{r['run_id']}.jsonl"), r, cfg)
            for r in labels.to_dict("records")]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"                      # inherited by workers: 33x33 problems gain nothing from threads
    t0, rows = time.time(), []
    if workers <= 1:
        results = map(process_run, jobs)
    else:
        pool = ProcessPoolExecutor(workers)
        results = pool.map(process_run, jobs, chunksize=4)
    for i, r in enumerate(results, 1):
        rows += r
        if i % 100 == 0 or i == len(jobs):
            log(f"[{i}/{len(jobs)}] {time.time() - t0:.0f}s")
    if workers > 1:
        pool.shutdown()
    df = pd.DataFrame(rows)
    df.to_parquet(Path(processed_root) / batch / "incidents.parquet", index=False)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META]
