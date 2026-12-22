"""Incident records following the output contract of spec Section 15.2, with a plain-language narrative."""
import json
from pathlib import Path

import numpy as np

from src.correlation.hybrid_fusion import BINARY_INPUTS, MULTI_INPUTS
from src.correlation.localizer import BUSES, BusGeometry, bus_table
from src.correlation.rule_engine import CLASSES
from src.correlation.temporal_correlator import Window, window_events
from src.graph.event_schema import Event
from src.graph.graph_builder import build_graph
from src.graph.graph_features import evidence_paths

BRANCH_EVIDENCE = {"unauth_command", "protection_pickup", "protection_trip", "state_change_without_command",
                   "command_without_response"}
CLASS_TEXT = {"BENIGN": "no incident", "PHYSICAL_FAULT": "a physical fault", "CYBER_ATTACK": "a cyberattack",
              "MIXED_CYBER_PHYSICAL": "a combined cyber-physical incident"}
EVENT_TEXT = {"voltage_residual_high": "voltage readings that contradict the rest of the grid",
              "power_residual_high": "power readings that contradict the rest of the grid",
              "voltage_step": "sudden voltage changes", "bus_deenergized": "loss of supply", "bus_reenergized": "supply restored",
              "packet_drop_spike": "lost packets", "latency_spike": "delayed packets", "replay_suspected": "repeated frames",
              "sequence_timestamp_anomaly": "out-of-order or stale frames", "unauth_command": "unauthorized commands",
              "command_without_response": "commands with no breaker response",
              "state_change_without_command": "breaker changes with no command", "protection_pickup": "relay pickups",
              "protection_trip": "relay trips", "command_issued": "authorized commands"}


def load_events(path) -> list[Event]:
    """Events as the detectors wrote them; the evaluation-only event_role label is dropped."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        d.pop("event_role", None)
        out.append(Event.model_validate(d))
    return out


def _top(names, values, k=5) -> list[dict]:
    order = np.argsort(-np.abs(values))[:k]
    return [{"feature": names[i], "shap_value": round(float(values[i]), 4)} for i in order if abs(values[i]) > 1e-9]


def localize(ev: list[Event], localizer, geo: BusGeometry, dmap) -> dict:
    """Ranked buses (scores at or above the threshold, and always the best one) and the branches with
    switching evidence at those buses."""
    p = localizer.scores([bus_table(ev, geo)])[0]
    order = np.argsort(-p)
    buses = [{"bus_id": BUSES[i], "confidence": round(float(p[i]), 4)} for n, i in enumerate(order)
             if n == 0 or p[i] >= localizer.threshold]
    conf = {b["bus_id"]: b["confidence"] for b in buses}
    branches = {e.branch_id: conf[e.bus_id] for e in ev if e.event_type in BRANCH_EVIDENCE and e.branch_id and e.bus_id in conf}
    devices = list(dict.fromkeys(d for b in conf for d in (dmap.device_for_bus(b), dmap.bus_rtu[b])))
    return {"affected_buses": buses,
            "affected_branches": [{"branch_id": b, "confidence": c} for b, c in sorted(branches.items(), key=lambda x: -x[1])],
            "mapped_devices": devices, "scores": {BUSES[i]: round(float(p[i]), 4) for i in range(len(BUSES))}}


def percent(x: float) -> str:
    """Never claims certainty through rounding."""
    return ">99%" if x >= 0.995 else f"{x:.0%}"


def narrative(rec: dict, ev: list[Event]) -> str:
    """Plain-language summary built only from the record and its events."""
    d = rec["detection"]
    counts: dict = {}
    for e in ev:
        counts.setdefault(e.event_type, set()).add(e.bus_id or e.asset_id)
    seen = [f"{EVENT_TEXT.get(k, k)} ({len(v)} {'location' if len(v) == 1 else 'locations'})"
            for k, v in sorted(counts.items(), key=lambda x: -len(x[1]))]
    attack = "" if d["attack_type"] == "NONE" or d["incident_class"] in ("BENIGN", "PHYSICAL_FAULT") else f" ({d['attack_type'].replace('_', ' ').lower()})"
    out = [f"The first alert came at {rec['window']['alert_time']:.1f} s. The system's verdict is "
           f"{CLASS_TEXT[d['incident_class']]}{attack}, with {percent(d['calibrated_confidence'])} confidence."]
    if d["status"] == "UNCERTAIN":
        out.append("That is too low to act on without review: treat this as a suspected incident.")
    if seen:
        out.append("Evidence: " + "; ".join(seen) + ".")
    loc = rec.get("localization")
    if loc and d["incident_class"] != "BENIGN":
        best = loc["affected_buses"][0]
        out.append(f"Most likely location: {best['bus_id']} ({percent(best['confidence'])})"
                   + (f", with {len(loc['affected_buses']) - 1} more suspected." if len(loc["affected_buses"]) > 1 else "."))
    return " ".join(out)


def make_record(r, run_id: str, w: Window, ev: list[Event], g, model, shap_row, cb_row, cm_row, location: dict | None) -> dict:
    """One incident record. `r` is a prediction row (itertuples) joined with its features."""
    k = CLASSES.index(r.pred_class)
    rec = {
        "incident_id": f"{run_id}-t{w.trigger:g}",
        "window": {"start_time": w.start, "end_time": w.end, "alert_time": w.trigger},
        "detection": {"incident_class": r.pred_class, "attack_type": r.pred_attack,
                      "calibrated_confidence": round(float(r.confidence), 4), "status": r.status,
                      "incident_probability": round(float(r.P_incident), 4),
                      "class_probabilities": {c: round(float(getattr(r, f"P_{c}")), 4) for c in CLASSES}},
        "fusion_breakdown": {"lightgbm_prob": round(float(r.p_M_incident), 4), "rule_score_SR": round(float(r.S_R), 4),
                             "graph_score_SG": round(float(r.graph_S_G), 4),
                             "binary_log_odds": {n: round(float(v), 4) for n, v in zip(BINARY_INPUTS, cb_row)},
                             "class_log_odds": {n: round(float(v), 4) for n, v in zip(MULTI_INPUTS, cm_row[k])}},
        "evidence_path": evidence_paths(g, w.end, top_k=3, window=w.end - w.start),
        "top_shap_features": _top(model.features, shap_row[:, k], 8),
        "source_event_ids": [e.event_id for e in ev][:200],
    }
    if location is not None:
        rec["localization"] = location
    rec["narrative"] = narrative(rec, ev)
    return rec


def build_reports(rows, model, events_dir, net, dmap, corr_cfg, localizer=None) -> list[dict]:
    """`rows`: classified windows (features joined with predictions)."""
    shap_v, _ = model.shap_values(rows)
    cb, cm = model.stacker_contributions(rows)
    geo, reports = BusGeometry(net), []
    for i, r in enumerate(rows.itertuples()):
        w = Window(r.window_start, r.trigger_time, r.window_end, bool(r.triggered))
        ev = window_events(load_events(Path(events_dir) / f"{r.run_id}.jsonl"), w)
        loc = localize(ev, localizer, geo, dmap) if localizer is not None else None
        reports.append(make_record(r, r.run_id, w, ev, build_graph(ev, net, dmap, corr_cfg), model, shap_v[i], cb[i], cm[i], loc))
    return reports