"""Runs the full trained pipeline on one recorded run, reading only its observed/ folder.

This is what the dashboard shows: nothing here opens ground_truth/ or the labels.
"""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.correlation.hybrid_fusion import HybridModel
from src.correlation.incident_features import incident_features
from src.correlation.localizer import BusGeometry
from src.correlation.temporal_correlator import Window, candidate_windows, window_events
from src.detection.pipeline import DetectionResult, _static, load_detector_config, load_threshold, run_detectors
from src.graph.graph_builder import TemporalEventGraph, load_correlation_config
from src.incident.incident_report import localize, make_record
from src.telemetry.cyber_emulator import received_telemetry

NO_RATING_KA = 9999.0       # case33bw ships a 99999 kA placeholder instead of real thermal ratings


@dataclass
class Incident:
    window: Window
    events: list
    graph: TemporalEventGraph
    record: dict


@dataclass
class RunAnalysis:
    run_id: str
    received: pd.DataFrame       # telemetry that reached the collector
    detection: DetectionResult
    incidents: list[Incident]
    t_max: float


def load_models(batch: str) -> tuple[HybridModel, object]:
    d = Path("models") / batch
    return HybridModel.load(d / "hybrid_model.joblib"), joblib.load(d / "localizer.joblib")


def electrical_impact(received: pd.DataFrame, events: list, w: Window, net, limits: dict) -> dict:
    """Impact as the received sensor values show it, against the median of the samples before the alert.

    Falsified readings are included as reported: the collector cannot tell them apart by value alone.
    """
    win = received[(received.time >= w.start) & (received.time <= w.end)]
    before, after = win[win.time < w.trigger - 2.0], win[win.time >= w.trigger - 2.0]
    if before.empty:
        before = received[received.time <= received.time.min() + 5]

    def grid(d, m, key):
        return d[d.measurement == m].pivot_table(index="time", columns=key, values="value")
    v0, v = grid(before, "vm_pu", "bus_id").median(), grid(after, "vm_pu", "bus_id")
    out: dict = {"voltage_limits_pu": limits, "peak_voltage_deviation": None, "buses_without_supply": []}
    dark = v.columns[(v < 0.5).any()] if len(v) else []
    out["buses_without_supply"] = sorted(dark, key=lambda b: int(b[4:]))
    live = v.where(v >= 0.5)
    dv = (live - v0).stack() if len(live) else pd.Series(dtype=float)
    if len(dv):
        t, bus = dv.abs().idxmax()
        out["peak_voltage_deviation"] = {"bus_id": bus, "time": float(t), "delta_pu": round(float(dv[(t, bus)]), 4),
                                         "before_pu": round(float(v0[bus]), 4), "value_pu": round(float(live.loc[t, bus]), 4)}

    def outside(x):
        return sorted(x.index[(x < limits["min"]) | (x > limits["max"])], key=lambda b: int(b[4:]))
    out["buses_outside_limits_before"] = outside(v0)
    # Medians, so one noisy sample does not count as a violation.
    out["buses_outside_limits_during"] = outside(live.median().dropna()) if len(live) else []
    for m, name in (("p_mw", "active_load_mw"), ("q_mvar", "reactive_load_mvar")):
        b, a = grid(before, m, "bus_id").median(), grid(after, m, "bus_id")
        a = a.median().reindex(b.index)
        known = a.notna()
        out[name] = {"before": round(float(b[known].sum()), 3), "during": round(float(a[known].sum()), 3),
                     "buses_reporting": int(known.sum())}
    power = [e for e in events if e.event_type == "power_residual_high" and e.expected_value is not None]
    if power:
        e = max(power, key=lambda e: abs(e.observed_value - e.expected_value))
        out["largest_power_mismatch"] = {"bus_id": e.bus_id, "measurement": e.provenance["measurement"],
                                         "observed": round(e.observed_value, 4), "expected": round(e.expected_value, 4)}
    i0, i1 = grid(before, "i_ka", "branch_id").median(), grid(after, "i_ka", "branch_id").median()
    r = pd.Series((net.line.r_ohm_per_km * net.line.length_km / net.line.parallel).to_numpy(),
                  index=[f"BRANCH-{k + 1}" for k in range(len(net.line))])
    known = i0.index.intersection(i1.dropna().index)
    out["feeder_losses_mw"] = {"before": round(float((3 * i0[known] ** 2 * r[known]).sum()), 4),
                               "during": round(float((3 * i1[known] ** 2 * r[known]).sum()), 4),
                               "branches_reporting": len(known)}
    if len(known):
        d = i1[known] - i0[known]
        b = d.idxmax()
        out["largest_current_increase"] = {"branch_id": b, "before_ka": round(float(i0[b]), 4), "during_ka": round(float(i1[b]), 4)}
    rated = (net.line.max_i_ka < NO_RATING_KA).all()
    out["branch_thermal_loading"] = None if not rated else {
        b: round(float(100 * i1[b] / net.line.max_i_ka.iloc[int(b[7:]) - 1]), 1) for b in known}
    return out


def analyze_run(run_dir, run_id: str, model: HybridModel, localizer, limits: dict,
                network: str = "ieee33") -> RunAnalysis:
    observed = pd.read_parquet(Path(run_dir) / "observed" / "observed_telemetry.parquet")
    packets = pd.read_parquet(Path(run_dir) / "observed" / "packets.parquet")
    net, dmap = _static(network)
    det_cfg, corr, geo = load_detector_config(), load_correlation_config(), BusGeometry(net)
    det = run_detectors(observed, packets, det_cfg, load_threshold(det_cfg), run_tag=run_id, network=network)
    t_max = float(observed.time.max())
    received = received_telemetry(observed, packets, dmap)
    windows = candidate_windows(det.events, model.cfg["windows"], t_max)
    incidents = []
    if windows:
        feats = [incident_features(det.events, det.residuals, det.cyber_features, w, net, dmap, corr, model.cfg["rules"])
                 for w in windows]
        X = pd.DataFrame([f for f, _ in feats])
        rows = X.join(model.predict(X))
        shap_v, _ = model.shap_values(X)
        cb, cm = model.stacker_contributions(X)
        for i, (r, w) in enumerate(zip(rows.itertuples(), windows)):
            ev = window_events(det.events, w)
            rec = make_record(r, run_id, w, ev, feats[i][1], model, shap_v[i], cb[i], cm[i], localize(ev, localizer, geo, dmap))
            rec["electrical_impact"] = electrical_impact(received, ev, w, net, limits)
            incidents.append(Incident(w, ev, feats[i][1], rec))
    return RunAnalysis(run_id, received, det, incidents, t_max)