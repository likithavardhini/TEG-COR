"""Incident feature vector X_t for one window (spec Section 10.3).

Built only from detector outputs and the event graph. No feature names a specific bus or device, and none
holds an absolute time, so nothing about the simulator's schedule can leak in.
"""
import math
from collections import Counter

import numpy as np
import pandas as pd

from src.correlation.rule_engine import rule_indicators, rule_scores
from src.correlation.temporal_correlator import Window, window_events
from src.graph.event_schema import Event
from src.graph.graph_builder import TemporalEventGraph, build_graph
from src.graph.graph_features import graph_features

RESIDUAL_TYPES = ("voltage_residual_high", "power_residual_high")


def _hop_span(buses: set, hops: dict) -> int:
    buses = {b for b in buses if b}              # a device missing from the asset map has no known bus
    return max((hops[a][b] for a in buses for b in buses), default=0)


def _stats(x: np.ndarray, name: str) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"{name}_max": 0.0, f"{name}_mean": 0.0, f"{name}_p95": 0.0}
    return {f"{name}_max": float(x.max()), f"{name}_mean": float(x.mean()), f"{name}_p95": float(np.percentile(x, 95))}


def incident_features(events: list[Event], residuals: pd.DataFrame, cyber: pd.DataFrame, w: Window,
                      net, dmap, corr_cfg: dict, rule_weights: dict) -> tuple[dict, TemporalEventGraph]:
    ev = window_events(events, w)
    g = build_graph(ev, net, dmap, corr_cfg)
    n = Counter(e.event_type for e in ev)
    by_layer = {k: [e for e in ev if e.layer == k] for k in ("cyber", "control", "physical")}
    f: dict = {}

    # ---------- cyber ----------
    c = cyber[(cyber.time >= w.start) & (cyber.time <= w.end)]
    for comp in "DLRAQ":
        f[f"cyber_{comp}_max"] = float(c[comp].max()) if len(c) else 0.0
        f[f"cyber_{comp}_mean"] = float(c[comp].mean()) if len(c) else 0.0
    cy = by_layer["cyber"]
    devices = {e.asset_id for e in cy}
    f["cyber_event_count"] = len(cy)
    f["cyber_confidence_max"] = max((e.confidence for e in cy), default=0.0)
    f["cyber_device_count"] = len(devices)
    f["cyber_hop_span"] = _hop_span({b for b in map(dmap.bus_for_device, devices) if b}, g.hops)

    # ---------- control ----------
    f["ctrl_unauth_count"] = sum(e.event_type == "unauth_command" for e in by_layer["control"])
    f["ctrl_command_without_response"] = n["command_without_response"]
    f["ctrl_state_change_without_command"] = n["state_change_without_command"]
    f["ctrl_protection_count"] = n["protection_pickup"] + n["protection_trip"]
    f["ctrl_authorized_command_count"] = n["command_issued"]
    f["ctrl_unexplained_bus_count"] = sum(a.get("event_type") == "no_command_issued" for _, a in g.G.nodes(data=True))

    # ---------- physical ----------
    r = residuals[(residuals.time >= w.start) & (residuals.time <= w.end)]
    ok = r[r.converged.astype(bool)]             # unconverged steps hold no meaningful statistics
    f["phys_unobservable_fraction"] = float(1 - len(ok) / len(r)) if len(r) else 0.0
    f.update(_stats(ok.max_abs_rn.to_numpy(float), "phys_rn"))
    f.update(_stats((ok.J / ok.dof.clip(lower=1)).to_numpy(float), "phys_J_per_dof"))
    f["phys_neglog10_p_max"] = float((-np.log10(ok.chi2_p.clip(lower=1e-30))).max()) if len(ok) else 0.0
    n_bus = len(net.bus)
    n_meas = n_bus + 2 * (n_bus - 1)                      # V at every bus, P and Q at every non-slack bus
    f["phys_min_energized_fraction"] = float(r.n_energized.min() / n_bus) if len(r) else 1.0
    f["phys_min_available_fraction"] = float(r.m_available.min() / n_meas) if len(r) else 1.0
    flagged = [e for e in by_layer["physical"] if e.event_type in RESIDUAL_TYPES]
    per_bus = Counter(e.bus_id for e in flagged)
    f["phys_residual_event_count"] = len(flagged)
    f["phys_flagged_bus_count"] = len(per_bus)
    f["phys_top_bus_event_count"] = max(per_bus.values(), default=0)
    f["phys_top_bus_rn"] = max((e.anomaly_score for e in flagged), default=0.0)
    f["phys_flagged_hop_span"] = _hop_span(set(per_bus), g.hops)
    f["phys_power_residual_count"] = n["power_residual_high"]
    steps = [e for e in by_layer["physical"] if e.event_type == "voltage_step"]
    signs = [math.copysign(1, e.observed_value - e.expected_value) for e in steps]
    f["phys_voltage_step_count"] = len(steps)
    f["phys_step_bus_count"] = len({e.bus_id for e in steps})
    f["phys_step_hop_span"] = _hop_span({e.bus_id for e in steps}, g.hops)
    f["phys_step_max_abs"] = max((abs(e.observed_value - e.expected_value) for e in steps), default=0.0)
    f["phys_step_coherence"] = abs(float(np.mean(signs))) if signs else 0.0
    f["phys_deenergized_count"] = n["bus_deenergized"]
    f["phys_reenergized_count"] = n["bus_reenergized"]
    # A real fault sags voltages before the breaker opens; a forged or injected trip does not.
    outage = [e.event_time for e in ev if e.event_type in ("protection_trip", "bus_deenergized")]
    f["phys_sag_before_outage_count"] = sum(
        e.event_type == "voltage_step" and e.observed_value < e.expected_value
        and min(outage) - 2.5 <= e.event_time < min(outage) for e in ev) if outage else 0

    # ---------- graph ----------
    gf = graph_features(g, w.end, window=w.end - w.start)
    gf.pop("time")
    f.update({k: float(v) for k, v in gf.items()})

    # ---------- rules ----------
    ind = rule_indicators(f)
    f.update({f"rule_{k}": v for k, v in ind.items()})
    f.update(rule_scores(ind, rule_weights))
    return f, g
