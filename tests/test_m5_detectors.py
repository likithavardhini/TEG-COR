"""M5 exit criteria: schema-valid events and calibrated single-layer detectors (spec Sections 7, 8.4, 9.5)."""
import copy
import inspect

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.detection.cyber_detector import cyber_features, detect_cyber
from src.detection.physical_detector import sidak_threshold
from src.detection.pipeline import calibrate_physical, load_detector_config, run_detectors
from src.graph.event_schema import SCHEMA_VERSION, Event
from src.simulation.scenario import load_config, run_scenario


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/attack_config.yaml")


@pytest.fixture(scope="module")
def det():
    return load_detector_config()


@pytest.fixture(scope="module")
def tau(det):
    return sidak_threshold(det["physical"]["alpha_per_step"], 97)


def _detect(res, det, tau):
    return run_detectors(res.observed_telemetry, res.packets, det, tau)


@pytest.fixture(scope="module")
def pilot(cfg, det, tau):
    return _detect(run_scenario(cfg), det, tau)


def _short(cfg, seconds=30.0, **overrides):
    c = copy.deepcopy(cfg)
    c["simulation"]["duration_seconds"] = seconds
    c["attack"]["enabled"] = False
    for path, value in overrides.items():
        node = c
        *head, last = path.split(".")
        for k in head:
            node = node[k]
        node[last] = value
    return c


# ---------- schema ----------

def test_every_event_passes_schema_revalidation(pilot):
    assert pilot.events
    for e in pilot.events:
        Event.model_validate(e.model_dump())
        assert e.arrival_time >= e.event_time
        assert e.provenance["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize("bad", [
    {"bus_id": "BUS-0"}, {"bus_id": "18"}, {"branch_id": "BRANCH-38"}, {"asset_id": "PLC-1"},
    {"arrival_time": 9.0}, {"confidence": 1.5}, {"anomaly_score": float("nan")},
    {"provenance": {"module": "x", "schema_version": "1", "attack_type": "FDI"}}, {"unexpected": 1},
])
def test_schema_rejects_invalid_records(bad):
    good = dict(event_id="e", event_time=10.0, arrival_time=10.01, layer="physical",
                event_type="voltage_residual_high", asset_id="IED-18", bus_id="BUS-18",
                anomaly_score=5.0, confidence=0.99, clock_uncertainty=0.005,
                provenance={"module": "physical_detector", "schema_version": SCHEMA_VERSION})
    Event(**good)
    with pytest.raises(ValidationError):
        Event(**{**good, **bad})


def test_detectors_cannot_receive_ground_truth():
    params = set(inspect.signature(run_detectors).parameters)
    # `network` only names which feeder model to use; it carries no per-run ground truth.
    assert params == {"observed", "packets", "det_cfg", "tau_r", "run_tag", "network"}


# ---------- FDI pilot (Section 9.5 / 15.3) ----------

def test_pilot_physical_events_localize_bus18_inside_window(pilot):
    phys = [e for e in pilot.events if e.layer == "physical"]
    assert {e.bus_id for e in phys} == {"BUS-18"}
    assert {e.asset_id for e in phys} == {"IED-18"} and {e.provenance["rtu"] for e in phys} == {"RTU-03"}
    resid = [e for e in phys if e.event_type == "voltage_residual_high"]
    assert [e.event_time for e in resid] == [float(t) for t in range(62, 90)]   # onset 60 s + 3-step persistence
    assert all(e.observed_value > e.expected_value for e in resid)             # +3% bias reads high
    assert min(e.confidence for e in resid) > 0.999
    steps = [(e.event_type, e.event_time, e.observed_value > e.expected_value) for e in phys if e not in resid]
    assert steps == [("voltage_step", 60.0, True), ("voltage_step", 90.0, False)]   # jump up, then back down


def test_pilot_has_no_cyber_or_control_events(pilot):
    assert [e for e in pilot.events if e.layer != "physical"] == []


@pytest.mark.parametrize("intensity,direction", [("high", -1), ("high", 1)])
def test_other_fdi_presets_localize_bus18(cfg, det, tau, intensity, direction):
    c = copy.deepcopy(cfg)
    c["simulation"]["duration_seconds"] = 120.0
    c["attack"].update(intensity=intensity, direction=direction)
    phys = [e for e in _detect(run_scenario(c), det, tau).events if e.layer == "physical"]
    assert phys and {e.bus_id for e in phys} == {"BUS-18"}
    assert all(60 <= e.event_time < 90 for e in phys if e.event_type != "voltage_step")
    assert {e.event_time for e in phys if e.event_type == "voltage_step"} <= {60.0, 90.0}


def test_low_fdi_never_mislocalizes(cfg, det, tau):
    c = copy.deepcopy(cfg)
    c["simulation"]["duration_seconds"] = 120.0
    c["attack"]["intensity"] = "low"
    phys = [e for e in _detect(run_scenario(c), det, tau).events if e.layer == "physical"]
    assert all(e.bus_id == "BUS-18" and 60 <= e.event_time < 90 for e in phys)


# ---------- false alarms and calibration ----------

@pytest.mark.parametrize("seed", [42, 7])
def test_benign_runs_raise_no_events(cfg, det, tau, seed):
    res = run_scenario(cfg, attack_enabled=False, seed=seed)
    assert _detect(res, det, tau).events == []


def test_residuals_follow_their_null_distribution(cfg, det, tau):
    res = run_scenario(cfg, attack_enabled=False, seed=11)
    s = _detect(res, det, tau).residuals
    assert s.converged.all() and (s.dof == 32).all()
    assert s.J.mean() == pytest.approx(32, rel=0.1)            # E[chi2_k] = k
    assert (s.max_abs_rn > tau).mean() <= 0.01


def test_calibration_agrees_with_sidak(cfg, det):
    d = copy.deepcopy(det)
    d["physical"]["calibration_seeds"] = [201, 202]
    r = calibrate_physical(cfg, d)
    assert r["tau_r"] >= r["sidak_threshold"]
    assert r["empirical_quantile"] == pytest.approx(r["sidak_threshold"], abs=0.5)


# ---------- cyber detector ----------

def test_packet_loss_triggers_drop_events_and_physical_stays_quiet(cfg, det, tau):
    res = run_scenario(_short(cfg, **{"communication.packet_loss_rate": 0.5}))
    out = _detect(res, det, tau)
    drops = [e for e in out.events if e.event_type == "packet_drop_spike"]
    assert drops and all(e.confidence > 0.99 for e in drops)
    assert not [e for e in out.events if e.layer == "physical"]


def test_latency_triggers_latency_events(cfg, det, tau):
    res = run_scenario(_short(cfg, **{"communication.latency_ms": 200.0}))
    events = [e for e in _detect(res, det, tau).events if e.layer == "cyber"]
    assert events and {e.event_type for e in events} == {"latency_spike"}


def test_replayed_frames_and_sequence_rollback_are_flagged(cfg, det):
    res = run_scenario(_short(cfg))
    p = res.packets
    victim = "IED-25"
    old = p[(p.src == victim) & (p.sample_time.between(5, 9))].copy()
    replay = old.assign(sample_time=old.sample_time + 10, arrival_time=old.arrival_time + 10)
    tampered = pd.concat([p[~((p.src == victim) & p.sample_time.between(15, 19))], replay])
    times = np.arange(0.0, 30.0, 1.0)
    found = detect_cyber(cyber_features(tampered, [victim, "IED-24"], times, 1.0, det["cyber"]), det["cyber"])
    kinds = {(e["asset_id"], e["event_type"]) for e in found}
    assert (victim, "replay_suspected") in kinds
    assert (victim, "sequence_timestamp_anomaly") in kinds
    assert not any(a == "IED-24" for a, _ in kinds)


# ---------- control validator ----------

def test_unauthorized_command_that_operates(cfg, det, tau):
    c = _short(cfg)
    c["control_commands"] = [{"time": 10.0, "target": "BRANCH-17", "action": "open", "authorized": False}]
    events = _detect(run_scenario(c), det, tau).events
    ctrl = {(e.event_type, e.branch_id, e.asset_id) for e in events if e.layer == "control"}
    assert ctrl == {("unauth_command", "BRANCH-17", "IED-18")}          # breaker obeyed: no missing response
    lost = [(e.bus_id, e.event_time) for e in events if e.event_type == "bus_deenergized"]
    assert lost == [("BUS-18", 11.0)]                                   # BUS-18 is a leaf: only it goes dark


def test_unauthorized_command_with_stuck_breaker(cfg, det, tau):
    c = _short(cfg)
    c["control_commands"] = [{"time": 10.0, "target": "BRANCH-17", "action": "open", "authorized": False, "fails": True}]
    ctrl = [e for e in _detect(run_scenario(c), det, tau).events if e.layer == "control"]
    kinds = {(e.event_type, e.branch_id, e.asset_id) for e in ctrl}
    assert kinds == {("unauth_command", "BRANCH-17", "IED-18"), ("command_without_response", "BRANCH-17", "IED-18")}


def test_breaker_change_without_command(cfg, det, tau):
    res = run_scenario(_short(cfg))
    o = res.observed_telemetry.copy()
    sel = (o.branch_id == "BRANCH-20") & (o.measurement == "line_closed") & (o.time >= 12)
    o.loc[sel, "value"] = 0.0
    ctrl = [e for e in run_detectors(o, res.packets, det, tau).events if e.layer == "control"]
    assert [(e.event_type, e.branch_id, e.event_time) for e in ctrl] == [("state_change_without_command", "BRANCH-20", 12.0)]


def test_authorized_command_with_no_response_is_flagged_alone(cfg, det, tau):
    c = _short(cfg)
    c["control_commands"] = [{"time": 10.0, "target": "BRANCH-5", "action": "open", "authorized": True, "fails": True}]
    ctrl = [e for e in _detect(run_scenario(c), det, tau).events if e.layer == "control"]
    # command_issued is the context record of the legitimate command; the only anomaly is the missing response.
    assert [(e.event_type, e.event_time) for e in ctrl] == [("command_issued", 10.0), ("command_without_response", 13.0)]
    assert ctrl[0].anomaly_score == 0.0
