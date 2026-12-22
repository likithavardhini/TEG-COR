"""Harder dataset: overlapping severities, unrelated background events, lost and forged relay messages."""
import copy
import json

import pytest

from src.correlation.incident_features import incident_features
from src.correlation.temporal_correlator import Window
from src.detection.physical_detector import sidak_threshold
from src.detection.pipeline import _static, load_detector_config, run_detectors
from src.graph.graph_builder import load_correlation_config
from src.simulation.scenario import load_config, run_scenario
from src.training.dataset_builder import plan_runs
from src.training.feature_builder import event_role, load_model_config


@pytest.fixture(scope="module")
def plan():
    return plan_runs(load_config("config/dataset_config_hard.yaml"), "t", 0.1)


def detect(actions):
    det = load_detector_config()
    cfg = load_config("config/attack_config.yaml")
    cfg["attack"]["enabled"] = False
    cfg["simulation"]["duration_seconds"] = 100.0
    cfg["actions"] = actions
    res = run_scenario(cfg)
    out = run_detectors(res.observed_telemetry, res.packets, det, sidak_threshold(det["physical"]["alpha_per_step"], 97))
    net, dmap = _static()
    f, _ = incident_features(out.events, out.residuals, out.cyber_features, Window(35, 50, 80), net, dmap,
                             load_correlation_config(), load_model_config()["rules"])
    return res, {e.event_type for e in out.events}, f, out.events


def test_background_is_benign_and_leaves_labels_alone(plan):
    expected = {"CYBER_ATTACK": {"FDI", "DOS", "REPLAY", "CONTROL_INJECTION"}, "PHYSICAL_FAULT": {"BRANCH_FAULT"}}
    extra = 0
    for _, lab in plan:
        types = [a["type"] for a in json.loads(lab["actions"])]
        malicious = [t for t in types if t in expected["CYBER_ATTACK"]]
        if lab["incident_class"] in ("BENIGN", "PHYSICAL_FAULT"):
            assert not malicious
        else:
            assert malicious
        if lab["subtype"] in ("FDI", "DOS", "REPLAY", "CONTROL_INJECTION", "BRANCH_FAULT"):
            assert len(types) <= 2
            extra += len(types) == 2
    assert extra > 10


def test_congestion_and_dos_severity_overlap(plan):
    acts = [a for _, lab in plan for a in json.loads(lab["actions"])]
    dos = [a["loss_rate"] for a in acts if a["type"] == "DOS"]
    benign = [a["loss_rate"] for a in acts if a["type"] == "COMM_DEGRADATION"]
    assert min(dos) < max(benign)


def test_plan_is_deterministic(plan):
    again = plan_runs(load_config("config/dataset_config_hard.yaml"), "t", 0.1)
    assert [lab for _, lab in plan] == [lab for _, lab in again]


def test_fault_without_relay_reports_still_trips():
    fault = {"type": "BRANCH_FAULT", "branch": "BRANCH-25", "time": 49.5, "protection_delay_s": 1.2,
             "report_pickup": False, "report_trip": False}
    res, kinds, f, _ = detect([fault])
    assert not (res.packets.msg_type == "protection").any()
    assert "bus_deenergized" in kinds and "state_change_without_command" in kinds
    assert f["phys_sag_before_outage_count"] > 0


def test_forged_trip_looks_authentic_but_has_no_sag():
    inj = {"type": "CONTROL_INJECTION", "target_branch": "BRANCH-25", "action": "open", "time": 50.3,
           "forge_relay": True, "forge_pickup": True}
    res, kinds, f, events = detect([inj])
    msgs = res.packets[res.packets.msg_type == "protection"]
    assert list(msgs.action) == ["pickup", "trip"] and msgs.authenticated.all()
    assert "unauth_command" not in kinds and "bus_deenergized" in kinds
    assert f["phys_sag_before_outage_count"] == 0
    assert f["S_R_CYBER_ATTACK"] > f["S_R_PHYSICAL_FAULT"]
    label = {"onset_time": 50.3, "end_time": None}
    trip = next(e for e in events if e.event_type == "protection_trip")
    assert event_role(trip, label, [inj], _static()[1]) == "PRIMARY_ATTACK_EVENT"