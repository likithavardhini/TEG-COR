"""M8: localization, ablation inputs, statistics and robustness helpers."""
import json

import numpy as np
import pandas as pd
import pytest

from src.correlation.localizer import BUSES, BusGeometry, bus_table, localization_metrics
from src.correlation.rule_engine import CLASSES
from src.detection.pipeline import _static
from src.evaluation.ablation import (VARIANTS, bootstrap, lookalike_runs, macro_f1_weighted, prepare, rules_only,
                                     timestamp_features)
from src.evaluation.robustness import corrupt_mapping, device_offsets, peak_memory_mb, remap_events, skew_events
from src.graph.event_schema import Event
from src.graph.graph_builder import build_graph, load_correlation_config


def ev(kind, bus, t=50.0, layer="physical", branch=None, obs=None, exp=None, score=5.0, i=0):
    return Event(event_id=f"{kind}{bus}{t}{i}", event_time=t, arrival_time=t, layer=layer, event_type=kind,
                 asset_id=bus.replace("BUS", "IED"), bus_id=bus, branch_id=branch, observed_value=obs, expected_value=exp,
                 anomaly_score=score, confidence=0.9, clock_uncertainty=0.005, provenance={"module": "t", "schema_version": "1"})


@pytest.fixture(scope="module")
def geo():
    return BusGeometry(_static()[0])


# ---------- localization ----------

def test_top_of_the_dark_area_is_found(geo):
    t = bus_table([ev("bus_deenergized", f"BUS-{n}") for n in range(11, 19)], geo)
    assert list(t.index[t.dark_top == 1]) == ["BUS-11"] and list(t.index[t.above_dark == 1]) == ["BUS-10"]


def test_bus_features_do_not_reveal_the_bus(geo):
    """The same evidence at two leaf buses gives identical rows."""
    a = bus_table([ev("voltage_residual_high", "BUS-18")], geo).loc["BUS-18"]
    b = bus_table([ev("voltage_residual_high", "BUS-33")], geo).loc["BUS-33"]
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_localization_metrics(geo):
    P = np.zeros((2, 33))
    P[0, BUSES.index("BUS-18")] = 0.9                                  # exact
    P[1, BUSES.index("BUS-16")] = 0.9                                  # one hop from BUS-17
    m = localization_metrics(P, [{"BUS-18"}, {"BUS-17"}], 0.5, geo.hops, missed=1, missed_targets=2)
    assert m["top1_exact"] == 0.5 and m["within_1_hop"] == 1.0 and m["mean_hop_error"] == 0.5
    assert m["precision"] == 0.5 and m["recall"] == 0.25               # 1 of 4 true buses found


# ---------- variants ----------

@pytest.fixture()
def table():
    cols = ["cyber_D_max", "ctrl_unauth_count", "ctrl_unexplained_bus_count", "phys_rn_max", "graph_S_G", "graph_components",
            "rule_fdi", "S_R", "tsg_S", "tsg_nodes"] + [f"S_R_{c}" for c in CLASSES]
    return pd.DataFrame(np.random.default_rng(0).uniform(0.1, 0.4, (4, len(cols))), columns=cols).assign(
        run_id=list("abcd"), split="test", role=["incident", "benign", "missed", "benign"], y_class="BENIGN")


def test_variants_only_see_their_own_inputs(table):
    for name, (_, rules, corr, _) in VARIANTS.items():
        t, cols = prepare(table, name)
        assert any(c.startswith("graph_") for c in cols) == (corr == "graph")
        assert ("ctrl_unexplained_bus_count" in cols) == (corr == "graph")
        assert any(c.startswith("tsg_") for c in cols) == (corr == "time")
        assert any(c.startswith(("rule_", "S_R")) for c in cols) == rules
        assert (t.S_R == 0.5).all() == (not rules)
        if corr is None:
            assert (t.graph_S_G == 0.5).all()                          # a logit of 0 tells the stacker nothing
        assert len(cols) == len(set(cols))
    assert "y_class" not in prepare(table, "A7")[1]


def test_rules_only_counts_misses_as_benign(table):
    table["S_R_CYBER_ATTACK"] = 0.9
    assert list(rules_only(table).pred_class) == ["CYBER_ATTACK", "CYBER_ATTACK", "BENIGN", "CYBER_ATTACK"]


def test_timestamp_fusion_ignores_location():
    near = timestamp_features([ev("voltage_step", "BUS-17", obs=1, exp=0), ev("voltage_step", "BUS-18", obs=1, exp=0)], 10.0)
    far = timestamp_features([ev("voltage_step", "BUS-2", obs=1, exp=0), ev("voltage_step", "BUS-18", obs=1, exp=0)], 10.0)
    assert near == far and near["tsg_weight_sum"] == pytest.approx(0.81)
    assert timestamp_features([], 10.0)["tsg_S"] == 0


def test_lookalike_runs():
    lab = pd.DataFrame({"run_id": ["a", "b", "c"], "actions": [
        json.dumps([{"type": "CONTROL_INJECTION", "forge_relay": True}]),
        json.dumps([{"type": "BRANCH_FAULT", "report_trip": False}]), json.dumps([{"type": "BRANCH_FAULT", "report_trip": True}])]})
    assert lookalike_runs(lab) == {"a", "b"}


# ---------- statistics ----------

def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    assert macro_f1_weighted(y, p, np.ones(200)) == pytest.approx(f1_score(y, p, average="macro"))


def test_bootstrap_separates_good_from_equal():
    rng = np.random.default_rng(0)
    y = np.array(CLASSES)[rng.integers(0, 4, 200)]
    worse = y.copy()
    worse[:60] = CLASSES[0]
    d = lambda p: pd.DataFrame({"run_id": np.arange(200), "seed": 0, "y_class": y, "pred_class": p})
    b = bootstrap({"A7": d(y), "same": d(y), "worse": d(worse)}, samples=200)
    assert b["same"]["diff_ci95"] == [0, 0] and b["worse"]["diff_ci95"][1] < 0


# ---------- robustness ----------

def test_clock_skew_uses_each_devices_own_offset():
    pk = pd.DataFrame({"msg_type": "telemetry", "src": ["IED-5", "IED-5", "IED-6"], "sample_time": [0.0, 1.0, 0.0],
                       "device_timestamp": [0.3, 1.3, -0.1]})
    off = device_offsets(pk)
    out = skew_events([ev("bus_deenergized", "BUS-5"), ev("bus_deenergized", "BUS-6"), ev("bus_deenergized", "BUS-7")], off)
    assert [round(e.event_time, 6) for e in out] == [50.3, 49.9, 50.0]
    assert all(e.arrival_time >= e.event_time for e in out)


@pytest.mark.parametrize("mode", ["missing", "wrong"])
def test_corrupt_mapping_changes_only_the_chosen_devices(mode):
    net, dmap = _static()
    bad, change = corrupt_mapping(dmap, 0.2, mode, np.random.default_rng(0))
    assert len(change) == 6
    for d, bus in dmap.ied_bus.items():
        assert (bad.bus_for_device(d) == bus) == (d not in change)
    assert dmap.bus_for_device(next(iter(change))) is not None           # the real map is untouched
    events = remap_events([ev("bus_deenergized", b, t=50 + i) for i, b in enumerate(BUSES[1:])], change)
    assert sum(e.bus_id != e.asset_id.replace("IED", "BUS") for e in events) == 6
    build_graph(events, net, bad, load_correlation_config())             # still builds with unknown locations


def test_peak_memory_is_plausible():
    assert 20 < peak_memory_mb() < 20000
