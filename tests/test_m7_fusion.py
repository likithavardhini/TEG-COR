"""M7: windows, labels, rules, features, stacking, calibration and explanations."""
import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from src.correlation import incident_features as incf
from src.correlation.hybrid_fusion import HybridModel, logit
from src.correlation.incident_features import incident_features
from src.correlation.rule_engine import CLASSES, rule_indicators, rule_scores
from src.correlation.temporal_correlator import Window, candidate_windows
from src.detection.physical_detector import WLSEstimator, sidak_threshold
from src.detection.pipeline import _static, load_detector_config, run_detectors
from src.evaluation.metrics import add_misses, ece, evaluate
from src.graph.graph_builder import load_correlation_config
from src.simulation.scenario import load_config, run_scenario
from src.telemetry.cyber_emulator import received_telemetry
from src.training.calibration import fit_temperature, softmax
from src.training.feature_builder import feature_columns, label_windows, load_model_config
from src.training.train_lightgbm import oof_proba

CFG = load_model_config()
W = CFG["windows"]


@pytest.fixture(scope="module")
def env():
    net, dmap = _static()
    det = load_detector_config()
    base = load_config("config/attack_config.yaml")
    base["attack"]["enabled"] = False
    base["simulation"]["duration_seconds"] = 100.0
    return {"net": net, "dmap": dmap, "det": det, "base": base, "corr": load_correlation_config(),
            "tau": sidak_threshold(det["physical"]["alpha_per_step"], 97)}


def features(env, actions, trigger=50.0):
    cfg = copy.deepcopy(env["base"])
    cfg["actions"] = actions
    res = run_scenario(cfg)
    out = run_detectors(res.observed_telemetry, res.packets, env["det"], env["tau"])
    f, _ = incident_features(out.events, out.residuals, out.cyber_features, Window(trigger - 15, trigger, trigger + 30),
                             env["net"], env["dmap"], env["corr"], CFG["rules"])
    return f


# ---------- windows and labels ----------

class _E:
    def __init__(self, t, kind="voltage_step", bus="BUS-5"):
        self.event_time, self.event_type, self.bus_id, self.asset_id = t, kind, bus, None


def test_candidate_windows_do_not_overlap_and_ignore_commands():
    ev = [_E(20, "command_issued"), _E(40), _E(55), _E(69.9), _E(71), _E(175)]
    ws = candidate_windows(ev, W, 179.0)
    assert [w.trigger for w in ws] == [40, 71]                 # 175 has no room for a full window
    assert (ws[0].start, ws[0].end) == (25, 70)


def test_stray_alert_does_not_swallow_a_later_attack():
    """A false alarm at BUS-18 (41 s) used to hold its window open over an attack starting at 68 s."""
    ev = [_E(41, bus="BUS-18"), _E(68.3, "unauth_command", "BUS-9"), _E(69, "bus_deenergized", "BUS-10")]
    ws = candidate_windows(ev, W, 179.0)
    assert [w.trigger for w in ws] == [41, 68.3] and ws[0].end < 68.3
    assert label_windows(ws, {"onset_time": 68.0, "end_time": 100.0}, W) == ["excluded", "incident"]


def test_continuing_or_same_place_alerts_stay_in_one_window():
    assert len(candidate_windows([_E(40), _E(45, bus="BUS-9"), _E(52, bus="BUS-20"), _E(60, bus="BUS-30")], W, 179.0)) == 1
    assert len(candidate_windows([_E(40), _E(60)], W, 179.0)) == 1


def test_window_labels():
    lab = {"onset_time": 60.0, "end_time": 90.0}
    ws = [Window(5, 20, 50), Window(17, 32, 62), Window(48, 63, 93), Window(79, 94, 124)]
    assert label_windows(ws, lab, W) == ["benign", "excluded", "incident", "excluded"]
    assert label_windows(ws, {"onset_time": None, "end_time": None}, W) == ["benign"] * 4
    assert label_windows([Window(45, 60, 90)], {"onset_time": 60.3, "end_time": float("nan")}, W) == ["incident"]


# ---------- features and rules ----------

@pytest.mark.parametrize("expected,actions", [
    ("BENIGN", []),
    ("BENIGN", [{"type": "LOAD_CHANGE", "start": 50, "magnitude": 0.15}]),
    ("PHYSICAL_FAULT", [{"type": "BRANCH_FAULT", "branch": "BRANCH-25", "time": 49.5, "protection_delay_s": 1.0}]),
    ("CYBER_ATTACK", [{"type": "FDI", "target_bus": "BUS-18", "start_time": 50, "duration": 30, "intensity": "medium"}]),
    ("CYBER_ATTACK", [{"type": "DOS", "targets": ["IED-18"], "start": 50, "duration": 30, "loss_rate": 0.9}]),
    ("CYBER_ATTACK", [{"type": "CONTROL_INJECTION", "target_branch": "BRANCH-27", "action": "open", "time": 50.3}]),
    ("MIXED_CYBER_PHYSICAL", [
        {"type": "CONTROL_INJECTION", "target_branch": "BRANCH-27", "action": "open", "time": 50.3},
        {"type": "REPLAY", "targets": ["IED-28", "IED-29"], "start": 50, "duration": 30, "record_offset_s": 35}]),
])
def test_rules_on_clear_cut_scenarios(env, expected, actions):
    f = features(env, actions)
    assert max(CLASSES, key=lambda c: f[f"S_R_{c}"]) == expected
    assert all(np.isfinite(v) for v in f.values())


def test_features_are_bus_agnostic_and_label_free(env):
    f = features(env, [])
    assert not any("BUS" in k or "IED" in k or "time" in k for k in f)
    assert set(inspect.signature(incident_features).parameters) == {
        "events", "residuals", "cyber", "w", "net", "dmap", "corr_cfg", "rule_weights"}
    assert "label" not in inspect.getsource(incf).lower().replace("labels", "").split('"""')[2]
    table = pd.DataFrame([{**f, "y_class": "BENIGN", "split": "train", "trigger_time": 1.0, "subtype": "NONE"}])
    assert not {"y_class", "split", "trigger_time", "subtype"} & set(feature_columns(table))


def test_rule_scores_are_bounded(env):
    s = rule_scores(rule_indicators(features(env, [])), {c: {k: 9.0 for k in CFG["rules"][c]} for c in CLASSES})
    assert all(0 <= v <= 1 for v in s.values())
    assert s["S_R"] == max(s[f"S_R_{c}"] for c in CLASSES if c != "BENIGN")


# ---------- estimator regression: near-critical measurements ----------

def test_residuals_do_not_depend_on_the_starting_point(env):
    cfg = copy.deepcopy(env["base"])
    cfg["simulation"]["duration_seconds"] = 40.0
    cfg["actions"] = [{"type": "DOS", "targets": ["IED-17", "IED-18"], "start": 5, "duration": 35, "loss_rate": 0.6}]
    res = run_scenario(cfg)
    est = WLSEstimator(env["net"], env["det"]["physical"]["sensor_sigma"])
    checked = 0
    for t, frame in received_telemetry(res.observed_telemetry, res.packets, env["dmap"]).groupby("time"):
        z, sig, avail = est.measurement_vector(frame)
        warm = est.estimate(z, sig, avail)
        est._x0 = None
        cold = est.estimate(z, sig, avail)
        if warm.converged and cold.converged:
            checked += 1
            np.testing.assert_allclose(warm.r_norm, cold.r_norm, atol=1e-3)
    assert checked > 5


# ---------- fusion ----------

@pytest.fixture(scope="module")
def toy():
    """Synthetic table: one informative feature per class, plus noise."""
    rng = np.random.default_rng(0)
    n = 480
    y = rng.integers(0, 4, n)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    for c in range(4):
        X[f"f{c}"] += 1.5 * (y == c)
        X[f"S_R_{CLASSES[c]}"] = np.clip(0.5 * (y == c) + rng.uniform(0, 0.5, n), 0, 1)
    X["S_R"] = X[[f"S_R_{c}" for c in CLASSES[1:]]].max(axis=1)
    X["graph_S_G"] = np.clip(0.4 * (y > 0) + rng.uniform(0, 0.6, n), 0, 1)
    feats = list(X.columns)
    X["y_class"] = np.array(CLASSES)[y]
    X["y_attack"] = np.where(y == 2, "FDI", np.where(y == 3, "MULTI_ATTACK", "NONE"))
    X["campaign_id"] = X["run_id"] = [f"r{i}" for i in range(n)]
    X["role"], X["subtype"], X["triggered"] = "incident", "x", True
    cfg = copy.deepcopy(CFG)
    cfg["lightgbm"]["grid"] = {"num_leaves": [7], "min_child_samples": [10], "learning_rate": [0.08]}
    cfg["lightgbm"]["fixed"]["n_estimators"] = 60
    tr, va, te = (X.iloc[a:b].reset_index(drop=True) for a, b in ((0, 300), (300, 390), (390, 480)))
    return HybridModel.fit(tr, va, feats, cfg), te, feats, tr


def test_probabilities_are_valid_and_useful(toy):
    model, te, _, _ = toy
    p = model.predict(te)
    P = p[[f"P_{c}" for c in CLASSES]].to_numpy()
    np.testing.assert_allclose(P.sum(axis=1), 1)
    assert p.P_incident.between(0, 1).all()
    assert (p.pred_class == te.y_class).mean() > 0.6
    assert set(p.status) <= {"UNCERTAIN", "NO_INCIDENT", "CONFIRMED_ALERT"}
    low = p.confidence < CFG["abstain"]["min_top_probability"]
    assert (p.status[low] == "UNCERTAIN").all()


def test_shap_values_add_up_to_the_model_output(toy):
    model, te, feats, _ = toy
    v, base = model.shap_values(te)
    assert v.shape == (len(te), len(feats), len(CLASSES))
    raw = model.base.predict(te[feats], raw_score=True)
    np.testing.assert_allclose(v.sum(axis=1) + base, raw, atol=1e-6)


def test_stacker_contributions_add_up(toy):
    model, te, _, _ = toy
    cb, _ = model.stacker_contributions(te)
    z = cb.sum(axis=1) + model.binary.intercept_[0] / model.T_b
    np.testing.assert_allclose(1 / (1 + np.exp(-z)), model.predict(te).P_incident, atol=1e-9)


def test_oof_never_trains_on_the_same_campaign(monkeypatch):
    import src.training.train_lightgbm as tl
    groups = np.repeat(np.arange(20), 3)
    X = pd.DataFrame({"g": groups.astype(float)})
    y = np.tile([0, 1, 2], 20)

    class Spy:
        classes_ = np.arange(3)

        def fit(self, X, y):
            self.seen = set(X.g)
            return self

        def predict_proba(self, X):
            assert not self.seen & set(X.g)
            return np.full((len(X), 3), 1 / 3)

    monkeypatch.setattr(tl, "make_model", lambda *_: Spy())
    assert (oof_proba(X, y, groups, {}, 5, 0, 3).sum(axis=1) > 0.99).all()


def test_save_and_load_round_trip(toy, tmp_path):
    model, te, _, _ = toy
    model.save(tmp_path / "m.joblib")
    pd.testing.assert_frame_equal(model.predict(te), HybridModel.load(tmp_path / "m.joblib").predict(te))


# ---------- calibration and metrics ----------

def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(6000, 4)) * 1.5
    y = np.array([rng.choice(4, p=p) for p in softmax(z)])
    assert fit_temperature(z * 3, y) == pytest.approx(3.0, rel=0.1)


def test_clipped_logit_is_finite():
    assert np.isfinite(logit([0.0, 1.0], 1e-6)).all()


def test_metrics_on_known_values_and_misses_count_as_errors():
    d = pd.DataFrame({"run_id": list("abcd"), "y_class": ["BENIGN", "BENIGN", "CYBER_ATTACK", "CYBER_ATTACK"],
                      "role": ["benign", "benign", "incident", "missed"], "triggered": [True, True, True, False]})
    pred = pd.DataFrame({f"P_{c}": [0.0] * 4 for c in CLASSES})
    pred["P_BENIGN"], pred["P_CYBER_ATTACK"] = [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]
    pred["P_incident"] = pred.P_CYBER_ATTACK
    pred["pred_class"] = ["BENIGN", "BENIGN", "CYBER_ATTACK", "CYBER_ATTACK"]
    pred["pred_attack"], pred["status"], pred["confidence"] = "FDI", "CONFIRMED_ALERT", 1.0
    m = evaluate(add_misses(d, pred))
    assert m["accuracy"] == 0.75 and m["incident_recall"] == 0.5 and m["benign_false_alarm_rate"] == 0
    assert m["brier_binary"] == 0.25 and m["brier_multi"] == 0.5          # the miss costs (1,1) over 4 rows
    assert ece(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == 0.5
