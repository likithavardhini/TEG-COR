"""M7 orchestration: fit on train, calibrate on validation, then score the untouched test split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.correlation.hybrid_fusion import HybridModel
from src.correlation.rule_engine import CLASSES
from src.evaluation.metrics import add_misses, bootstrap_ci, evaluate
from src.training.feature_builder import feature_columns


def split_table(inc: pd.DataFrame, split: str, for_fit: bool) -> pd.DataFrame:
    roles = ("incident", "benign") if for_fit else ("incident", "benign", "missed")
    return inc[(inc.split == split) & inc.role.isin(roles)].reset_index(drop=True)


def train(inc: pd.DataFrame, cfg: dict, model_dir: str) -> HybridModel:
    tr, va = split_table(inc, "train", True), split_table(inc, "validation", True)
    assert not set(tr.campaign_id) & set(va.campaign_id)
    model = HybridModel.fit(tr, va, feature_columns(inc), cfg)
    out = Path(model_dir)
    model.save(out / "hybrid_model.joblib")
    va = split_table(inc, "validation", False)
    model.report["validation"] = evaluate(add_misses(va, model.predict(va)))
    (out / "training_report.json").write_text(json.dumps(model.report, indent=2), encoding="utf-8")
    return model


def test(inc: pd.DataFrame, model: HybridModel, cfg: dict) -> tuple[pd.DataFrame, dict]:
    te = split_table(inc, "test", False)
    d = add_misses(te, model.predict(te))
    b = cfg["bootstrap"]
    rep = {"all_windows": evaluate(d), "ci": bootstrap_ci(d, b["samples"], b["confidence"], cfg["seed"]),
           "alerted_windows_only": evaluate(d[d.triggered.astype(bool)]),
           "missed_incidents": int((d.role == "missed").sum())}
    by = d.assign(ok=d.pred_class == d.y_class).groupby("subtype").ok
    rep["accuracy_by_subtype"] = {k: [int(s.sum()), int(len(s))] for k, s in by}
    rules = d[[f"S_R_{c}" for c in CLASSES]].to_numpy().argmax(axis=1)
    rules[(d.role == "missed").to_numpy()] = 0
    rep["rules_only_accuracy"] = float(np.mean(np.array(CLASSES)[rules] == d.y_class))
    atk = d[d.y_attack != "NONE"]
    rep["attack_type_accuracy"] = float((atk.pred_attack == atk.y_attack).mean()) if len(atk) else None
    rep["status_counts"] = d.status.value_counts().to_dict()
    sure = d[d.status.isin(["CONFIRMED_ALERT", "NO_INCIDENT"])]
    rep["accuracy_when_not_uncertain"] = float((sure.pred_class == sure.y_class).mean())
    return d, rep


def shap_summary(model: HybridModel, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature and class, largest overall first."""
    v, _ = model.shap_values(X)
    s = pd.DataFrame(np.abs(v).mean(axis=0), index=model.features, columns=CLASSES)
    s["mean"] = s.mean(axis=1)
    return s.sort_values("mean", ascending=False)
