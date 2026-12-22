"""Classification and calibration metrics (spec Section 12.3)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from src.correlation.rule_engine import CLASSES


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum(abs(conf[b == k].mean() - correct[b == k].mean()) * np.mean(b == k) for k in np.unique(b)))


def add_misses(table: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Join predictions. An incident that raised no alert is never classified: score it as a certain BENIGN."""
    d = table.join(pred)
    miss = d.role == "missed"
    d.loc[miss, [f"P_{c}" for c in CLASSES] + ["P_incident"]] = [1.0] + [0.0] * len(CLASSES)
    d.loc[miss, ["pred_class", "pred_attack", "status"]] = ["BENIGN", "NONE", "NO_ALERT"]
    d.loc[miss, "confidence"] = 1.0
    return d


def evaluate(d: pd.DataFrame) -> dict:
    """All headline metrics on joined rows (one per scored window)."""
    P = d[[f"P_{c}" for c in CLASSES]].to_numpy(float)
    yi = d.y_class.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    inc = (yi > 0).astype(int)
    p, r, f, n = precision_recall_fscore_support(d.y_class, d.pred_class, labels=list(CLASSES), zero_division=0)
    P_inc = d.P_incident.to_numpy(float)
    hit = (d.pred_class == d.y_class).to_numpy()
    return {
        "n": len(d), "accuracy": float(hit.mean()), "macro_f1": float(f.mean()),
        "incident_recall": float((P_inc[inc == 1] >= 0.5).mean()) if inc.any() else float("nan"),
        "benign_false_alarm_rate": float((P_inc[inc == 0] >= 0.5).mean()) if (inc == 0).any() else float("nan"),
        "pr_auc": float(average_precision_score(inc, P_inc)) if inc.any() else float("nan"),
        "brier_binary": float(np.mean((P_inc - inc) ** 2)),
        "brier_multi": float(np.mean(((P - np.eye(len(CLASSES))[yi]) ** 2).sum(axis=1))),
        "ece": ece(P.max(axis=1), hit.astype(float)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "n": int(n[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion": confusion_matrix(d.y_class, d.pred_class, labels=list(CLASSES)).tolist(),
    }


def bootstrap_ci(d: pd.DataFrame, samples: int, confidence: float, seed: int,
                 keys=("accuracy", "macro_f1", "incident_recall", "benign_false_alarm_rate", "brier_binary",
                       "brier_multi", "ece")) -> dict:
    """Percentile intervals, resampling whole runs so windows of one run stay together."""
    rng = np.random.default_rng(seed)
    rows = [g.to_numpy() for g in pd.Series(np.arange(len(d))).groupby(d.run_id.to_numpy()).groups.values()]
    vals = []
    for _ in range(samples):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        m = evaluate(d.iloc[pick])
        vals.append([m[k] for k in keys])
    q = (1 - confidence) / 2
    lo, hi = np.nanquantile(np.array(vals), [q, 1 - q], axis=0)
    return {k: [float(a), float(b)] for k, a, b in zip(keys, lo, hi)}
