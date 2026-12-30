"""Model comparison: a neural network vs gradient boosting on the same features.

TEG-COR's classifier is a LightGBM model (plus rules and a calibrated stacker). A fair question is whether a
neural network would do better. This trains a multi-layer perceptron and a plain LightGBM classifier on the
*same* 83 engineered features and the *same* train/test split, and reports macro-F1 and accuracy. It is a
model-vs-model baseline on the window-classification task, not a re-run of the full calibrated pipeline, so the
numbers are for comparison between classifiers, not a restatement of the 0.933 headline macro-F1.

Run with `python main.py nn-baseline`. Results: data/results/nn_baseline/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("data/results/nn_baseline")
CLASSES = ["BENIGN", "PHYSICAL_FAULT", "CYBER_ATTACK", "MIXED_CYBER_PHYSICAL"]


def _data(batch: str = "challenge_full"):
    from src.correlation.hybrid_fusion import HybridModel
    inc = pd.read_parquet(Path("data/processed") / batch / "incidents.parquet")
    inc = inc[inc.y_class.isin(CLASSES)]                       # keep only labelled (triggered) windows
    feats = HybridModel.load(f"models/{batch}/hybrid_model.joblib").features
    tr = inc[inc.split == "train"]
    te = inc[inc.split == "test"]
    return feats, tr[feats].to_numpy(float), tr.y_class.to_numpy(), te[feats].to_numpy(float), te.y_class.to_numpy()


def _scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)), 3)}


def run_nn_baseline(batch: str = "challenge_full", seed: int = 7) -> dict:
    from lightgbm import LGBMClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    RESULTS.mkdir(parents=True, exist_ok=True)
    feats, Xtr, ytr, Xte, yte = _data(batch)

    # Neural network: a standard MLP. MLPs need scaled inputs and tolerate NaNs poorly, so scale and fill.
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3, max_iter=1000,
                      early_stopping=True, n_iter_no_change=20, random_state=seed))
    mlp.fit(np.nan_to_num(Xtr), ytr)
    mlp_scores = _scores(yte, mlp.predict(np.nan_to_num(Xte)))

    # Gradient boosting: a plain LightGBM on the same features (the family TEG-COR uses).
    gbm = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1)
    gbm.fit(Xtr, ytr)
    gbm_scores = _scores(yte, gbm.predict(Xte))

    summary = {"batch": batch, "n_train": len(ytr), "n_test": len(yte), "n_features": len(feats),
               "neural_network_mlp": mlp_scores, "gradient_boosting_lightgbm": gbm_scores,
               "full_teg_cor_macro_f1": 0.933,
               "note": "Model-vs-model on identical features and split; the full TEG-COR number adds rules, a "
                       "calibrated stacker and abstention on top of LightGBM."}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
