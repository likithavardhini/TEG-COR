"""LightGBM base classifier p_M with grouped 5-fold CV (spec Section 11, step 6)."""
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold


def make_model(params: dict, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(objective="multiclass", random_state=seed, deterministic=True, force_row_wise=True,
                              n_jobs=4, verbose=-1, **params)


def aligned_proba(model, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    """predict_proba with one column per class index, even if a fold lacked a class."""
    out = np.zeros((len(X), n_classes))
    p = model.predict_proba(X)
    out[:, model.classes_.astype(int)] = p if p.shape[1] == len(model.classes_) else np.c_[1 - p, p]
    return out


def oof_proba(X, y, groups, params, folds, seed, n_classes) -> np.ndarray:
    """Every row is predicted by a model that never saw its campaign."""
    oof = np.zeros((len(X), n_classes))
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups):
        oof[te] = aligned_proba(make_model(params, seed).fit(X.iloc[tr], y[tr]), X.iloc[te], n_classes)
    return oof


def tune_and_fit(X, y, groups, cfg: dict, seed: int, n_classes: int):
    """Grid search on OOF log loss. Returns (model fitted on all training rows, OOF probabilities, report)."""
    grid, best = cfg["grid"], None
    trials = []
    for values in product(*grid.values()):
        params = {**cfg["fixed"], **dict(zip(grid, values))}
        oof = oof_proba(X, y, groups, params, cfg["folds"], seed, n_classes)
        loss = float(log_loss(y, np.clip(oof, 1e-9, 1), labels=list(range(n_classes))))
        trials.append({**dict(zip(grid, values)), "oof_log_loss": loss})
        if best is None or loss < best[0]:
            best = (loss, params, oof)
    loss, params, oof = best
    return make_model(params, seed).fit(X, y), oof, {"params": params, "oof_log_loss": loss, "trials": trials}
