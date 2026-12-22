"""Hybrid fusion: LightGBM p_M + rule scores S_R + graph score S_G -> calibrated probabilities (spec 7.4, 11).

Binary detector:  P_incident = sigma((b0 + b1 logit p_M + b2 logit S_R + b3 logit S_G) / T_b)
Attribution:      softmax((B0 + B [logit p_M,c x4, logit S_R,c x4, logit S_G]) / T_m)
The stackers are fitted on out-of-fold p_M, the temperatures on the validation split.
"""
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.correlation.rule_engine import CLASSES
from src.training.calibration import fit_temperature, softmax
from src.training.train_lightgbm import aligned_proba, tune_and_fit

ATTACKS = ("NONE", "FDI", "DOS", "REPLAY", "CONTROL_INJECTION", "MULTI_ATTACK")
BINARY_INPUTS = ("p_M", "S_R", "S_G")
MULTI_INPUTS = tuple(f"p_M_{c}" for c in CLASSES) + tuple(f"S_R_{c}" for c in CLASSES) + ("S_G",)


def logit(p, eps: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


@dataclass
class HybridModel:
    cfg: dict
    features: list[str]
    base: object = None
    attack: object = None
    binary: LogisticRegression = None
    multi: LogisticRegression = None
    scale_b: StandardScaler = None
    scale_m: StandardScaler = None
    T_b: float = 1.0
    T_m: float = 1.0
    report: dict = field(default_factory=dict)

    # ---------- inputs ----------
    def _stack_inputs(self, X: pd.DataFrame, pM: np.ndarray):
        eps = self.cfg["stacker"]["eps_clip"]
        sg = logit(X.graph_S_G, eps)
        Zb = np.c_[logit(1 - pM[:, 0], eps), logit(X.S_R, eps), sg]
        Zm = np.c_[logit(pM, eps), logit(X[[f"S_R_{c}" for c in CLASSES]], eps), sg]
        return Zb, Zm

    def _raw(self, Zb, Zm):
        return self.binary.decision_function(self.scale_b.transform(Zb)), self.multi.decision_function(self.scale_m.transform(Zm))

    # ---------- training ----------
    @classmethod
    def fit(cls, train: pd.DataFrame, val: pd.DataFrame, features: list[str], cfg: dict,
            fit_attack: bool = True) -> "HybridModel":
        m = cls(cfg, features)
        seed = cfg["seed"]
        idx = {c: i for i, c in enumerate(CLASSES)}
        y, yv = train.y_class.map(idx).to_numpy(), val.y_class.map(idx).to_numpy()
        groups = train.campaign_id.to_numpy()
        m.base, oof, rep = tune_and_fit(train[features], y, groups, cfg["lightgbm"], seed, len(CLASSES))
        Zb, Zm = m._stack_inputs(train, oof)
        m.scale_b, m.scale_m = StandardScaler().fit(Zb), StandardScaler().fit(Zm)
        C = cfg["stacker"]["C"]
        m.binary = LogisticRegression(C=C, max_iter=5000).fit(m.scale_b.transform(Zb), (y > 0).astype(int))
        m.multi = LogisticRegression(C=C, max_iter=5000).fit(m.scale_m.transform(Zm), y)
        zb, zm = m._raw(*m._stack_inputs(val, aligned_proba(m.base, val[features], len(CLASSES))))
        m.T_b = fit_temperature(np.c_[np.zeros(len(zb)), zb], (yv > 0).astype(int))
        m.T_m = fit_temperature(zm, yv)
        ya = train.y_attack.map({a: i for i, a in enumerate(ATTACKS)}).to_numpy()
        rep_a = None
        if fit_attack:
            m.attack, _, rep_a = tune_and_fit(train[features], ya, groups, cfg["lightgbm"], seed, len(ATTACKS))
        coef = m.binary.coef_[0] / m.scale_b.scale_
        m.report = {"lightgbm": rep, "attack_lightgbm": rep_a, "T_binary": m.T_b, "T_multi": m.T_m,
                    "binary_coefficients": {"intercept": float(m.binary.intercept_[0] - coef @ m.scale_b.mean_),
                                            **dict(zip(BINARY_INPUTS, map(float, coef)))},
                    "n_train": len(train), "n_validation": len(val)}
        return m

    # ---------- inference ----------
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calibrated P_incident, class probabilities, attack type and operator status for each window."""
        pM = aligned_proba(self.base, X[self.features], len(CLASSES))
        zb, zm = self._raw(*self._stack_inputs(X, pM))
        P = softmax(zm / self.T_m)
        out = pd.DataFrame({f"P_{c}": P[:, i] for i, c in enumerate(CLASSES)}, index=X.index)
        out["P_incident"] = 1 / (1 + np.exp(-zb / self.T_b))
        out["p_M_incident"] = 1 - pM[:, 0]
        for i, c in enumerate(CLASSES):
            out[f"p_M_{c}"] = pM[:, i]
        out["pred_class"] = np.array(CLASSES)[P.argmax(axis=1)]
        if self.attack is None:
            out["pred_attack"] = "NONE"
        else:
            pa = aligned_proba(self.attack, X[self.features], len(ATTACKS))
            out["pred_attack"] = np.array(ATTACKS)[pa.argmax(axis=1)]
        a = self.cfg["abstain"]
        entropy = -(P * np.log(np.clip(P, 1e-12, 1))).sum(axis=1) / np.log(len(CLASSES))
        unsure = (P.max(axis=1) < a["min_top_probability"]) | (entropy > a["max_normalized_entropy"])
        out["confidence"] = P.max(axis=1)
        out["status"] = np.where(unsure, "UNCERTAIN", np.where(out.pred_class == "BENIGN", "NO_INCIDENT", "CONFIRMED_ALERT"))
        return out

    # ---------- explanation (spec Section 11.1) ----------
    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Exact TreeSHAP of p_M's raw class scores: (rows, features, classes) and the base values."""
        import shap
        ex = shap.TreeExplainer(self.base)
        v = ex.shap_values(X[self.features])
        v = np.stack(v, axis=-1) if isinstance(v, list) else np.asarray(v)
        return v, np.asarray(ex.expected_value)

    def stacker_contributions(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Log-odds contributions relative to the training average: binary (rows, 3), multi (rows, classes, 9)."""
        Zb, Zm = self._stack_inputs(X, aligned_proba(self.base, X[self.features], len(CLASSES)))
        return (self.scale_b.transform(Zb) * self.binary.coef_[0] / self.T_b,
                self.scale_m.transform(Zm)[:, None, :] * self.multi.coef_[None] / self.T_m)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "HybridModel":
        return joblib.load(path)            # pickle-based: only load model files this project wrote
