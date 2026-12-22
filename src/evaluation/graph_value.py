"""Does the event graph help? Paired comparison of the same pipeline with and without graph inputs.

Both variants keep the cyber, control, physical and rule features and use the same folds, seeds and
hyperparameters, so the only difference is the graph. Development data (train + validation) only.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

from src.correlation.rule_engine import CLASSES
from src.training.feature_builder import feature_columns
from src.training.train_lightgbm import oof_proba


def variants(table: pd.DataFrame) -> dict[str, list[str]]:
    full = feature_columns(table)
    # ctrl_unexplained_bus_count counts no_command_issued nodes, which only the graph creates.
    graph = {c for c in full if c.startswith("graph_")} | {"ctrl_unexplained_bus_count"}
    return {"with_graph": full, "without_graph": [c for c in full if c not in graph]}


def compare(dev: pd.DataFrame, params: dict, folds: int, seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seed scores, and per-window mean probability of the true class for each variant."""
    y = dev.y_class.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    rows, p_true = [], {}
    for name, cols in variants(dev).items():
        total = np.zeros(len(dev))
        for s in seeds:
            p = oof_proba(dev[cols], y, dev.campaign_id.to_numpy(), params, folds, s, len(CLASSES))
            total += p[np.arange(len(y)), y]
            rows.append({"variant": name, "seed": s, "errors": int((p.argmax(1) != y).sum()),
                         "macro_f1": f1_score(y, p.argmax(1), average="macro"),
                         "log_loss": log_loss(y, np.clip(p, 1e-9, 1), labels=range(len(CLASSES)))})
        p_true[name] = total / len(seeds)
    return pd.DataFrame(rows), pd.DataFrame(p_true, index=dev.index)


def paired_bootstrap(p_true: pd.DataFrame, runs: np.ndarray, samples: int, seed: int) -> dict:
    """Mean log-loss saving from the graph (positive = graph helps), resampling whole runs."""
    gain = np.log(p_true.with_graph.clip(1e-9)) - np.log(p_true.without_graph.clip(1e-9))
    g = gain.groupby(runs).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (samples, len(g)))
    boot = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return {"log_loss_saving": float(gain.mean()), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}
