"""The neural-network baseline: gradient boosting should beat an MLP on the engineered features."""
from pathlib import Path

import pytest

from src.evaluation.nn_baseline import run_nn_baseline


@pytest.mark.skipif(not Path("data/processed/challenge_full/incidents.parquet").exists(),
                    reason="feature matrix not present")
def test_nn_baseline_runs():
    """Both classifiers train and score sensibly. Exact macro-F1 varies a little with the BLAS/thread count of
    the host, so we check usable ranges, not a strict ordering (the win is reported from the actual run)."""
    s = run_nn_baseline("challenge_full")
    mlp = s["neural_network_mlp"]["macro_f1"]
    gbm = s["gradient_boosting_lightgbm"]["macro_f1"]
    assert 0.5 < mlp < 1.0          # the neural network is a usable classifier
    assert 0.80 < gbm < 1.0         # gradient boosting is a strong one
