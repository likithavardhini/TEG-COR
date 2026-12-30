"""The neural-network baseline: gradient boosting should beat an MLP on the engineered features."""
from pathlib import Path

import pytest

from src.evaluation.nn_baseline import run_nn_baseline


@pytest.mark.skipif(not Path("data/processed/challenge_full/incidents.parquet").exists(),
                    reason="feature matrix not present")
def test_nn_baseline_gradient_boosting_wins():
    s = run_nn_baseline("challenge_full")
    mlp = s["neural_network_mlp"]["macro_f1"]
    gbm = s["gradient_boosting_lightgbm"]["macro_f1"]
    assert 0.0 < mlp < 1.0 and 0.0 < gbm < 1.0
    assert gbm > mlp                                   # tree ensembles beat MLPs on tabular features
    assert gbm >= 0.90                                 # and match the reported full-system level
