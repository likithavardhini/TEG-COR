"""Temperature scaling: one parameter fitted on the validation split, so it cannot change the ranking."""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T >= 1 minimising the NLL of softmax(logits / T); y holds class indices. Binary: logits = [0, z].

    T < 1 (sharpening) is not allowed: on a validation split with almost no errors the likelihood always
    rewards more extreme probabilities, so the fit would run to its bound and overstate confidence.
    """
    def nll(log_t):
        p = softmax(logits / np.exp(log_t))
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))
    return float(np.exp(minimize_scalar(nll, bounds=(0.0, np.log(10)), method="bounded").x))
