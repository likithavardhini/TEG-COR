"""Deterministic engineering rules f_k in [0, 1] and class scores S_R,c (spec Section 7.4).

Rules read only the detector/graph features of a window. The weights are fixed engineering values from
config/model_config.yaml; they are not fitted to labels, so S_R can be used as a feature without leakage.
"""
import numpy as np

CLASSES = ("BENIGN", "PHYSICAL_FAULT", "CYBER_ATTACK", "MIXED_CYBER_PHYSICAL")


def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def rule_indicators(f: dict) -> dict[str, float]:
    unauth = float(f["ctrl_unauth_count"] > 0)
    protection = float(f["ctrl_protection_count"] > 0)
    supply_loss = float(f["phys_deenergized_count"] > 0)
    unexplained_switch = float(f["ctrl_state_change_without_command"] > 0)
    steps = float(f["phys_voltage_step_count"] > 0)
    sag = float(f["phys_sag_before_outage_count"] > 0)
    residual = _ramp(f["phys_residual_event_count"], 0, 3)      # persistent bad data, not one noisy sample
    loss = _ramp(f["cyber_D_max"], 0.4, 0.8)                    # above ordinary congestion
    replay = float(f["cyber_R_max"] > 0.2 or f["cyber_Q_max"] > 0.1)
    latency = _ramp(f["cyber_L_max"], 0.2, 0.5)
    physical_incident = max(protection, supply_loss, unexplained_switch)
    attack_signature = max(unauth, replay, residual, loss)
    return {
        "quiet": (1 - attack_signature) * (1 - physical_incident) * (1 - steps) * (1 - latency),
        "load_or_switching": steps * (1 - attack_signature) * (1 - physical_incident),
        "congestion": max(latency, _ramp(f["cyber_D_max"], 0.1, 0.4)) * (1 - attack_signature) * (1 - physical_incident),
        "protection_clean": protection * sag * (1 - attack_signature),
        "forged_trip": protection * (1 - sag) * (1 - attack_signature),
        "supply_loss_clean": supply_loss * (1 - attack_signature),
        "fdi": residual * (1 - replay) * (1 - loss) * (1 - unauth) * (1 - physical_incident),
        "unauthorized_control": unauth * (1 - max(replay, residual)),
        "dos": loss * (1 - physical_incident) * (1 - unauth),
        "replay": replay * (1 - unauth) * (1 - physical_incident),
        "masked_control": unauth * max(replay, residual),
        "fault_with_comm_loss": physical_incident * loss * (1 - unauth),
    }


def rule_scores(indicators: dict[str, float], weights: dict) -> dict[str, float]:
    """S_R,c per class and S_R = max over the non-benign classes."""
    s = {c: float(np.clip(sum(a * indicators[k] for k, a in weights[c].items()), 0, 1)) for c in CLASSES}
    out = {f"S_R_{c}": v for c, v in s.items()}
    out["S_R"] = max(v for c, v in s.items() if c != "BENIGN")
    return out
