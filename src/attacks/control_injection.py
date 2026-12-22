"""Unauthorized control (CONTROL_INJECTION): an unauthenticated breaker command (spec Section 5).

The command is expanded by src.simulation.disturbance.build_timeline into an OT command record
(authenticated=False) and, unless the breaker fails to operate, a real breaker state change.
"""
from src.topology.asset_mapping import branch_to_pp


def validate_control_injection(action: dict) -> None:
    branch_to_pp(action["target_branch"])
    if action["action"] not in ("open", "close"):
        raise ValueError("CONTROL_INJECTION action must be open or close")
    if float(action["time"]) < 0:
        raise ValueError("CONTROL_INJECTION time must be non-negative")
