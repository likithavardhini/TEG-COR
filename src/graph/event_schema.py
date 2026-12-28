"""Canonical event record (spec Section 8.4) as a Pydantic v2 model."""
import math
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.topology.asset_mapping import branch_to_pp, bus_to_pp

SCHEMA_VERSION = "1.0.0"
FORBIDDEN_PROVENANCE_KEYS = {"attack_active", "attack_type", "target_bus", "applied_delta", "scenario_label",
                             "campaign_truth", "incident_class", "event_role", "ground_truth"}


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str
    event_time: float
    arrival_time: float
    layer: Literal["cyber", "control", "physical"]
    event_type: str
    asset_id: str
    bus_id: Optional[str] = None
    branch_id: Optional[str] = None
    observed_value: Optional[float] = None
    expected_value: Optional[float] = None
    anomaly_score: float
    confidence: float = Field(ge=0.0, le=1.0)
    clock_uncertainty: float = Field(ge=0.0)
    provenance: dict

    @field_validator("bus_id")
    @classmethod
    def _bus(cls, v):
        if v is not None:
            bus_to_pp(v)                 # raises for a bus_id outside the active feeder's range
        return v

    @field_validator("branch_id")
    @classmethod
    def _branch(cls, v):
        if v is not None:
            branch_to_pp(v)
        return v

    @field_validator("asset_id")
    @classmethod
    def _asset(cls, v):
        if not re.fullmatch(r"(IED-\d+|RTU-\d+|SCADA-MASTER)", v):
            raise ValueError(f"unknown asset_id {v!r}")
        return v

    @field_validator("observed_value", "expected_value", "anomaly_score")
    @classmethod
    def _finite(cls, v):
        if v is not None and not math.isfinite(v):
            raise ValueError("value must be finite")
        return v

    @field_validator("provenance")
    @classmethod
    def _no_truth(cls, v):
        leaked = FORBIDDEN_PROVENANCE_KEYS & set(v)
        if leaked:
            raise ValueError(f"provenance contains ground-truth fields: {sorted(leaked)}")
        if "module" not in v or "schema_version" not in v:
            raise ValueError("provenance needs module and schema_version")
        return v

    @model_validator(mode="after")
    def _times(self):
        if self.arrival_time < self.event_time:
            raise ValueError("arrival_time must be >= event_time")
        return self
