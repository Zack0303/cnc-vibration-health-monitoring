"""Standardized JSON alert contract for upstream industrial maintenance AI agents."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ConformalDecision(StrEnum):
    """Tri-state decision produced by Class-Conditional Split Conformal Prediction."""

    GOOD = "GOOD"
    BAD = "BAD"
    ABSTAIN = "ABSTAIN"


class AlertSeverity(StrEnum):
    """Operational alert routing severity."""

    INFO = "INFO"
    REVIEW = "REVIEW"
    CRITICAL = "CRITICAL"


class FeatureDriver(BaseModel):
    """Single physical feature contribution from TreeSHAP."""

    model_config = ConfigDict(frozen=True)

    feature: str
    axis: str = Field(description="x | y | z | coupling")
    domain: str = Field(description="time | frequency | coupling")
    band_hz: str | None = Field(default=None, description="e.g. '200-300 Hz' if spectral")
    feature_value: float
    shap_value: float = Field(description="Signed log-odds contribution (+ pushes toward BAD)")


class MaintenanceAlertPayload(BaseModel):
    """Machine-readable diagnostic alert payload for industrial-maintenance-ai-assistant."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    sample_id: str
    machine_id: str
    operation_id: str
    timeframe: str
    model_name: str
    anomaly_score: float = Field(ge=0.0, le=1.0)
    conformal_alpha: float = Field(gt=0.0, lt=1.0)
    p_value_good: float = Field(ge=0.0, le=1.0)
    p_value_bad: float = Field(ge=0.0, le=1.0)
    conformal_decision: ConformalDecision
    severity: AlertSeverity
    requires_human_review: bool
    dominant_axis: str
    dominant_frequency_band_hz: str | None = None
    top_drivers: list[FeatureDriver]
    recommended_action: str


def route_severity_and_action(
    decision: ConformalDecision,
    dominant_axis: str,
    dominant_band: str | None,
) -> tuple[AlertSeverity, bool, str]:
    """Map conformal decision + physical attribution to operational routing guidance."""
    band_hint = f" in {dominant_band}" if dominant_band else ""
    if decision is ConformalDecision.BAD:
        return (
            AlertSeverity.CRITICAL,
            False,
            f"Inspect spindle/tooling along {dominant_axis.upper()}-axis{band_hint}; "
            "dispatch maintenance agent for SOP & work-order lookup.",
        )
    if decision is ConformalDecision.ABSTAIN:
        return (
            AlertSeverity.REVIEW,
            True,
            f"Low conformal confidence (possible shift near {dominant_axis.upper()}-axis"
            f"{band_hint}); route to technician review before stoppage.",
        )
    return (
        AlertSeverity.INFO,
        False,
        "Operating within calibrated healthy envelope; continue nominal monitoring.",
    )
