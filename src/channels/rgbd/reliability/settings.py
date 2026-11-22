"""Typed objective, guardrail, and tolerance settings.

Defaults match the preregistered closed-route experiment. A zero-weight
objective is rejected instead of silently falling back to those defaults.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectiveSettings:
    """Weights and scales for the development objective."""

    position_weight: float = 0.50
    orientation_weight: float = 0.25
    terminal_weight: float = 0.25
    position_scale_m: float = 0.005
    orientation_scale_deg: float = 0.1
    terminal_scale_m: float = 0.005
    failure_penalty: float = 20.0

    def validate(self) -> None:
        scales = (
            self.position_scale_m,
            self.orientation_scale_deg,
            self.terminal_scale_m,
        )
        if any(scale <= 0 or scale != scale for scale in scales):
            raise ValueError("objective scales must be positive")
        if self.failure_penalty != self.failure_penalty:
            raise ValueError("failure penalty must be finite")
        weights = (self.position_weight, self.orientation_weight, self.terminal_weight)
        if any(weight != weight for weight in weights):
            raise ValueError("objective weights must be finite")
        if all(weight == 0 for weight in weights):
            raise ValueError("objective weights cannot all be zero")

    def value(
        self,
        position_rmse_m: float | None,
        orientation_rms_deg: float | None,
        terminal_position_m: float | None,
        complete: bool,
    ) -> float:
        self.validate()
        if (
            not complete
            or position_rmse_m is None
            or orientation_rms_deg is None
            or terminal_position_m is None
            or position_rmse_m != position_rmse_m
            or orientation_rms_deg != orientation_rms_deg
            or terminal_position_m != terminal_position_m
        ):
            return self.failure_penalty
        return (
            self.position_weight * position_rmse_m / self.position_scale_m
            + self.orientation_weight * orientation_rms_deg / self.orientation_scale_deg
            + self.terminal_weight * terminal_position_m / self.terminal_scale_m
        )


@dataclass(frozen=True)
class GuardrailSettings:
    """No-wind allowances relative to the paired unfiltered case."""

    position_extra_m: float = 0.0005
    orientation_extra_deg: float = 0.02

    def validate(self) -> None:
        if self.position_extra_m < 0 or self.orientation_extra_deg < 0:
            raise ValueError("guardrail allowances must be >= 0")


@dataclass(frozen=True)
class EngineeringTolerances:
    """Synthetic path and endpoint limits. They are not a real-world claim."""

    position_rmse_m: float = 0.005
    orientation_rms_deg: float = 0.1
    terminal_position_m: float = 0.005
    terminal_orientation_deg: float = 0.1

    def validate(self) -> None:
        values = (
            self.position_rmse_m,
            self.orientation_rms_deg,
            self.terminal_position_m,
            self.terminal_orientation_deg,
        )
        if any(value <= 0 or value != value for value in values):
            raise ValueError("engineering tolerances must be positive")


DEFAULT_OBJECTIVE = ObjectiveSettings()
DEFAULT_GUARDRAILS = GuardrailSettings()
DEFAULT_TOLERANCES = EngineeringTolerances()


def _required_number(document: dict[str, object], name: str) -> float:
    value = document[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def objective_from_document(
    document: dict[str, object], failure_penalty: float
) -> ObjectiveSettings:
    settings = ObjectiveSettings(
        position_weight=_required_number(document, "position_weight"),
        orientation_weight=_required_number(document, "orientation_weight"),
        terminal_weight=_required_number(document, "terminal_weight"),
        position_scale_m=_required_number(document, "position_scale_m"),
        orientation_scale_deg=_required_number(document, "orientation_scale_deg"),
        terminal_scale_m=_required_number(document, "terminal_scale_m"),
        failure_penalty=failure_penalty,
    )
    settings.validate()
    return settings


def guardrails_from_document(document: dict[str, object]) -> GuardrailSettings:
    settings = GuardrailSettings(
        position_extra_m=_required_number(document, "position_extra_m"),
        orientation_extra_deg=_required_number(document, "orientation_extra_deg"),
    )
    settings.validate()
    return settings


def tolerances_from_document(document: dict[str, object]) -> EngineeringTolerances:
    settings = EngineeringTolerances(
        position_rmse_m=_required_number(document, "position_rmse_m"),
        orientation_rms_deg=_required_number(document, "orientation_rms_deg"),
        terminal_position_m=_required_number(document, "terminal_position_m"),
        terminal_orientation_deg=_required_number(document, "terminal_orientation_deg"),
    )
    settings.validate()
    return settings
