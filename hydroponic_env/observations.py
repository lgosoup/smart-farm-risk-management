"""Sensor observations and one decision interval result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Observation:
    values: Mapping[str, float]
    valid_mask: Mapping[str, bool]
    age_seconds: Mapping[str, float]
    uncertainty: Mapping[str, float]
    source: Mapping[str, str]

    def as_dict(self) -> dict[str, float]:
        """Flatten values for existing controller APIs; quality remains available."""
        return dict(self.values)


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    terminated: bool
    truncated: bool
    info: Mapping[str, object]
