"""Requested control commands received by the physical environment."""

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Action:
    requested: Mapping[str, float] = field(default_factory=dict)
