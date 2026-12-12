"""Compatibility helpers for the current netzero controller API."""

from __future__ import annotations

from typing import Dict, Optional

from netzero.facility import Facility

from .config import EnvironmentConfig, WeatherPoint, config_from_netzero_facility, netzero_facility_for_interval
from .environment import HydroponicEnvironment
from .observations import Observation


class NetZeroAdapter:
    """Build an environment and matching 15-minute facility for a legacy controller."""

    def __init__(
        self,
        facility: Facility,
        *,
        decision_interval_minutes: int = 15,
        physics_step_minutes: int = 5,
        environment_config: Optional[EnvironmentConfig] = None,
    ):
        self.facility = netzero_facility_for_interval(facility, decision_interval_minutes)
        self.config = environment_config or config_from_netzero_facility(
                facility,
                decision_interval_minutes=decision_interval_minutes,
                physics_step_minutes=physics_step_minutes,
            )
        if self.config.facility_id != facility.facility_id:
            raise ValueError("environment config facility id does not match adapted facility")
        self.environment = HydroponicEnvironment(self.config)
        self.last_observation: Observation | None = None

    def reset(self, seed: int = 0, *, weather: Optional[WeatherPoint] = None) -> Dict[str, float]:
        observation, _ = self.environment.reset(seed=seed, weather=weather)
        self.last_observation = observation
        return observation.as_dict()

    def step(self, control: Dict[str, float], **kwargs):
        result = self.environment.step(control, **kwargs)
        self.last_observation = result.observation
        return result
