"""Timestamped, reproducible weather/grid timelines and exogenous events."""

from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from netzero.grid import GridProfile
from netzero.simulator import Climate

from .config import GridPoint, WeatherPoint


@dataclass(frozen=True)
class ForecastRecord:
    issued_at_step: int
    valid_at_step: int
    issued_at: str
    valid_time: str
    weather: WeatherPoint
    grid: Optional[GridPoint] = None


@dataclass(frozen=True)
class ScenarioEvent:
    step: int
    kind: str
    target: str = ""
    value: float = 0.0
    duration_steps: int = 1

    def __post_init__(self) -> None:
        if self.step < 0 or self.duration_steps <= 0:
            raise ValueError("scenario event step and duration are invalid")
        if self.kind not in {
            "grid_outage", "water_restriction", "degrade_device", "remove_device",
            "sensor_dropout", "sensor_stuck", "sensor_drift", "sensor_spike",
        }:
            raise ValueError(f"unsupported scenario event kind: {self.kind}")

    def active_at(self, step: int) -> bool:
        return self.step <= step < self.step + self.duration_steps


@dataclass(frozen=True)
class WeatherGridScenario:
    scenario_id: str
    site_id: str
    season: str
    weather: tuple[WeatherPoint, ...]
    grid: tuple[GridPoint, ...] = ()
    forecasts: tuple[ForecastRecord, ...] = ()
    events: tuple[ScenarioEvent, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.weather:
            raise ValueError("scenario must include a weather trajectory")
        if self.grid and len(self.grid) != len(self.weather):
            raise ValueError("weather and grid timelines must have equal lengths")

    def weather_at(self, step: int) -> WeatherPoint:
        if not 0 <= step < len(self.weather):
            raise IndexError(f"weather timeline has no step {step}")
        return self.weather[step]

    def grid_at(self, step: int) -> Optional[GridPoint]:
        if not self.grid:
            return None
        if not 0 <= step < len(self.grid):
            raise IndexError(f"grid timeline has no step {step}")
        return self.grid[step]

    def events_at(self, step: int) -> tuple[ScenarioEvent, ...]:
        return tuple(event for event in self.events if event.active_at(step))

    @cached_property
    def _forecasts_by_issue(self) -> dict:
        index: dict = {}
        for record in self.forecasts:
            index.setdefault(record.issued_at_step, []).append(record)
        return {step: tuple(rows) for step, rows in index.items()}

    def forecasts_issued_at(self, step: int) -> tuple[ForecastRecord, ...]:
        """Records issued exactly at this step, in their original order (indexed once)."""
        return self._forecasts_by_issue.get(step, ())

    def forecasts_available(self, current_step: int) -> tuple[ForecastRecord, ...]:
        """Only return forecasts already issued by the current decision step."""
        return tuple(record for record in self.forecasts if record.issued_at_step <= current_step)


def build_climate_scenario(
    climate: Optional[Climate],
    *,
    grid: Optional[GridProfile] = None,
    days: int = 1,
    decision_interval_minutes: int = 15,
    solar_peak_w_m2: float = 800.0,
    site_id: str = "unspecified",
    season: str = "unspecified",
    events: Sequence[ScenarioEvent] = (),
    start: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc),
    hourly_weather: Optional[Sequence[WeatherPoint]] = None,
    forecast_lead_steps: int = 4,
    forecast_horizon_steps: int = 32,
) -> WeatherGridScenario:
    """Build correlated weather from one climate trace; no featurewise sampling."""
    if decision_interval_minutes <= 0 or 60 % decision_interval_minutes:
        raise ValueError("decision interval must divide one hour for climate-profile adaptation")
    steps_per_hour = 60 // decision_interval_minutes
    if climate is None and hourly_weather is None:
        raise ValueError("a climate or hourly weather is required")
    if days <= 0 or solar_peak_w_m2 < 0 or forecast_lead_steps < 0 or forecast_horizon_steps < forecast_lead_steps:
        raise ValueError("scenario length, solar peak, or forecast lead is invalid")
    total_steps = days * 24 * steps_per_hour
    if hourly_weather is not None:
        if len(hourly_weather) != 24 * days:
            raise ValueError("weather window must contain complete days")
        start = datetime.fromisoformat(hourly_weather[0].timestamp)
    weather = []
    grid_points = []
    for step in range(total_steps):
        elapsed_minutes = step * decision_interval_minutes
        hour = elapsed_minutes // 60
        stamp = start + timedelta(minutes=elapsed_minutes)
        if hourly_weather is not None:
            weather.append(replace(hourly_weather[hour], timestamp=stamp.isoformat()))
        else:
            weather.append(WeatherPoint(
                outdoor_temperature_c=climate.outdoor_temp(hour),
                relative_humidity_pct=min(100.0, max(0.0, climate.humidity(hour))),
                solar_w_m2=solar_peak_w_m2 * climate.sun(hour),
                timestamp=stamp.isoformat(),
            ))
        if grid is not None:
            hour_of_day = hour % 24
            grid_points.append(GridPoint(
                timestamp=stamp.isoformat(),
                tariff_per_kwh=grid.price_at(hour_of_day),
                carbon_kg_per_kwh=grid.ef(hour_of_day),
            ))
    forecasts = []
    # Historical observations are not forecasts. Controller views persist the current reading.
    for issued_at in range(total_steps if hourly_weather is None else 0):
        first_valid = min(total_steps - 1, issued_at + forecast_lead_steps)
        last_valid = min(total_steps - 1, issued_at + forecast_horizon_steps)
        for valid_at in range(first_valid, last_valid + 1):
            forecast_grid = grid_points[valid_at] if grid_points else None
            forecasts.append(ForecastRecord(
                issued_at_step=issued_at,
                valid_at_step=valid_at,
                issued_at=weather[issued_at].timestamp or f"step-{issued_at}",
                valid_time=weather[valid_at].timestamp or f"step-{valid_at}",
                weather=weather[valid_at],
                grid=forecast_grid,
            ))
    return WeatherGridScenario(
        scenario_id=f"{season if hourly_weather is not None else climate.climate_id}:{season}:{days}d",
        site_id=site_id,
        season=season,
        weather=tuple(weather),
        grid=tuple(grid_points),
        forecasts=tuple(forecasts),
        events=tuple(sorted(events, key=lambda event: event.step)),
        notes="NASA POWER hourly, persistence forecasts" if hourly_weather is not None else "Weather variables are sampled together from the same climate trajectory; forecast records are perfect-profile references, not forecast-error calibrated.",
    )
