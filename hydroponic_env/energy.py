"""Per-substep PV, battery, grid, emissions, and cost accounting."""

from __future__ import annotations

from .config import EnergyConfig, GridPoint, WeatherPoint


def unit_pv_w(weather: WeatherPoint, energy: EnergyConfig) -> float:
    """AC watts per kWp, NOCT 45 C, 14% loss and 96% inverter."""
    cell = weather.outdoor_temperature_c + (45 - 20) * weather.solar_w_m2 / 800
    factor = 1 + energy.pv_temperature_coefficient_per_c * (
        cell - energy.pv_reference_temperature_c
    )
    return weather.solar_w_m2 * max(0.0, factor) * 0.86 * 0.96


def size_supply(
    load_kwh: float, hourly_weather, essential_w: float, reserve_hours=1.0
) -> EnergyConfig:
    """Match 60% of baseline demand over the same weather window."""
    base = EnergyConfig()
    yield_kwh = sum(unit_pv_w(w, base) for w in hourly_weather) / 1000
    if yield_kwh <= 0 or load_kwh < 0 or essential_w < 0 or reserve_hours < 0:
        raise ValueError("invalid supply sizing inputs")
    capacity = 4000 * load_kwh / len(hourly_weather) + essential_w * reserve_hours
    return EnergyConfig(
        pv_kwp=0.6 * load_kwh / yield_kwh,
        battery_capacity_wh=capacity,
        battery_initial_soc=0.1,
        battery_max_charge_w=0.4 * capacity,
        battery_max_discharge_w=0.4 * capacity,
    )


def dispatch_power(
    *,
    load_w: float,
    weather: WeatherPoint,
    air_temperature_c: float,
    duration_seconds: float,
    energy: EnergyConfig,
    grid: GridPoint | None,
    battery_soc: float,
    battery_charge_request_w: float = 0.0,
    battery_discharge_request_w: float = 0.0,
) -> dict[str, float]:
    if battery_charge_request_w > 0 and battery_discharge_request_w > 0:
        raise ValueError("battery cannot charge and discharge simultaneously")
    dt_h = duration_seconds / 3600.0
    kwp = energy.pv_kwp or energy.pv_area_m2 * energy.pv_efficiency_ref
    pv_w = kwp * unit_pv_w(weather, energy)
    if energy.pv_inverter_limit_w is not None:
        pv_w = min(pv_w, energy.pv_inverter_limit_w)

    soc = battery_soc
    charge_limit = energy.battery_max_charge_w
    discharge_limit = energy.battery_max_discharge_w
    if energy.battery_capacity_wh <= 0:
        charge_limit = discharge_limit = 0.0
    elif dt_h > 0:
        charge_headroom_wh = max(
            0.0, (energy.battery_max_soc - soc) * energy.battery_capacity_wh
        )
        discharge_available_wh = max(
            0.0, (soc - energy.battery_min_soc) * energy.battery_capacity_wh
        )
        charge_limit = min(
            charge_limit, charge_headroom_wh / (energy.battery_charge_efficiency * dt_h)
        )
        discharge_limit = min(
            discharge_limit,
            discharge_available_wh * energy.battery_discharge_efficiency / dt_h,
        )
    deficit = load_w + energy.auxiliary_load_w - pv_w
    rate = 0.4 * energy.battery_capacity_wh
    # Explicit requests cap automatic dispatch for manual controllers.
    charge_w = min(
        max(0.0, -deficit),
        rate,
        charge_limit,
        max(0.0, battery_charge_request_w) or rate,
    )
    discharge_w = min(
        max(0.0, deficit),
        rate,
        discharge_limit,
        max(0.0, battery_discharge_request_w) or rate,
    )

    availability = energy.grid_available_fraction * (
        grid.availability_fraction if grid else 1.0
    )
    if energy.grid_import_limit_w is None:
        import_cap = float("inf") if availability > 0 else 0.0
    else:
        import_cap = energy.grid_import_limit_w * availability
    demand_after_charge_w = deficit - discharge_w + charge_w
    import_w = min(max(0.0, demand_after_charge_w), import_cap)
    unmet_w = max(0.0, demand_after_charge_w - import_w)
    surplus_w = max(0.0, -demand_after_charge_w)
    export_w = min(surplus_w, energy.grid_export_limit_w * availability)
    curtailment_w = max(0.0, surplus_w - export_w)
    pv_self_consumption_w = max(0.0, pv_w - export_w - curtailment_w)
    served_load_w = max(0.0, load_w + energy.auxiliary_load_w - unmet_w)

    if energy.battery_capacity_wh > 0:
        soc += (
            energy.battery_charge_efficiency
            * charge_w
            * dt_h
            / energy.battery_capacity_wh
        )
        soc -= (
            discharge_w
            * dt_h
            / (energy.battery_discharge_efficiency * energy.battery_capacity_wh)
        )
        soc = min(energy.battery_max_soc, max(energy.battery_min_soc, soc))
    import_kwh = import_w * dt_h / 1000.0
    export_kwh = export_w * dt_h / 1000.0
    carbon_kg = import_kwh * (grid.carbon_kg_per_kwh if grid else 0.0)
    cost = import_kwh * (grid.tariff_per_kwh if grid else 0.0)
    residual_w = (
        pv_w
        + import_w
        + discharge_w
        - served_load_w
        - charge_w
        - export_w
        - curtailment_w
    )
    return {
        "pv_w": pv_w,
        "pv_self_consumption_w": pv_self_consumption_w,
        "grid_import_w": import_w,
        "grid_export_w": export_w,
        "battery_charge_w": charge_w,
        "battery_discharge_w": discharge_w,
        "battery_soc": soc,
        "battery_throughput_wh": (charge_w + discharge_w) * dt_h,
        "unmet_load_w": unmet_w,
        "served_load_w": served_load_w,
        "pv_curtailment_w": curtailment_w,
        "grid_import_kwh": import_kwh,
        "grid_export_kwh": export_kwh,
        "carbon_kg": carbon_kg,
        "cost": cost,
        "power_balance_residual_w": residual_w,
    }
