"""NASA POWER hourly RE, local calendar 2023. Hourly Wh/m² equals mean W/m²."""

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from hydroponic_env.config import WeatherPoint

SITES = {"jeju": (33.50, 126.53, 9), "danang": (16.05, 108.20, 7)}
# the weather is 2023; the latest published factor for Vietnam is 2024
GRIDS = {"jeju": "kr_annual_2023", "danang": "vn_annual_2024"}


def consecutive_days(rows, month, days):
    """`days` whole days from the first hour of `month`, running on into the next months."""
    first = next(i for i, row in enumerate(rows) if int(row.timestamp[5:7]) == month)
    out = rows[first:first + 24 * days]
    if days < 1 or len(out) < 24 * days:
        raise ValueError(f"the weather holds {len(out) // 24} days from month {month}, not {days}")
    return out

FIELDS = ("T2M", "RH2M", "ALLSKY_SFC_SW_DWN", "WS2M")


def load_power(site, directory=Path("netzero/results")):
    lat, lon, offset = SITES[site]
    path = Path(directory) / f"{site}.json"
    if not path.exists():
        response = requests.get(
            "https://power.larc.nasa.gov/api/temporal/hourly/point",
            params={
                "parameters": ",".join(FIELDS),
                "community": "RE",
                "longitude": lon,
                "latitude": lat,
                "start": 20221231,
                "end": 20231231,
                "format": "JSON",
                "time-standard": "UTC",
            },
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        rows = parse_power(data, offset)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        return rows
    return parse_power(json.loads(path.read_bytes()), offset)


def parse_power(data, offset):
    header = data["header"]
    if (
        header["time_standard"] != "UTC"
        or data["parameters"][FIELDS[2]]["units"] != "Wh/m^2"
    ):
        raise ValueError("Expected UTC and hourly Wh/m^2")
    values = data["properties"]["parameter"]
    start = datetime(2023, 1, 1, tzinfo=timezone(timedelta(hours=offset)))
    rows = []
    for hour in range(8760):
        local = start + timedelta(hours=hour)
        key = local.astimezone(timezone.utc).strftime("%Y%m%d%H")
        row = [values[field].get(key) for field in FIELDS]
        if any(
            x is None or not math.isfinite(x) or x == header["fill_value"] for x in row
        ):
            raise ValueError(f"missing NASA POWER data at {key} UTC")
        rows.append(WeatherPoint(*row, timestamp=local.isoformat()))
    return rows
