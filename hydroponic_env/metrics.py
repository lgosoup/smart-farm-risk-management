"""Small subsystem metrics for environment traces."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence


def time_in_band_percentage(values: Iterable[float], lower: float, upper: float) -> float:
    rows = list(values)
    if not rows:
        return 0.0
    return 100.0 * sum(lower <= float(value) <= upper for value in rows) / len(rows)


def max_absolute_residual(diagnostics: Iterable[Mapping[str, object]], key: str) -> float:
    vals = [abs(float(row[key])) for row in diagnostics if key in row]
    return max(vals, default=0.0)


def summarize_samples(values: Sequence[float]) -> dict[str, float | int | None]:
    """Descriptive statistics with a normal-approximation 95% CI for the mean."""
    rows = sorted(float(value) for value in values)
    if not rows:
        return {"n": 0, "mean": None, "median": None, "sd": None,
                "p05": None, "p95": None, "cvar05": None, "cvar95": None,
                "ci95_low": None, "ci95_high": None}

    def percentile(p: float) -> float:
        if len(rows) == 1:
            return rows[0]
        pos = p * (len(rows) - 1)
        low = int(math.floor(pos))
        high = int(math.ceil(pos))
        return rows[low] + (rows[high] - rows[low]) * (pos - low)

    mean = statistics.fmean(rows)
    sd = statistics.stdev(rows) if len(rows) > 1 else 0.0
    half = 1.96 * sd / math.sqrt(len(rows))
    p05 = percentile(0.05)
    p95 = percentile(0.95)
    return {
        "n": len(rows), "mean": mean, "median": statistics.median(rows), "sd": sd,
        "p05": p05, "p95": p95,
        "cvar05": statistics.fmean(value for value in rows if value <= p05),
        "cvar95": statistics.fmean(value for value in rows if value >= p95),
        "ci95_low": mean - half, "ci95_high": mean + half,
    }


def paired_seed_differences(
    baseline: Sequence[Mapping[str, object]],
    candidate: Sequence[Mapping[str, object]],
    metric: str,
) -> dict[int, float]:
    """Return candidate-minus-baseline differences for matching seeds only.
    A seed that appears twice on one side is refused (one would silently replace the other)."""
    for side in (baseline, candidate):
        seeds = [int(row["seed"]) for row in side]
        if len(seeds) != len(set(seeds)):
            raise ValueError("duplicate seed in a paired comparison")
    base_by_seed = {int(row["seed"]): float(row[metric]) for row in baseline if row.get(metric) is not None}
    out = {}
    for row in candidate:
        seed = int(row["seed"])
        if seed in base_by_seed and row.get(metric) is not None:
            out[seed] = float(row[metric]) - base_by_seed[seed]
    return out
