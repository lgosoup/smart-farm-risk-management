"""Canonical English fuzzy labels and aliases for persisted legacy data."""
from __future__ import annotations


LABEL_ALIASES = {
    "매우안정": "Very Stable",
    "안정": "Stable",
    "경계": "Watch",
    "주의": "Caution",
    "경고": "Warning",
    "위험": "Danger",
    "긴급": "Emergency",
    "매우낮음": "Very Low",
    "낮음": "Low",
    "안정(최적)": "Optimal",
    "경계(상승)": "Rising / Watch",
    "경고(고온)": "High Temperature / Warning",
    "위험(급고온)": "Extreme Temperature / Danger",
    "강산성(위험)": "Strongly Acidic / Danger",
    "약산성(경고–주의)": "Slightly Acidic / Caution",
    "약알칼리(경고–주의)": "Slightly Alkaline / Caution",
    "강알칼리(위험)": "Strongly Alkaline / Danger",
    "정체(위험)": "Stagnant / Danger",
    "매우낮음(경고)": "Very Low / Warning",
    "낮음(주의)": "Low / Caution",
    "과다(주의)": "Excessive / Caution",
    "높음(경고)": "High / Warning",
    "매우높음(위험)": "Very High / Danger",
    "안정(적정)": "Optimal",
    "적정": "In Range",
    "높음(주의)": "High / Caution",
    "맑음(안정)": "Clear / Stable",
    "약간 탁함(경계)": "Slightly Turbid / Watch",
    "탁함(주의)": "Turbid / Caution",
    "매우 탁함(경고)": "Very Turbid / Warning",
    "극도로 탁함(위험)": "Extremely Turbid / Danger",
}

ALARM_LABELS = {"Warning", "Danger", "Emergency"}


def normalize_label(label: object) -> str:
    value = str(label)
    return LABEL_ALIASES.get(value, value)


def normalize_risk_label(label: object) -> str:
    return normalize_label(label) if isinstance(label, str) else ""


def is_alarm_label(label: object) -> bool:
    return normalize_risk_label(label) in ALARM_LABELS
