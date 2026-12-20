"""English display names and compatibility normalization for fuzzy labels."""

RISK_LABELS_EN = {
    "매우안정": "Very Stable",
    "안정": "Stable",
    "경계": "Watch",
    "주의": "Caution",
    "경고": "Warning",
    "위험": "Danger",
    "긴급": "Emergency",
}

MEMBERSHIP_LABELS_EN = {
    **RISK_LABELS_EN,
    "매우낮음": "Very Low",
    "낮음": "Low",
    "안정(최적)": "Optimal",
    "경계(상승)": "Rising Boundary",
    "경고(고온)": "High Temperature (Warning)",
    "위험(급고온)": "Critical Heat (Danger)",
    "강산성(위험)": "Strongly Acidic (Danger)",
    "약산성(경고–주의)": "Slightly Acidic (Caution)",
    "약알칼리(경고–주의)": "Slightly Alkaline (Caution)",
    "강알칼리(위험)": "Strongly Alkaline (Danger)",
    "정체(위험)": "Stagnant (Danger)",
    "매우낮음(경고)": "Very Low (Warning)",
    "낮음(주의)": "Low (Caution)",
    "과다(주의)": "Excessive (Caution)",
    "높음(경고)": "High (Warning)",
    "매우높음(위험)": "Very High (Danger)",
    "안정(적정)": "Optimal",
    "높음(주의)": "High (Caution)",
    "맑음(안정)": "Clear (Stable)",
    "약간 탁함(경계)": "Slightly Cloudy (Watch)",
    "탁함(주의)": "Cloudy (Caution)",
    "매우 탁함(경고)": "Very Cloudy (Warning)",
    "극도로 탁함(위험)": "Extremely Cloudy (Danger)",
    "적정": "Optimal",
}

_RISK_ALIASES = {
    "매우안정": "Very Stable",
    "Very Stable": "Very Stable",
    "안정": "Stable",
    "Stable": "Stable",
    "경계": "Watch",
    "Watch": "Watch",
    "주의": "Caution",
    "Caution": "Caution",
    "경고": "Warning",
    "Warning": "Warning",
    "위험": "Danger",
    "Danger": "Danger",
    "긴급": "Emergency",
    "Emergency": "Emergency",
}


def risk_label_english(label: str) -> str:
    """Return the English display label; unknown identifiers pass through."""
    return _RISK_ALIASES.get(label, label)


def is_alarm_label(label: str) -> bool:
    """Accept current English labels and historical Korean packet labels."""
    return risk_label_english(label) in {"Warning", "Danger", "Emergency"}


def membership_label_english(label: str) -> str:
    return MEMBERSHIP_LABELS_EN.get(label, label)
