"""
Rule base definitions for the fuzzy inference system.

Sensor variables used:
  water_temperature, pH, EC, flow_ratio, turbidity
  (air_temperature, humidity: monitoring only — no rules)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass
class Rule:
    rule_id: str
    premise: Any
    conclusion_label: str
    human_readable_reason: str
    dynamic_label_fn: Optional[Callable[[float], str]] = None

    def evaluate(self, memberships: Dict[str, Dict[str, float]]) -> float:
        return float(self.premise(memberships))


def atom(var: str, label: str):
    def _eval(memberships: Dict[str, Dict[str, float]]) -> float:
        return float(memberships.get(var, {}).get(label, 0.0))

    return _eval


def all_of(*conds):
    def _eval(memberships: Dict[str, Dict[str, float]]) -> float:
        if not conds:
            return 0.0
        return float(min(c(memberships) for c in conds))

    return _eval


def any_of(*conds):
    def _eval(memberships: Dict[str, Dict[str, float]]) -> float:
        if not conds:
            return 0.0
        return float(max(c(memberships) for c in conds))

    return _eval


def build_rules(cfg: Dict[str, object]) -> Dict[str, Rule]:
    """
    Build the rule base. Labels must match those in config.py.
    """
    rule_policies = cfg["rule_policies"]
    rules: Dict[str, Rule] = {}

    # A. Single-variable critical conditions
    rules["R2"] = Rule(
        "R2",
        atom("water_temperature", "Extreme Temperature / Danger"),
        "Danger",
        "Water temperature is critically high.",
    )
    rules["R3"] = Rule(
        "R3",
        atom("flow_ratio", "Stagnant / Danger"),
        "Danger",
        "Flow is stagnant.",
    )

    def r4_label(strength: float) -> str:
        return (
            rule_policies["R4"]["promote_label"]
            if strength >= rule_policies["R4"]["promote_threshold"]
            else rule_policies["R4"]["base_label"]
        )

    rules["R4"] = Rule(
        "R4",
        any_of(atom("pH", "Strongly Acidic / Danger"), atom("pH", "Strongly Alkaline / Danger")),
        rule_policies["R4"]["base_label"],
        "pH is strongly acidic or alkaline.",
        dynamic_label_fn=r4_label,
    )
    rules["R5"] = Rule(
        "R5",
        atom("turbidity", "Extremely Turbid / Danger"),
        "Danger",
        "Turbidity is extremely high.",
    )

    # B. Combined conditions
    rules["R6"] = Rule(
        "R6",
        all_of(
            atom("water_temperature", "High Temperature / Warning"),
            any_of(
                atom("flow_ratio", "Low / Caution"),
                atom("flow_ratio", "Very Low / Warning"),
                atom("flow_ratio", "Stagnant / Danger"),
            ),
        ),
        "Danger",
        "High water temperature coincides with low flow.",
    )
    rules["R7"] = Rule(
        "R7",
        all_of(
            atom("EC", "Very High / Danger"),
            any_of(
                atom("flow_ratio", "Low / Caution"),
                atom("flow_ratio", "Very Low / Warning"),
                atom("flow_ratio", "Stagnant / Danger"),
            ),
        ),
        "Danger",
        "Very high EC coincides with low flow.",
    )
    rules["R8"] = Rule(
        "R8",
        all_of(
            any_of(atom("flow_ratio", "Low / Caution"), atom("flow_ratio", "Very Low / Warning"), atom("flow_ratio", "Stagnant / Danger")),
            any_of(
                atom("turbidity", "Turbid / Caution"),
                atom("turbidity", "Very Turbid / Warning"),
                atom("turbidity", "Extremely Turbid / Danger"),
            ),
        ),
        "Warning",
        "Low flow coincides with worsening turbidity.",
    )

    def r9_label(strength: float) -> str:
        return (
            rule_policies["R9"]["promote_label"]
            if strength >= rule_policies["R9"]["promote_threshold"]
            else rule_policies["R9"]["base_label"]
        )

    rules["R9"] = Rule(
        "R9",
        all_of(
            atom("EC", "Very High / Danger"),
            atom("flow_ratio", "Watch"),
        ),
        rule_policies["R9"]["base_label"],
        "Very high EC coincides with borderline flow.",
        dynamic_label_fn=r9_label,
    )
    rules["R10"] = Rule(
        "R10",
        all_of(atom("water_temperature", "Rising / Watch"), atom("flow_ratio", "Watch")),
        "Warning",
        "Water temperature and flow are both borderline.",
    )

    # A/B complementary single-variable warning rules
    rules["R16"] = Rule("R16", atom("water_temperature", "High Temperature / Warning"), "Warning", "Water temperature is in the high range.")
    rules["R17"] = Rule("R17", atom("flow_ratio", "Very Low / Warning"), "Warning", "Flow is very low.")
    rules["R18"] = Rule("R18", atom("turbidity", "Very Turbid / Warning"), "Warning", "Turbidity is very high.")
    rules["R19"] = Rule("R19", atom("EC", "High / Warning"), "Warning", "EC is in the high range.")
    rules["R21"] = Rule("R21", atom("EC", "Very High / Danger"), "Danger", "Very high EC indicates salt stress.")
    rules["R20"] = Rule(
        "R20",
        any_of(atom("pH", "Slightly Acidic / Caution"), atom("pH", "Slightly Alkaline / Caution")),
        "Caution",
        "pH is outside the optimal range.",
    )

    # E. Fill single-variable borderline and caution regions for continuous risk output.
    rules["R22"] = Rule("R22", atom("water_temperature", "Rising / Watch"), "Watch", "Water temperature is in a borderline range.")
    rules["R23"] = Rule("R23", atom("water_temperature", "Low"), "Watch", "Water temperature is low.")
    rules["R24"] = Rule("R24", atom("water_temperature", "Very Low"), "Caution", "Water temperature is very low.")
    rules["R25"] = Rule("R25", atom("flow_ratio", "Watch"), "Watch", "Flow is in a borderline range.")
    rules["R26"] = Rule("R26", atom("flow_ratio", "Low / Caution"), "Caution", "Flow is low.")
    rules["R27"] = Rule("R27", atom("flow_ratio", "Excessive / Caution"), "Caution", "Flow is excessive.")
    rules["R28"] = Rule("R28", atom("turbidity", "Turbid / Caution"), "Caution", "Turbidity is elevated.")
    rules["R29"] = Rule("R29", atom("EC", "Low"), "Watch", "EC is low.")
    rules["R30"] = Rule("R30", atom("EC", "Very Low"), "Caution", "EC is very low.")

    # C. Cumulative escalation
    rules["R11"] = Rule(
        "R11",
        all_of(atom("water_temperature", "Rising / Watch"), atom("flow_ratio", "Watch")),
        "Warning",
        "Combined borderline conditions raise a warning.",
    )
    # R12 handled in inference via policy; stub rule for reference.
    # The inference engine handles this meta-rule; this stub always evaluates to zero.
    # The previous stub looked like a turbidity-to-danger rule when evaluated directly.
    rules["R12"] = Rule(
        "R12",
        lambda memberships: 0.0,
        "Danger",
        "Multiple warning-level rules raise the risk level.",
    )

    # D. Stable-state confirmation
    rules["R13"] = Rule(
        "R13",
        all_of(
            atom("water_temperature", "Optimal"),
            atom("pH", "Optimal"),
            atom("flow_ratio", "Stable"),
            atom("EC", "Stable"),
            atom("turbidity", "Clear / Stable"),
        ),
        "Very Stable",
        "All key indicators are stable.",
    )
    rules["R14"] = Rule(
        "R14",
        all_of(
            atom("water_temperature", "Optimal"),
            atom("pH", "Optimal"),
            atom("flow_ratio", "Stable"),
        ),
        "Stable",
        "The three primary indicators are stable.",
    )
    return rules
