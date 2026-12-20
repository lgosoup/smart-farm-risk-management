"""What a result was evaluated with (task 10).

Every netzero result carries run_info so a reader can tell, without the
code, which environment, controller, settings and evaluation policy produced
it and from which commit:

- environment: "physical" (hydroponic_env, the evaluation model) or
  "legacy_virtual_farm" (VirtualFarm, the screen demo). Neither is the
  operational path (orchestrator.py -> fuzzyLogic), which reads the live
  crop and improvement files and drives real devices.
- controller: code, name, description, the energy cost source (07 estimate or
  rated power)
- config_source: crop profile file and whether the improvement layer was
  applied, from the shared resolver's provenance (01)
- evaluation_policy: the safety policy (physical) or "legacy metrics"
- base_commit: git HEAD and whether tracked files were modified (local git
  only; None when git is unavailable)
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Mapping, Optional

ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = {
    "physical": "hydroponic_env physical model (evaluation): 15-min decisions, 5-min physics, "
                "PV/battery/grid settlement, shared safety criteria",
    "legacy_virtual_farm": "legacy VirtualFarm (screen demo): hourly steps, simple dynamics, "
                           "rated-power energy; not the evaluation model",
}
OPERATIONAL_NOTE = ("simulation only: the operational path (orchestrator.py -> fuzzyLogic) reads "
                    "data/crop_config.json and data/improvement_state.json and is not used here")


def base_commit() -> Optional[Dict[str, object]]:
    """HEAD of the repository and whether tracked files differ from it, read now.

    Not cached: a long-running screen or batch must not reuse the hash or the
    modified flag of its first run (a result cache keyed on inputs is separate)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": head, "tracked_changes": bool(dirty)}


def _relative(source):
    if not isinstance(source, str):
        return source
    try:
        return Path(source).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return source


def config_source(crop_model) -> Dict[str, object]:
    """Crop and improvement layers from the shared resolver's provenance (01)."""
    provenance = getattr(crop_model, "provenance", None) or {}
    out: Dict[str, object] = {"crop_name": getattr(crop_model, "crop", None),
                              "order": provenance.get("order") if isinstance(provenance, Mapping) else None}
    layers = provenance.get("layers", []) if isinstance(provenance, Mapping) else []
    for layer in layers if isinstance(layers, list) else []:
        if isinstance(layer, Mapping) and layer.get("layer") in ("default", "crop", "improvement"):
            out[str(layer["layer"])] = {"applied": layer.get("applied"), "source": _relative(layer.get("source")),
                                        **({"reason": layer["reason"]} if layer.get("reason") else {})}
    return out


def run_info(environment: str, controller, crop_model, *, evaluation_policy=None,
             energy_source: Optional[str] = None) -> Dict[str, object]:
    """evaluation_policy: a SafetyPolicy, or text saying why there is none."""
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {environment!r}")
    from .controllers import CONTROLLER_DESCRIPTIONS, CONTROLLER_LABELS

    code = getattr(controller, "label", None) or ("A" if type(controller).__name__ == "ThresholdController" else None)
    return {
        "environment": environment,
        "environment_description": ENVIRONMENTS[environment],
        "operational_path": False,
        "operational_note": OPERATIONAL_NOTE,
        "controller": {
            "code": code,
            "name": CONTROLLER_LABELS.get(code, getattr(controller, "name", None)),
            "description": CONTROLLER_DESCRIPTIONS.get(code),
            "energy_cost_source": energy_source,
        },
        "config_source": config_source(crop_model),
        "evaluation_policy": (asdict(evaluation_policy) if hasattr(evaluation_policy, "__dataclass_fields__")
                              else evaluation_policy),
        "base_commit": base_commit(),
    }
