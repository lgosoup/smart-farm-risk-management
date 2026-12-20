from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from labels import is_alarm_label
except ImportError:  # support importing as fuzzyLogic.improvement.reward
    from fuzzyLogic.labels import is_alarm_label

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
# 프로젝트 루트(= smartfarm/ 패키지가 있는 폴더). 예전에는 한 단계 더 위(상위 폴더)를 가리켜
# smartfarm.vision을 찾지 못하고 항상 휴리스틱 보상으로 떨어졌다.
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent

log = logging.getLogger(__name__)


def _import_vision():
    root = str(_ROOT_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from smartfarm.vision.plant_health_analyzer import compute_vision_reward
    return compute_vision_reward


def compute_reward(
    *,
    recent_packets: List[Dict[str, Any]],
    vision_capture_dir: str = str(_DATA_DIR / "vision_captures"),
    target_alarm_rate: Tuple[float, float] = (0.05, 0.25),
) -> Tuple[float, Dict[str, Any]]:
    """Compute reward for the previous cycle.

    Priority 1: webcam plant health analysis (vision score) if today's image exists.
    Priority 2: heuristic proxy (alarm rate + stability) when image unavailable.

    Returns (reward, details).
    """
    # Priority 1: vision-based reward
    try:
        compute_vision_reward = _import_vision()
        vision_result = compute_vision_reward(vision_capture_dir)
        if vision_result is not None:
            reward, details = vision_result
            details = {
                **details,
                "source": "vision",
                "reward_method": "plant image color and temporal health",
                "alarm_levels": ["Warning", "Danger", "Emergency"],
            }
            log.info("Vision reward calculated: composite=%.4f reward=%.4f", details.get("composite", 0), reward)
            return reward, details
    except Exception as e:
        log.warning("Vision reward failed (%s); falling back to heuristic", e)

    # Priority 2: heuristic fallback
    labels: List[str] = []
    scores: List[float] = []
    for p in recent_packets:
        ak = p.get("action_key_en", p.get("action_key"))
        if isinstance(ak, str):
            labels.append(ak)
        risk = p.get("risk") if isinstance(p.get("risk"), dict) else {}
        rs = risk.get("risk_score")
        if isinstance(rs, (int, float)):
            scores.append(float(rs))

    n = max(len(labels), 1)
    alarm_like = sum(1 for x in labels if is_alarm_label(x))
    alarm_rate = alarm_like / n

    # stability: penalize large score jumps
    diffs = []
    for a, b in zip(scores, scores[1:]):
        diffs.append(abs(b - a))
    mean_jump = sum(diffs) / max(len(diffs), 1)

    lo, hi = target_alarm_rate
    alarm_rate_deviation = max(lo - alarm_rate, 0.0, alarm_rate - hi)
    rate_penalty = alarm_rate_deviation * 4.0

    jump_penalty = (mean_jump / 20.0)  # normalize
    reward = 1.0 - rate_penalty - jump_penalty

    return reward, {
        "source": "heuristic",
        "reward_method": "alarm-rate target band and risk-score stability",
        "alarm_levels": ["Warning", "Danger", "Emergency"],
        "target_alarm_rate": {"minimum": lo, "maximum": hi},
        "alarm_rate": alarm_rate,
        "alarm_rate_deviation": alarm_rate_deviation,
        "mean_absolute_risk_score_change": mean_jump,
        "rate_penalty": rate_penalty,
        "jump_penalty": jump_penalty,
    }
