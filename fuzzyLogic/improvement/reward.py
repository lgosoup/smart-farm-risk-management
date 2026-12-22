from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from ..labels import is_alarm_label
except ImportError:  # improvement modules may be imported from fuzzyLogic directly
    from labels import is_alarm_label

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
    not_before: Optional[str] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Compute reward for the previous cycle.

    Priority 1: webcam plant health analysis (vision score) if today's image exists.
    Priority 2: heuristic proxy (alarm rate + stability) when image unavailable.

    not_before: ISO time of the change being judged; an image older than it is not used.

    The heuristic is an alarm-rate and stability proxy: fewer alarms is not a
    measure of growth, and the details say so (growth_evidence False).

    Returns (reward, details).
    """
    # Priority 1: vision-based reward
    try:
        compute_vision_reward = _import_vision()
        since = None
        if isinstance(not_before, str):
            from datetime import datetime
            since = datetime.fromisoformat(not_before).timestamp()
        vision_result = compute_vision_reward(vision_capture_dir, not_before=since)
        if vision_result is not None:
            reward, details = vision_result
            log.info("Vision reward calculated: composite=%.4f reward=%.4f", details.get("composite", 0), reward)
            return reward, details
    except Exception as e:
        log.warning("Vision reward failed (%s); using heuristic fallback", e)

    # Priority 2: heuristic fallback
    labels: List[str] = []
    scores: List[float] = []
    for p in recent_packets:
        ak = p.get("action_key")
        if not isinstance(ak, str):
            ak = (p.get("risk") or {}).get("risk_label") if isinstance(p.get("risk"), dict) else None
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
    rate_penalty = 0.0
    if alarm_rate < lo:
        rate_penalty = (lo - alarm_rate) * 4.0
    elif alarm_rate > hi:
        rate_penalty = (alarm_rate - hi) * 4.0

    jump_penalty = (mean_jump / 20.0)  # normalize
    reward = 1.0 - rate_penalty - jump_penalty

    return reward, {
        "source": "heuristic",
        "basis": "alarm-rate and risk-stability proxy, not a growth measure",
        "growth_evidence": False,
        "n_packets": len(recent_packets),
        "alarm_rate": alarm_rate,
        "mean_risk_jump": mean_jump,
        "rate_penalty": rate_penalty,
        "jump_penalty": jump_penalty,
    }
