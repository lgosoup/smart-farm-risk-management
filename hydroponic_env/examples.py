"""Minimal controller examples that use only schema-v1 contract types."""

from .contract import ControllerDecision, ControllerRunInfo, DecisionContext, DeviceCommand, TransitionFeedback


class SafeDefaultController:
    """Stateless contract example that requests each available device's safe default."""

    def reset(self, run: ControllerRunInfo) -> None:
        return None

    def decide(self, context: DecisionContext) -> ControllerDecision:
        commands = {
            device_id: DeviceCommand(device_id, "set", capability.safe_default, capability.unit)
            for device_id, capability in context.capabilities.devices.items()
            if capability.available
        }
        return ControllerDecision(
            decision_id=context.decision_id,
            issued_at=context.timestamp,
            valid_for_seconds=context.decision_interval_seconds,
            commands=commands,
            diagnostics={"policy": "safe_defaults"},
        )

    def observe(self, feedback: TransitionFeedback) -> None:
        return None
