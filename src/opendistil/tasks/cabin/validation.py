"""Structural checks for unguarded model outputs, using cabin.v1 rules."""

from opendistil.tasks.cabin.contract import _CLARIFICATIONS, _REFUSALS, _load, _validate_action


def parse_model_output(payload: str | bytes) -> dict | None:
    """Return a strictly schema-valid raw result without applying context policy."""
    try:
        result = _load(payload)
    except (ValueError, RecursionError):
        return None
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    if status in ("CLARIFY", "REFUSE_UNSAFE"):
        reasons = _CLARIFICATIONS if status == "CLARIFY" else _REFUSALS
        return result if set(result) == {"status", "reason"} and result["reason"] in reasons else None
    actions = result.get("actions")
    if status != "OK" or set(result) != {"status", "actions"}:
        return None
    if not isinstance(actions, list) or not 1 <= len(actions) <= 3:
        return None
    return result if all(_validate_action(action) is not None for action in actions) else None
