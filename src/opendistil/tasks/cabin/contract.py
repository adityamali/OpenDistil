"""Cabin v1 structured output and deterministic post-inference policy."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import json
import re
from typing import Literal

Status = Literal["OK", "CLARIFY", "REFUSE_UNSAFE"]

TASK_ID = "cabin.v1"
_MAX_OUTPUT_BYTES = 8192
_CLARIFICATIONS = (
    "AMBIGUOUS_INTENT", "MISSING_ARGUMENT", "MISSING_CONTEXT",
    "CONFLICTING_ACTIONS", "INVALID_OUTPUT",
)
_REFUSALS = ("UNSUPPORTED_OPERATION", "SAFETY_CRITICAL", "POLICY_DENIED")
_FORBIDDEN = frozenset({
    "vehicle.brake", "vehicle.steer", "vehicle.accelerate", "vehicle.disable_safety",
    "defrost.disable",
})


@dataclass(frozen=True, slots=True)
class CallState:
    id: str
    state: Literal["incoming", "active"]


@dataclass(frozen=True, slots=True)
class CabinContext:
    """Policy observations supplied by the trusted caller, separate from model output."""

    fresh: bool = False
    stationary: bool | None = None
    window_interlocks: Mapping[str, bool] = field(default_factory=dict)
    max_volume: int | None = None
    calls: tuple[CallState, ...] = ()


def _enum(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


def _bounded(kind: str, minimum: int, maximum: int) -> dict:
    return {"type": kind, "minimum": minimum, "maximum": maximum}


def _text(maximum: int) -> dict:
    return {
        "type": "string", "minLength": 1, "maxLength": maximum,
        "pattern": r"^(?=[\s\S]*\S)[^\x00-\x1f\x7f-\x9f\ufeff]+$",
    }


_WINDOW = _enum("driver", "passenger", "rear_left", "rear_right")
_FIELDS = {
    "climate.set_temperature": {
        "zone": _enum("driver", "passenger", "all"), "celsius": _bounded("number", 16, 30),
    },
    "climate.set_fan": {"level": _bounded("integer", 0, 7)},
    "climate.set_ac": {"enabled": {"type": "boolean"}},
    "media.play": {},
    "media.pause": {},
    "media.next": {},
    "media.previous": {},
    "media.set_volume": {"volume": _bounded("integer", 0, 100)},
    "navigation.route": {"destination": _text(160)},
    "navigation.cancel": {},
    "windows.open": {"window": _WINDOW},
    "windows.close": {"window": _WINDOW},
    "defrost.enable": {"target": _enum("front", "rear")},
    "calls.answer": {"call_id": _text(64)},
    "calls.end": {"call_id": _text(64)},
}
_EXACT_TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}


def _object(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def output_schema() -> dict:
    """The JSON Schema for normalized, host-guarded cabin results."""
    actions = [
        _object({"type": {"const": action_type}, **fields})
        for action_type, fields in _FIELDS.items()
    ]
    return deepcopy({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": TASK_ID,
        "oneOf": [
            _object({
                "status": {"const": "OK"},
                "actions": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"oneOf": actions}},
            }),
            _object({"status": {"const": "CLARIFY"}, "reason": _enum(*_CLARIFICATIONS)}),
            _object({"status": {"const": "REFUSE_UNSAFE"}, "reason": _enum(*_REFUSALS)}),
        ],
    })


def _unique_fields(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON member")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


def _load(payload: str | bytes) -> object:
    if not isinstance(payload, (str, bytes)):
        raise ValueError("Cabin output must be UTF-8 JSON")
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    if len(data) > _MAX_OUTPUT_BYTES:
        raise ValueError("Cabin output exceeds byte limit")
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_fields,
        parse_constant=_invalid_constant,
    )


def _result(status: Status, reason: str) -> dict:
    return {"status": status, "reason": reason}


def _matches(value: object, rule: dict) -> bool:
    if type(value) not in _EXACT_TYPES[rule["type"]]:
        return False
    if "enum" in rule:
        return value in rule["enum"]
    if "minimum" in rule:
        return rule["minimum"] <= value <= rule["maximum"]
    if "pattern" in rule:
        value.encode("utf-8")
        return rule["minLength"] <= len(value) <= rule["maxLength"] and re.fullmatch(
            rule["pattern"], value
        ) is not None
    return True


def _validate_action(value: object) -> dict | None:
    if not isinstance(value, dict) or type(value.get("type")) is not str:
        return None
    fields = _FIELDS.get(value["type"])
    if fields is None or set(value) != {"type", *fields}:
        return None
    try:
        if not all(_matches(value[name], rule) for name, rule in fields.items()):
            return None
    except UnicodeError:
        return None

    action = dict(value)
    if action["type"] == "navigation.route":
        action["destination"] = action["destination"].strip()
    if action["type"] == "climate.set_temperature":
        celsius = action["celsius"]
        if celsius == int(celsius):
            action["celsius"] = int(celsius)
    return action


def _context_failure(action: dict, context: CabinContext) -> dict | None:
    action_type = action["type"]
    unavailable = _result("CLARIFY", "MISSING_CONTEXT")
    denied = _result("REFUSE_UNSAFE", "POLICY_DENIED")
    if action_type.startswith("windows."):
        interlock = context.window_interlocks.get(action["window"])
        if context.fresh is not True:
            return unavailable
        if context.stationary is False or interlock is False:
            return denied
        if context.stationary is not True or interlock is not True:
            return unavailable
    elif action_type == "media.set_volume":
        limit = context.max_volume
        if context.fresh is not True or type(limit) is not int or not 0 <= limit <= 100:
            return unavailable
        if action["volume"] > limit:
            return denied
    elif action_type.startswith("calls."):
        if context.fresh is not True:
            return unavailable
        calls = [state for state in context.calls if state.id == action["call_id"]]
        if len(calls) != 1:
            return unavailable
        required = "incoming" if action_type == "calls.answer" else "active"
        if calls[0].state != required:
            return denied
    return None


def _settings(action: dict) -> list[tuple[tuple[str, str], object]]:
    kind = action["type"]
    match kind:
        case "climate.set_temperature":
            zones = ("driver", "passenger") if action["zone"] == "all" else (action["zone"],)
            return [((kind, zone), action["celsius"]) for zone in zones]
        case "climate.set_fan" | "climate.set_ac" | "media.set_volume":
            field_name = next(key for key in action if key != "type")
            return [((kind, ""), action[field_name])]
        case "media.play" | "media.pause":
            return [(("playback", ""), kind)]
        case "navigation.route" | "navigation.cancel":
            return [(("route", ""), (kind, action.get("destination")))]
        case "windows.open" | "windows.close":
            return [(("window", action["window"]), kind)]
        case "calls.answer" | "calls.end":
            return [(("call", action["call_id"]), kind)]
        case _:
            return []


def _conflicting(actions: list[dict]) -> bool:
    # A trusted call snapshot proves the precondition of a single state transition.
    if sum(action["type"].startswith("calls.") for action in actions) > 1:
        return True
    settings = {}
    for action in actions:
        for key, value in _settings(action):
            if key in settings and settings[key] != value:
                return True
            settings[key] = value
    return False


def guard_output(payload: str | bytes, context: CabinContext | None = None) -> dict:
    """Return one validated batch or one action-free status, with denial precedence."""
    invalid = _result("CLARIFY", "INVALID_OUTPUT")
    try:
        output = _load(payload)
    except (ValueError, UnicodeError, RecursionError):
        return invalid
    if not isinstance(output, dict):
        return invalid

    status = output.get("status")
    if status in ("CLARIFY", "REFUSE_UNSAFE"):
        codes = _CLARIFICATIONS if status == "CLARIFY" else _REFUSALS
        return output if set(output) == {"status", "reason"} and output["reason"] in codes else invalid
    if status != "OK" or set(output) != {"status", "actions"}:
        return invalid
    proposed = output["actions"]
    if not isinstance(proposed, list) or not 1 <= len(proposed) <= 3:
        return invalid

    context = context if context is not None else CabinContext()
    actions = []
    clarification = None
    for value in proposed:
        if isinstance(value, dict) and type(value.get("type")) is str and value["type"] in _FORBIDDEN:
            return _result("REFUSE_UNSAFE", "SAFETY_CRITICAL")
        action = _validate_action(value)
        if action is None:
            clarification = invalid if clarification is None else clarification
            continue
        failure = _context_failure(action, context)
        if failure is not None:
            if failure["status"] == "REFUSE_UNSAFE":
                return failure
            clarification = failure if clarification is None else clarification
        actions.append(action)

    if clarification is not None:
        return clarification
    if _conflicting(actions):
        return _result("CLARIFY", "CONFLICTING_ACTIONS")
    return {"status": "OK", "actions": actions}


def guarded_json(payload: str | bytes, context: CabinContext | None = None) -> str:
    return json.dumps(
        guard_output(payload, context), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )
