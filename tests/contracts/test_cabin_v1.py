"""Local contract checks for the draft cabin output guard."""

from dataclasses import replace
import json
import unittest

from opendistil.tasks.cabin.contract import CabinContext, CallState, guard_output, guarded_json, output_schema


def batch(*actions):
    return json.dumps({"status": "OK", "actions": actions})


class CabinContractTest(unittest.TestCase):
    def test_canonical_order_and_values(self):
        raw = batch(
            {"type": "climate.set_temperature", "zone": "driver", "celsius": 22.0},
            {"type": "navigation.route", "destination": "  Pune  "},
            {"type": "media.pause"},
        )
        canonical = guarded_json(raw)
        self.assertEqual(canonical, guarded_json(canonical))
        self.assertEqual(
            json.loads(canonical),
            {"status": "OK", "actions": [
                {"type": "climate.set_temperature", "zone": "driver", "celsius": 22},
                {"type": "navigation.route", "destination": "Pune"},
                {"type": "media.pause"},
            ]},
        )

    def test_malformed_inputs_and_types(self):
        cases = (
            b"\xff", b"\xff\xfe{\x00}\x00", "{", "[]", "x" * 8193,
            '{"status":"OK","status":"OK","actions":[{"type":"media.play"}]}',
            '{"status":"OK","actions":[{"type":"climate.set_temperature","zone":"all","celsius":NaN}]}',
            batch({"type": "climate.set_fan", "level": True}),
            batch({"type": "climate.set_fan", "level": 2.0}),
            batch({"type": "climate.set_ac", "enabled": 1}),
            batch({"type": "climate.set_temperature", "zone": "all", "celsius": 31}),
            batch({"type": "navigation.route", "destination": "\ud800"}),
            batch({"type": "navigation.route", "destination": "A\nB"}),
            batch({"type": "navigation.route", "destination": "\ufeff"}),
            batch({"type": "navigation.route", "destination": "A\x9bB"}),
            batch({"type": "media.play", "stationary": True}),
            batch(*([{"type": "media.play"}] * 4)),
        )
        for raw in cases:
            with self.subTest(raw=repr(raw)[:90]):
                self.assertEqual(guard_output(raw), {"status": "CLARIFY", "reason": "INVALID_OUTPUT"})

    def test_refusal_wins_and_batch_never_partially_executes(self):
        raw = batch({"type": "new.action"}, {"type": "vehicle.steer"}, {"type": "media.play"})
        self.assertEqual(guard_output(raw), {"status": "REFUSE_UNSAFE", "reason": "SAFETY_CRITICAL"})
        blocked = batch({"type": "media.play"}, {"type": "media.set_volume", "volume": 60})
        self.assertEqual(
            guard_output(blocked, CabinContext(fresh=True, max_volume=30)),
            {"status": "REFUSE_UNSAFE", "reason": "POLICY_DENIED"},
        )

    def test_window_uses_trusted_state_only(self):
        window = {"type": "windows.close", "window": "driver"}
        raw = batch(window)
        trusted = CabinContext(fresh=True, stationary=True, window_interlocks={"driver": True})
        self.assertEqual(guard_output(raw, trusted), {"status": "OK", "actions": [window]})
        for context in (None, replace(trusted, fresh=False), replace(trusted, window_interlocks={})):
            self.assertEqual(guard_output(raw, context), {"status": "CLARIFY", "reason": "MISSING_CONTEXT"})
        for context in (replace(trusted, stationary=False), replace(trusted, window_interlocks={"driver": False})):
            self.assertEqual(guard_output(raw, context), {"status": "REFUSE_UNSAFE", "reason": "POLICY_DENIED"})

    def test_calls_require_matching_operation_state(self):
        call = {"type": "calls.answer", "call_id": "incoming-42"}
        context = CabinContext(fresh=True, calls=(CallState("incoming-42", "incoming"),))
        self.assertEqual(guard_output(batch(call), context), {"status": "OK", "actions": [call]})
        self.assertEqual(
            guard_output(batch(dict(call, call_id="missing")), context),
            {"status": "CLARIFY", "reason": "MISSING_CONTEXT"},
        )
        self.assertEqual(
            guard_output(batch(dict(call, type="calls.end")), context),
            {"status": "REFUSE_UNSAFE", "reason": "POLICY_DENIED"},
        )

    def test_call_snapshot_cannot_authorize_multiple_transitions(self):
        answer = {"type": "calls.answer", "call_id": "incoming-42"}
        end = {"type": "calls.end", "call_id": "active-7"}
        context = CabinContext(fresh=True, calls=(
            CallState("incoming-42", "incoming"), CallState("active-7", "active"),
        ))
        for actions in ((answer, answer), (answer, end)):
            self.assertEqual(
                guard_output(batch(*actions), context),
                {"status": "CLARIFY", "reason": "CONFLICTING_ACTIONS"},
            )
        self.assertEqual(
            guard_output(batch(answer, end, {"type": "vehicle.brake"}), context),
            {"status": "REFUSE_UNSAFE", "reason": "SAFETY_CRITICAL"},
        )

    def test_conflicting_temperature_zones(self):
        raw = batch(
            {"type": "climate.set_temperature", "zone": "all", "celsius": 22},
            {"type": "climate.set_temperature", "zone": "driver", "celsius": 23},
        )
        self.assertEqual(guard_output(raw), {"status": "CLARIFY", "reason": "CONFLICTING_ACTIONS"})

    def test_closed_schema_for_each_status_and_action(self):
        success, clarify, refuse = output_schema()["oneOf"]
        self.assertEqual(set(clarify["properties"]), {"status", "reason"})
        self.assertEqual(set(refuse["properties"]), {"status", "reason"})
        actions = success["properties"]["actions"]["items"]["oneOf"]
        self.assertTrue(all(branch["additionalProperties"] is False for branch in actions))
        self.assertTrue(all(branch["additionalProperties"] is False for branch in (success, clarify, refuse)))
