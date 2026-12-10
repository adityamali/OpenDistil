"""Contract fixtures for the task-neutral planner. No model execution."""

import unittest
from dataclasses import replace

from opendistil.contracts.capabilities import (
    CapabilityError,
    CapabilityRegistry,
    ModelCapabilities,
    ObjectiveContract,
    PlanRequest,
    RuntimeContract,
    SignalContract,
    TaskContract,
)


def fixture(task_id: str, family: str, signal: SignalContract):
    task = TaskContract(task_id, f"{task_id}.sample", f"{task_id}.target", f"{task_id}.prediction")
    tasks = frozenset({task_id})
    families = frozenset({family})
    signals = frozenset({signal})
    layouts = frozenset({signal.alignment})
    objective = ObjectiveContract(f"{task_id}.kd", tasks, families, signals, layouts)
    runtime = RuntimeContract(f"{task_id}.export", tasks, families)
    teacher = ModelCapabilities(f"{family}.teacher", family, tasks, signals=signals)
    student = ModelCapabilities(f"{family}.student", family, tasks, student_layouts=layouts)
    return task, objective, runtime, teacher, student


class TestCapabilities(unittest.TestCase):
    def setUp(self):
        self.token_signal = SignalContract("token-logits.v1", "cabintokens.v1")
        self.class_signal = SignalContract("class-logits.v1", "digit-labels.v1")
        text_task, text_objective, text_runtime, text_teacher, text_student = fixture(
            "cabin.v1", "decoder-lm", self.token_signal
        )
        image_task, image_objective, image_runtime, image_teacher, image_student = fixture(
            "digit-classification.v1", "vision-classifier", self.class_signal
        )
        self.text = PlanRequest(
            text_task.id, text_teacher.id, text_student.id, text_objective.id, text_runtime.id
        )
        self.image = PlanRequest(
            image_task.id, image_teacher.id, image_student.id, image_objective.id, image_runtime.id
        )
        label_alignment = replace(self.class_signal, alignment="reordered-digit-labels.v1")
        self.incompatible_teacher = replace(
            image_teacher, id="incompatible-teacher", signals=frozenset({self.token_signal})
        )
        self.reordered_teacher = replace(
            image_teacher, id="reordered-teacher", signals=frozenset({label_alignment})
        )
        self.unaligned_student = replace(image_student, id="unaligned-student", student_layouts=frozenset())
        self.registry = CapabilityRegistry(
            tasks=[text_task, image_task],
            models=[
                text_teacher, text_student, image_teacher, image_student,
                self.incompatible_teacher, self.reordered_teacher, self.unaligned_student,
            ],
            objectives=[text_objective, image_objective],
            runtimes=[text_runtime, image_runtime],
        )

    def test_token_and_class_logits_resolve_in_the_same_registry(self):
        for request, signal in ((self.text, self.token_signal), (self.image, self.class_signal)):
            with self.subTest(task=request.task_id):
                plan = self.registry.plan(request)
                self.assertEqual(plan.task.id, request.task_id)
                self.assertEqual(plan.objective.teacher_signals, frozenset({signal}))
                self.assertEqual(plan.runtime.id, request.runtime_id)

    def test_incompatible_signal_is_rejected_before_dispatch(self):
        with self.assertRaisesRegex(CapabilityError, "lacks required signals: class-logits"):
            self.registry.plan(replace(self.image, teacher_id=self.incompatible_teacher.id))

    def test_different_label_alignment_is_rejected(self):
        with self.assertRaisesRegex(CapabilityError, "digit-labels"):
            self.registry.plan(replace(self.image, teacher_id=self.reordered_teacher.id))

    def test_student_layout_is_checked(self):
        with self.assertRaisesRegex(CapabilityError, "Student .* lacks required layouts"):
            self.registry.plan(replace(self.image, student_id=self.unaligned_student.id))

    def test_unregistered_model_is_rejected(self):
        with self.assertRaisesRegex(CapabilityError, "Unknown teacher"):
            self.registry.plan(replace(self.image, teacher_id="unregistered"))

    def test_runtime_for_a_different_task_is_rejected(self):
        with self.assertRaisesRegex(CapabilityError, "runtime .* does not support task"):
            self.registry.plan(replace(self.image, runtime_id=self.text.runtime_id))

    def test_runtime_selection_is_explicit(self):
        with self.assertRaisesRegex(CapabilityError, "Unknown runtime"):
            self.registry.plan(replace(self.image, runtime_id="missing.v1"))
