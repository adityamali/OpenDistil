"""Draft, model-independent contracts for planning a distillation run."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass


class CapabilityError(ValueError):
    """Requested plugins and model capabilities cannot form a plan."""


@dataclass(frozen=True, slots=True)
class TaskContract:
    id: str
    sample_schema: str
    target_schema: str
    prediction_schema: str


@dataclass(frozen=True, order=True, slots=True)
class SignalContract:
    schema: str
    alignment: str


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    id: str
    family: str
    tasks: frozenset[str]
    signals: frozenset[SignalContract] = frozenset()
    student_layouts: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ObjectiveContract:
    id: str
    tasks: frozenset[str]
    student_families: frozenset[str]
    teacher_signals: frozenset[SignalContract]
    student_layouts: frozenset[str]


@dataclass(frozen=True, slots=True)
class RuntimeContract:
    id: str
    tasks: frozenset[str]
    student_families: frozenset[str]


@dataclass(frozen=True, slots=True)
class PlanRequest:
    task_id: str
    teacher_id: str
    student_id: str
    objective_id: str
    runtime_id: str


@dataclass(frozen=True, slots=True)
class DistillationPlan:
    task: TaskContract
    teacher: ModelCapabilities
    student: ModelCapabilities
    objective: ObjectiveContract
    runtime: RuntimeContract


def _index[Contract](
    contracts: Iterable[Contract], key: Callable[[Contract], str]
) -> dict[str, Contract]:
    index: dict[str, Contract] = {}
    for contract in contracts:
        contract_id = key(contract)
        if contract_id in index:
            raise ValueError(f"Duplicate contract {contract_id!r}")
        index[contract_id] = contract
    return index


def _resolve[Contract](index: dict[str, Contract], kind: str, contract_id: str) -> Contract:
    try:
        return index[contract_id]
    except KeyError:
        raise CapabilityError(f"Unknown {kind} {contract_id!r}") from None


class CapabilityRegistry:
    """Resolve a plan against a catalog supplied by trusted application code."""

    def __init__(
        self,
        *,
        tasks: Iterable[TaskContract],
        models: Iterable[ModelCapabilities],
        objectives: Iterable[ObjectiveContract],
        runtimes: Iterable[RuntimeContract],
    ) -> None:
        self._tasks = _index(tasks, lambda contract: contract.id)
        self._models = _index(models, lambda contract: contract.id)
        self._objectives = _index(objectives, lambda contract: contract.id)
        self._runtimes = _index(runtimes, lambda contract: contract.id)

    def plan(self, request: PlanRequest) -> DistillationPlan:
        task = _resolve(self._tasks, "task", request.task_id)
        objective = _resolve(self._objectives, "objective", request.objective_id)
        runtime = _resolve(self._runtimes, "runtime", request.runtime_id)
        teacher = _resolve(self._models, "teacher", request.teacher_id)
        student = _resolve(self._models, "student", request.student_id)

        for role, contract in (
            ("teacher", teacher), ("student", student),
            ("objective", objective), ("runtime", runtime),
        ):
            if task.id not in contract.tasks:
                raise CapabilityError(f"{role} {contract.id!r} does not support task {task.id!r}")

        for role, contract in (("objective", objective), ("runtime", runtime)):
            if student.family not in contract.student_families:
                raise CapabilityError(
                    f"{role} {contract.id!r} does not support family {student.family!r}"
                )

        missing_signals = objective.teacher_signals - teacher.signals
        if missing_signals:
            missing = ", ".join(
                f"{signal.schema} [{signal.alignment}]" for signal in sorted(missing_signals)
            )
            raise CapabilityError(f"Teacher {teacher.id!r} lacks required signals: {missing}")

        missing_layouts = objective.student_layouts - student.student_layouts
        if missing_layouts:
            missing = ", ".join(sorted(missing_layouts))
            raise CapabilityError(f"Student {student.id!r} lacks required layouts: {missing}")

        return DistillationPlan(task, teacher, student, objective, runtime)
