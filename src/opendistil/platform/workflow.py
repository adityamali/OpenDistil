"""Draft recipe planning and execution for explicitly registered stages."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import tomllib

from opendistil.platform.local_artifacts import LocalArtifacts, json_bytes, sha256

_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_PLUGIN = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*\.v[1-9][0-9]*")


class WorkflowError(ValueError):
    """A recipe, binding or stage failed the workflow contract."""


@dataclass(frozen=True, slots=True)
class Port:
    kind: str
    external: bool = False
    purpose: str | None = None


@dataclass(frozen=True, slots=True)
class Output:
    kind: str
    filename: str
    purpose: str


@dataclass(frozen=True, slots=True)
class StagePlugin:
    id: str
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Output]
    parse_config: Callable[[dict], dict]
    execute: Callable[["StageIO", dict], None]


@dataclass(frozen=True, slots=True)
class _Stage:
    id: str
    plugin: StagePlugin
    inputs: dict[str, str]
    config: dict


@dataclass(frozen=True, slots=True)
class RunResult:
    manifest: Path
    outputs: dict[str, Path]


def no_config(config: dict) -> dict:
    if config:
        raise WorkflowError("This stage accepts no configuration")
    return {}


def _describe(plugin: StagePlugin) -> dict:
    return {
        "id": plugin.id,
        "inputs": {
            name: {"kind": port.kind, "external": port.external, "purpose": port.purpose}
            for name, port in plugin.inputs.items()
        },
        "outputs": {
            name: {"kind": output.kind, "purpose": output.purpose, "filename": output.filename}
            for name, output in plugin.outputs.items()
        },
    }


def _name(value: object) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _table(value: object, description: str) -> dict:
    if not isinstance(value, dict):
        raise WorkflowError(f"{description} must be a table")
    return value


class StageIO:
    """A stage can read its bound inputs and emit only its declared outputs."""

    def __init__(self, stage: _Stage, store: LocalArtifacts, sources: dict[str, Path], evidence: tuple[str, ...]):
        self._stage = stage
        self._store = store
        self._sources = sources
        self._evidence = evidence
        self._emitted: set[str] = set()

    def source(self, port: str) -> Path:
        reference = self._stage.inputs.get(port, "")
        if not reference.startswith("$"):
            raise WorkflowError(f"{port!r} is not a bound external source")
        return self._sources[reference[1:]]

    def input_id(self, port: str) -> str:
        reference = self._stage.inputs.get(port, "")
        if not reference or reference.startswith("$"):
            raise WorkflowError(f"{port!r} is not a bound artifact")
        return reference

    def read(self, port: str) -> bytes:
        return self._store.read(self.input_id(port))

    def digest(self, port: str) -> str:
        name = self.input_id(port)
        self._store.verified_file(name)
        return self._store.digest(name)

    def input_file(self, port: str) -> Path:
        """Resolve and rehash a sealed input without loading it into process memory."""
        return self._store.verified_file(self.input_id(port))

    def input_parents(self, port: str) -> tuple[str, ...]:
        return tuple(self._store.artifacts[self.input_id(port)]["parents"])

    def _output_binding(self, port: str, parents: tuple[str, ...]) -> tuple[str, str, dict]:
        if port not in self._stage.plugin.outputs or port in self._emitted:
            raise WorkflowError(f"Unexpected or duplicate output {port!r}")
        if not set(parents) <= self._emitted:
            raise WorkflowError("Output must refer only to sealed sibling outputs")
        output = self._stage.plugin.outputs[port]
        inputs = tuple(ref for ref in self._stage.inputs.values() if not ref.startswith("$"))
        sibling_refs = tuple(f"{self._stage.id}.{name}" for name in parents)
        lineage = tuple(dict.fromkeys(self._evidence + inputs + sibling_refs))
        return (
            f"{self._stage.id}.{port}", f"stages/{self._stage.id}/{output.filename}",
            {"kind": output.kind, "purpose": output.purpose, "parents": lineage},
        )

    def emit(self, port: str, data: bytes, parents: tuple[str, ...] = ()) -> None:
        if not isinstance(data, bytes):
            raise WorkflowError("Output must contain bytes")
        name, relative, metadata = self._output_binding(port, parents)
        self._store.write(name, relative, data, **metadata)
        self._emitted.add(port)

    @contextmanager
    def file_outputs(self, *ports: str) -> Iterator[dict[str, Path]]:
        """Write declared large files in a private sibling workspace, then register them in place."""
        if not ports or len(set(ports)) != len(ports):
            raise WorkflowError("File outputs require distinct declared ports")
        bindings = {port: self._output_binding(port, ()) for port in ports}
        with TemporaryDirectory(prefix=".stage-", dir=self._store.root) as temp:
            workspace = Path(temp)
            paths = {port: workspace / Path(binding[1]).name for port, binding in bindings.items()}
            yield paths
            if set(workspace.iterdir()) != set(paths.values()) or any(
                path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1 for path in paths.values()
            ):
                raise WorkflowError("Export must produce exactly the declared regular files")
            for port, path in paths.items():
                name, relative, metadata = self._output_binding(port, ())
                self._store.adopt_file(name, relative, path, **metadata)
                self._emitted.add(port)

    def _finish(self) -> None:
        if missing := set(self._stage.plugin.outputs) - self._emitted:
            raise WorkflowError(f"Missing stage outputs: {', '.join(sorted(missing))}")


class WorkflowRunner:
    """Compile typed TOML recipes and run them in fresh local evidence directories."""

    def __init__(
        self,
        plugins: Iterable[StagePlugin],
        *,
        lock_file: Path | None = None,
        implementation: Mapping[str, Path] | None = None,
    ):
        self._plugins: dict[str, StagePlugin] = {}
        for plugin in plugins:
            if not _PLUGIN.fullmatch(plugin.id) or plugin.id in self._plugins:
                raise WorkflowError(f"Invalid or duplicate plugin: {plugin.id!r}")
            if not all(_name(name) for name in (*plugin.inputs, *plugin.outputs)) or not plugin.outputs:
                raise WorkflowError(f"Invalid ports on {plugin.id!r}")
            filenames = set()
            for output in plugin.outputs.values():
                path = Path(output.filename)
                if len(path.parts) != 1 or path.name != output.filename or path.name == ".." or path.name in filenames:
                    raise WorkflowError(f"Invalid or duplicate output filename on {plugin.id!r}")
                if not output.kind or not output.purpose:
                    raise WorkflowError(f"Untyped output on {plugin.id!r}")
                filenames.add(path.name)
            self._plugins[plugin.id] = StagePlugin(
                plugin.id, dict(plugin.inputs), dict(plugin.outputs), plugin.parse_config, plugin.execute,
            )
        self._lock_file = lock_file
        self._implementation = dict(implementation or {})

    def plugins(self) -> list[dict]:
        return [_describe(self._plugins[name]) for name in sorted(self._plugins)]

    def _compile(self, data: bytes) -> tuple[dict, list[_Stage]]:
        try:
            spec = tomllib.loads(data.decode("utf-8"))
        except (UnicodeError, tomllib.TOMLDecodeError) as error:
            raise WorkflowError(f"Invalid TOML recipe: {error}") from error
        if set(spec) != {"version", "name", "inputs", "stages", "outputs"}:
            raise WorkflowError("Recipe requires exactly version, name, inputs, stages and outputs")
        if type(spec["version"]) is not int or spec["version"] != 1 or not _name(spec["name"]):
            raise WorkflowError("Recipe needs version 1 and a valid name")
        external = _table(spec["inputs"], "Recipe inputs")
        if not all(_name(name) and isinstance(kind, str) and kind for name, kind in external.items()):
            raise WorkflowError("Recipe inputs require valid names and purpose-specific kinds")
        if not isinstance(spec["stages"], list) or not spec["stages"]:
            raise WorkflowError("Recipe requires one or more stages")

        stages = {}
        for raw in spec["stages"]:
            stage = _table(raw, "Stage")
            if set(stage) != {"id", "plugin", "inputs", "config"}:
                raise WorkflowError("Each stage requires exactly id, plugin, inputs and config")
            stage_id = stage["id"]
            if not _name(stage_id) or stage_id in stages:
                raise WorkflowError(f"Invalid or duplicate stage {stage_id!r}")
            plugin_id = stage["plugin"]
            if not isinstance(plugin_id, str) or plugin_id not in self._plugins:
                raise WorkflowError(f"Unknown plugin {plugin_id!r} for stage {stage_id}")
            plugin = self._plugins[plugin_id]
            inputs = _table(stage["inputs"], f"{stage_id} inputs")
            if set(inputs) != set(plugin.inputs) or not all(isinstance(ref, str) for ref in inputs.values()):
                raise WorkflowError(f"{stage_id} requires exactly these inputs: {', '.join(plugin.inputs)}")
            try:
                config = plugin.parse_config(_table(stage["config"], f"{stage_id} config"))
                config = _table(config, f"{stage_id} resolved config")
                json_bytes(config)
            except (TypeError, ValueError) as error:
                raise WorkflowError(f"Invalid config for {stage_id}: {error}") from error
            stages[stage_id] = _Stage(stage_id, plugin, inputs, config)

        graph = {stage_id: set() for stage_id in stages}
        used_sources = set()
        for stage in stages.values():
            for name, ref in stage.inputs.items():
                port = stage.plugin.inputs[name]
                if port.external:
                    if not ref.startswith("$") or external.get(ref[1:]) != port.kind:
                        raise WorkflowError(f"{stage.id}.{name} requires an external {port.kind} binding")
                    used_sources.add(ref[1:])
                    continue
                parent, separator, name_out = ref.partition(".")
                if not separator or parent not in stages or name_out not in stages[parent].plugin.outputs:
                    raise WorkflowError(f"{stage.id}.{name} has unknown artifact {ref!r}")
                output = stages[parent].plugin.outputs[name_out]
                if port.kind != output.kind or (port.purpose is not None and port.purpose != output.purpose):
                    raise WorkflowError(f"{stage.id}.{name} rejects the kind or purpose of {ref}")
                graph[stage.id].add(parent)
        if used_sources != set(external):
            raise WorkflowError("All declared external inputs must be used")

        outputs = _table(spec["outputs"], "Recipe outputs")
        if not outputs:
            raise WorkflowError("Recipe must identify at least one result artifact")
        for name, ref in outputs.items():
            if not _name(name) or not isinstance(ref, str):
                raise WorkflowError("Result artifacts need a valid name and a stage output reference")
            stage_id, separator, output = ref.partition(".")
            if not separator or stage_id not in stages or output not in stages[stage_id].plugin.outputs:
                raise WorkflowError(f"Unknown result artifact {ref!r}")
        try:
            order = list(TopologicalSorter({key: sorted(parents) for key, parents in graph.items()}).static_order())
        except CycleError as error:
            raise WorkflowError(f"Dependency cycle: {' → '.join(error.args[1])}") from error
        resolved = [stages[key] for key in order]
        plan = {
            "version": 1,
            "name": spec["name"], "recipe_sha256": sha256(data),
            "inputs": external, "outputs": outputs,
            "stages": [
                {"id": stage.id, "plugin": stage.plugin.id, "inputs": stage.inputs, "config": stage.config,
                 "outputs": _describe(stage.plugin)["outputs"]}
                for stage in resolved
            ],
        }
        return plan, resolved

    def plan(self, recipe: Path) -> dict:
        plan, _ = self._compile(recipe.read_bytes())
        return plan

    def run(self, recipe: Path, *, inputs: Mapping[str, Path], output: Path) -> RunResult:
        recipe_data = recipe.read_bytes()
        plan, stages = self._compile(recipe_data)
        if set(inputs) != set(plan["inputs"]):
            raise WorkflowError(f"Required external bindings: {', '.join(sorted(plan['inputs']))}")
        sources = {name: Path(path).resolve(strict=True) for name, path in inputs.items()}
        lock_data = self._lock_file.read_bytes() if self._lock_file else None
        implementation = {name: sha256(path.read_bytes()) for name, path in self._implementation.items()}

        store = LocalArtifacts(output)
        store.write("recipe", "recipe.toml", recipe_data, kind="toml", purpose="configuration")
        store.write("execution_plan", "execution-plan.json", json_bytes(plan), kind="json",
                    purpose="configuration", parents=("recipe",))
        evidence = ("recipe", "execution_plan")
        if lock_data is not None:
            store.write("dependency_lock", "uv.lock", lock_data, kind="lock", purpose="environment")
            evidence += ("dependency_lock",)
        if implementation:
            store.write("implementation", "implementation.json", json_bytes(implementation), kind="json",
                        purpose="evidence")
            evidence += ("implementation",)

        for stage in stages:
            try:
                io = StageIO(stage, store, sources, evidence)
                stage.plugin.execute(io, stage.config)
                io._finish()
            except Exception as error:
                raise WorkflowError(f"Stage {stage.id!r} ({stage.plugin.id}) failed: {error}") from error
        if self._lock_file and lock_data != self._lock_file.read_bytes():
            raise WorkflowError("The dependency lock changed during the run")
        if any(implementation[name] != sha256(path.read_bytes()) for name, path in self._implementation.items()):
            raise WorkflowError("The recorded plugin implementation changed during the run")
        manifest = store.seal({
            "phase": "workflow", "python": platform.python_version(), "machine": platform.machine(),
            "system": platform.system(),
        })
        paths = {name: store.root / store.artifacts[ref]["path"] for name, ref in plan["outputs"].items()}
        return RunResult(manifest, paths)
