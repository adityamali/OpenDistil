"""Local OpenDistil recipe API. Register Python stages explicitly to extend it."""

from pathlib import Path
from opendistil.control_plane.application import inspect_run, run_scorecards

from opendistil.platform.workflow import Output, Port, RunResult, StageIO, StagePlugin, WorkflowError, WorkflowRunner

__all__ = [
    "Output", "Port", "RunResult", "StageIO", "StagePlugin", "WorkflowError", "WorkflowRunner", "WORKFLOW_PROFILES",
    "bundled_recipe", "local_workflows", "inspect_run", "run_scorecards",
]

_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parents[1]
_RESOURCES = _PACKAGE / "_release"
_INSTALLED = _RESOURCES.is_dir()
WORKFLOW_PROFILES = ("image-cpu",) if _INSTALLED else ("image-cpu", "qwen-mlx")
_RECIPES = {
    "optdigits-supervised": "optdigits_workflow_supervised.toml",
    "optdigits-kd": "optdigits_workflow_kd.toml",
}
_FILES = (
    "src/opendistil/control_plane/application.py", "src/opendistil/control_plane/http.py",
    "pyproject.toml", "src/opendistil/__main__.py", "src/opendistil/sdk.py",
    "src/opendistil/platform/workflow.py", "src/opendistil/platform/local_artifacts.py",
    "src/opendistil/contracts/dense_classifier.py",
    "src/opendistil/dataset_factory/optdigits.py", "src/opendistil/dataset_factory/optdigits_workflow.py",
    "src/opendistil/distill_engine/dense_classifier.py", "src/opendistil/distill_engine/dense_workflow.py",
    "src/opendistil/edge_compiler/dense_classifier_onnx.py", "src/opendistil/edge_compiler/dense_workflow.py",
    "src/opendistil/eval_harness/image_classification.py", "src/opendistil/control_plane/workflow_plugins.py",
)
_QWEN_FILES = (
    "environments/cabin/pyproject.toml", "pyproject.toml", "uv.lock", "src/opendistil/__main__.py",
    "src/opendistil/sdk.py",
    "src/opendistil/platform/workflow.py", "src/opendistil/platform/local_artifacts.py",
    "src/opendistil/contracts/qwen3_workflow.py", "src/opendistil/dataset_factory/cabin_workflow.py",
    "src/opendistil/teacher_gateway/qwen3_workflow.py", "src/opendistil/teacher_gateway/qwen3_tokenizer.py",
    "src/opendistil/teacher_gateway/qwen3_cabin_sources.json",
    "src/opendistil/distill_engine/qwen3_workflow.py", "src/opendistil/distill_engine/cabin_mlx.py",
    "src/opendistil/distill_engine/cabin_mlx_replay.py", "src/opendistil/control_plane/qwen_workflow_plugins.py",
    "src/opendistil/control_plane/qwen_edge_workflow.py",
    "src/opendistil/control_plane/qwen_onnx_stress.py", "src/opendistil/control_plane/onnx_stress_worker.py",
    "src/opendistil/edge_compiler/qwen_gguf.py", "src/opendistil/edge_compiler/qwen_onnx.py",
    "src/opendistil/edge_compiler/qwen_onnx_fp16storage.py",
    "src/opendistil/edge_compiler/qwen_onnx_residualkv.py",
    "src/opendistil/edge_compiler/qwen_gguf_profile.py",
    "src/opendistil/tasks/cabin/contract.py", "src/opendistil/tasks/cabin/preflight.py",
    "src/opendistil/tasks/cabin/validation.py",
)


def bundled_recipe(name: str) -> Path:
    """Locate a shipped example recipe by its public name."""
    if name not in _RECIPES:
        raise WorkflowError(f"Unknown bundled recipe {name!r}")
    root = _RESOURCES if _INSTALLED else _ROOT
    return root / "recipes" / _RECIPES[name]


def local_workflows(profile: str = "image-cpu") -> WorkflowRunner:
    """Create the stock, allowlisted local runner used by the CLI."""
    if profile == "qwen-mlx":
        if _INSTALLED:
            raise WorkflowError("The qwen-mlx profile requires the source checkout and its cabin environment")
        from opendistil.control_plane.qwen_edge_workflow import plugins as edge_plugins
        from opendistil.control_plane.qwen_onnx_stress import plugins as onnx_stress_plugins
        from opendistil.control_plane.qwen_workflow_plugins import evaluation_plugins
        from opendistil.dataset_factory.cabin_workflow import plugins as corpus_plugins
        from opendistil.distill_engine.qwen3_workflow import plugins as training_plugins
        from opendistil.teacher_gateway.qwen3_workflow import plugins as model_plugins

        return WorkflowRunner(
            corpus_plugins() + model_plugins() + training_plugins() + evaluation_plugins() + edge_plugins()
            + onnx_stress_plugins(),
            lock_file=_ROOT / "environments/cabin/uv.lock",
            implementation={name: _ROOT / name for name in _QWEN_FILES},
        )
    if profile != "image-cpu":
        raise WorkflowError(f"Unknown workflow profile {profile!r}")
    from opendistil.control_plane.workflow_plugins import evaluation_plugins
    from opendistil.dataset_factory.optdigits_workflow import plugins as data_plugins
    from opendistil.distill_engine.dense_workflow import plugins as training_plugins
    from opendistil.edge_compiler.dense_workflow import plugins as export_plugins

    if _INSTALLED:
        implementation = {
            name: _PACKAGE / name.removeprefix("src/opendistil/") for name in _FILES if name.startswith("src/")
        }
        implementation["pyproject.toml"] = _RESOURCES / "pyproject.toml"
        lock_file = _RESOURCES / "uv.lock"
    else:
        implementation = {name: _ROOT / name for name in _FILES}
        lock_file = _ROOT / "uv.lock"
    return WorkflowRunner(
        data_plugins() + training_plugins() + export_plugins() + evaluation_plugins(),
        lock_file=lock_file,
        implementation=implementation,
    )
