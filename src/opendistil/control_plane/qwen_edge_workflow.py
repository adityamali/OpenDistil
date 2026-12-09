"""Local export and CPU profiling stages for a lineage-bound Qwen3 adapter."""

from contextlib import contextmanager
import json
from pathlib import Path
import platform
import re

from opendistil.contracts.qwen3_workflow import (
    file_sha256,
    materialized_adapter,
    verified_model_dir,
)
from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin


_GGUF = {"model": "model.gguf"}
_ONNX = {
    "model": "model.onnx",
    "weights": "model.onnx.data",
    "config": "genai_config.json",
    "tokenizer": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "chat_template": "chat_template.jinja",
}
_SIZE_BUDGET = 600_000_000
_RAM_BUDGET = 1_000_000_000
_ROOT = Path(__file__).resolve().parents[3]
_LOCKS = ("uv.lock", "environments/cabin/uv.lock")


def _export_config(config: dict) -> dict:
    if config and (set(config) != {"reuse_receipt_sha256"} or not isinstance(config["reuse_receipt_sha256"], str)
                   or not re.fullmatch(r"[0-9a-f]{64}", config["reuse_receipt_sha256"])):
        raise ValueError("Expected an exact verified export receipt SHA-256 or no export settings")
    return config


def _measure_config(config: dict) -> dict:
    if set(config) != {"context", "threads"}:
        raise ValueError("CPU profiling requires context and threads")
    if type(config["context"]) is not int or not 2 <= config["context"] <= 2048:
        raise ValueError("Context must be an integer from 2 through 2048")
    if type(config["threads"]) is not int or not 1 <= config["threads"] <= 16:
        raise ValueError("Threads must be an integer from 1 through 16")
    return config


@contextmanager
def _adapter_inputs(io: StageIO):
    base_id = io.input_id("base")
    adapter_id = io.input_id("adapter")
    config_id = io.input_id("adapter_config")
    parents = io.input_parents("adapter_config")
    if config_id.split(".")[0] != adapter_id.split(".")[0] or adapter_id not in parents:
        raise ValueError("Expected the fitted adapter and its own config")
    if base_id not in parents or base_id not in io.input_parents("adapter"):
        raise ValueError("The fitted adapter does not belong to this base")
    base = json.loads(io.read("base"))
    base_dir = verified_model_dir(base)
    with materialized_adapter(io.read("adapter"), io.read("adapter_config")) as adapter_dir:
        yield base_dir, adapter_dir, base


def _payload(paths: dict[str, Path]) -> dict:
    return {
        path.name: {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in paths.values()
    }


def _checked_file(root: Path, name: str) -> Path:
    path = root / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular registered export file: {name}")
    return path


def _verified_export(tools: Path, backend: str, identity: dict, paths: dict[str, Path], receipt_sha: str) -> dict:
    from opendistil.edge_compiler.qwen_gguf import _clone_file, verified_tool

    cache = (tools / "verified-exports" / backend).resolve(strict=True)
    receipt = _checked_file(cache, "receipt.json")
    if file_sha256(receipt) != receipt_sha:
        raise ValueError("Verified export receipt digest differs from the recipe")
    record = json.loads(receipt.read_bytes())
    if record["identity"] != identity:
        raise ValueError("Verified export was produced from different input artifacts")
    current_locks = {name: file_sha256(_ROOT / name) for name in _LOCKS}
    code = _ROOT / "src/opendistil/edge_compiler"
    implementation = {name: file_sha256(code / name) for name in {"qwen_gguf.py", f"qwen_{backend}.py"}}
    backend_tools = (tools / backend).resolve(strict=True)
    if backend == "gguf":
        command = verified_tool(backend_tools, "llama-quantize")
        tool_files = [command, backend_tools / "source.tar.gz", backend_tools / "macos-arm64.tar.gz"]
    else:
        tool_files = [backend_tools / "onnxruntime_genai/models/builder.py",
                      backend_tools / "onnxruntime_genai-0.20.0.dist-info/RECORD"]
    if (record["tool_files"] != {str(path.relative_to(backend_tools)): file_sha256(path) for path in tool_files}
            or record["locks"] != current_locks or record["implementation"] != implementation):
        raise ValueError("Verified export toolchain or implementation is different from the approved receipt")
    for label in ("producer", "audit"):
        if file_sha256(_checked_file(cache, f"{label}.json")) != record[f"{label}_sha256"]:
            raise ValueError(f"Verified export {label} receipt changed")
    producer = json.loads((cache / "producer.json").read_bytes())
    audit = json.loads((cache / "audit.json").read_bytes())
    audit_files = {"model.gguf": audit["gguf"]["payload"]} if backend == "gguf" else audit["onnx"]["files"]
    fusion = audit["gguf"]["fused_weight_reconstruction"]
    if (producer["identity"] != identity or producer["files"] != record["files"]
            or producer["exporter"] != record["exporter"] or producer["fusion"] != fusion
            or audit["auditor"] != "A5" or audit["verdict"] != "PASS" or audit_files != record["files"]
            or any(audit["assets"].get(key) != value for key, value in identity.items() if key.endswith("_sha256"))):
        raise ValueError("Verified export receipts do not attest the exact cached payload and training inputs")
    source_dir = cache / "payload"
    expected_names = {path.name for path in paths.values()}
    if source_dir.resolve(strict=True) != source_dir or {file.name for file in source_dir.iterdir()} != expected_names:
        raise ValueError("Verified export payload layout is different from the registered format")
    source = {port: _checked_file(source_dir, target.name) for port, target in paths.items()}
    if _payload(source) != record["files"]:
        raise ValueError("Verified export files changed before cloning")
    for port, path in source.items():
        _clone_file(path, paths[port])
    if _payload(paths) != record["files"]:
        raise ValueError("Cloned export differs from the verified payload")
    return record["exporter"]


def _export(io: StageIO, config: dict, files: dict[str, str], backend: str, export) -> None:
    tools = io.source("tools")
    cache_sha = config.get("reuse_receipt_sha256")
    with _adapter_inputs(io) as (base_dir, adapter_dir, base), io.file_outputs(*files) as paths:
        identity = {
            "backend": backend,
            "precision": "Q4_K_M" if backend == "gguf" else "INT4",
            "base_ref_sha256": io.digest("base"),
            "base_weights_sha256": base["weight_sha256"],
            "adapter_sha256": io.digest("adapter"),
            "adapter_config_sha256": io.digest("adapter_config"),
        }
        destination = paths["model"] if backend == "gguf" else paths["model"].parent
        metadata = (_verified_export(tools, backend, identity, paths, cache_sha) if cache_sha
                    else export(base_dir, adapter_dir, tools / backend, destination))
        payload = _payload(paths)
    io.emit("receipt", json_bytes({
        **identity,
        "mode": "verified_export_reuse" if cache_sha else "fresh_export",
        "reuse_receipt_sha256": cache_sha,
        "files": payload,
        "artifact_bytes": sum(item["bytes"] for item in payload.values()),
        "exporter": metadata,
    }), parents=tuple(files))


def _export_gguf(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_gguf import export_gguf

    _export(io, config, _GGUF, "gguf", export_gguf)


def _export_onnx(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_onnx import export_onnx

    _export(io, config, _ONNX, "onnx", export_onnx)


def _profile(io: StageIO, config: dict, files: dict[str, str], backend: str, profile) -> None:
    receipt = json.loads(io.read("receipt"))
    if receipt["backend"] != backend or not set(map(io.input_id, files)) <= set(io.input_parents("receipt")):
        raise ValueError("Profile must consume the exact files sealed by the export receipt")
    paths = {port: io.input_file(port) for port in files}
    if len({path.parent for path in paths.values()}) != 1 or _payload(paths) != receipt["files"]:
        raise ValueError("Runtime bundle differs from the sealed export")
    target = paths["model"] if backend == "gguf" else paths["model"].parent
    metrics = profile(target, io.source("tools") / backend, config["context"], config["threads"])
    peak = metrics["peak_rss_bytes"]
    if type(peak) is not int or peak <= 0:
        raise ValueError("Runtime did not report a process peak RSS")
    if metrics["prompt_tokens"] + metrics["generated_tokens"] != config["context"]:
        raise ValueError("Runtime did not exercise the requested total context")
    size = receipt["artifact_bytes"]
    io.emit("report", json_bytes({
        "backend": backend,
        "precision": receipt["precision"],
        "export_receipt_sha256": io.digest("receipt"),
        "files": receipt["files"],
        "artifact_bytes": size,
        "profile": "local-cpu",
        "system": platform.system(),
        "machine": platform.machine(),
        **config,
        "metrics": metrics,
        "budgets": {
            "artifact_bytes": _SIZE_BUDGET, "peak_rss_bytes": _RAM_BUDGET,
            "artifact_pass": size <= _SIZE_BUDGET, "peak_rss_pass": peak <= _RAM_BUDGET,
        },
    }))


def _profile_gguf(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_gguf_profile import profile_gguf

    _profile(io, config, _GGUF, "gguf", profile_gguf)


def _profile_onnx(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_onnx import profile_onnx

    _profile(io, config, _ONNX, "onnx", profile_onnx)


def plugins() -> tuple[StagePlugin, ...]:
    tools = Port("qwen3.edge_tools.v1", external=True)
    common = {
        "base": Port("qwen3.base_ref.v1", purpose="model_checkpoint"),
        "adapter": Port("qwen3.lora_weights.v1", purpose="model_checkpoint"),
        "adapter_config": Port("qwen3.lora_config.v1", purpose="model_checkpoint"),
        "tools": tools,
    }
    registrations = []
    for backend, precision, files, export, profile in (
        ("gguf", "q4_k_m", _GGUF, _export_gguf, _profile_gguf),
        ("onnx", "int4", _ONNX, _export_onnx, _profile_onnx),
    ):
        package = {
            port: Output(f"qwen3.{backend}.{port}.v1", filename, "runtime_payload")
            for port, filename in files.items()
        }
        package["receipt"] = Output(f"qwen3.{backend}.export.v1", "export.json", "evidence")
        registrations.extend((
            StagePlugin(f"export.qwen3_{backend}_{precision}.v1", common, package, _export_config, export),
            StagePlugin(f"profile.qwen3_{backend}_cpu.v1", {
                **{port: Port(output.kind, purpose=output.purpose) for port, output in package.items()},
                "tools": tools,
            }, {"report": Output(f"qwen3.{backend}.profile.v1", "profile.json", "evidence")}, _measure_config, profile),
        ))
    return tuple(registrations)
