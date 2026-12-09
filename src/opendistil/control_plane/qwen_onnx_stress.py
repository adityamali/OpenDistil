"""Import an audited ONNX artifact and collect per-process CPU memory peaks."""

import json
import os
import re
import subprocess
from tempfile import TemporaryFile
from time import monotonic, sleep

from opendistil.contracts.qwen3_workflow import file_sha256
from opendistil.control_plane.qwen_edge_workflow import _ONNX, _checked_file, _payload
from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config


_RAM_LIMIT = 1_000_000_000
_SIZE_LIMIT = 600_000_000
_THREAD_ENV = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")


def _admission_config(raw: dict) -> dict:
    if set(raw) != {"manifest_sha256", "audit_sha256"} or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in raw.values()
    ):
        raise ValueError("Bind the exact manifest and audit SHA-256 digests")
    return raw


def _admit(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_gguf import _clone_file

    root = io.source("candidate")
    path = _checked_file(root, "manifest.json")
    audit = io.source("audit")
    if file_sha256(path) != config["manifest_sha256"] or file_sha256(audit) != config["audit_sha256"]:
        raise ValueError("ONNX source manifest or audit does not match the configured digest")
    verdict = json.loads(audit.read_bytes())
    if (verdict["auditor"], verdict["verdict"], verdict["candidate_manifest_sha256"]) != (
        "A5", "PASS", config["manifest_sha256"],
    ):
        raise ValueError("Source ONNX export lacks a matching A5 PASS")
    records = json.loads(path.read_bytes())["artifacts"]
    sources = {}
    for port, name in _ONNX.items():
        record = records[f"onnx.{port}"]
        if (record["kind"], record["purpose"], record["path"]) != (
            f"qwen3.onnx.{port}.v1", "runtime_payload", f"stages/onnx/{name}",
        ):
            raise ValueError(f"Unexpected source ONNX payload port {port}")
        sources[port] = _checked_file(root, record["path"])
    inventory = _payload(sources)
    audited = verdict["runtimes"]["onnx"]
    recorded = {name: {key: records[f"onnx.{port}"][key] for key in ("bytes", "sha256")} for port, name in _ONNX.items()}
    if inventory != recorded or inventory != audited["files"]:
        raise ValueError("ONNX bundle differs from the audited inventory")
    if inventory != verdict["runtimes"]["onnx"]["files"] or any(
        info != {key: records[f"onnx.{port}"][key] for key in ("sha256", "bytes")}
        for port, name in _ONNX.items() for info in (inventory[name],)
    ):
        raise ValueError("The ONNX payload differs from the sealed manifest or A5 audit")
    with io.file_outputs(*_ONNX) as outputs:
        for port, source in sources.items():
            _clone_file(source, outputs[port])
        if _payload(outputs) != inventory:
            raise ValueError("Cloned ONNX bundle differs from its source")
    export = records["onnx.receipt"]
    source_receipt = _checked_file(root, export["path"])
    if file_sha256(source_receipt) != export["sha256"] or export["sha256"] != audited["export_receipt_sha256"]:
        raise ValueError("Source ONNX export receipt differs from the A5 audit")
    exported = json.loads(source_receipt.read_bytes())
    io.emit("receipt", json_bytes({**config, "files": inventory, "artifact_bytes": sum(x["bytes"] for x in inventory.values()),
                                  "fused_base_sha256": exported["exporter"]["fused_base_sha256"],
                                  "runtime_files": audited["native_replay"]["native_runtime_libraries"]}),
            parents=tuple(_ONNX))


def _bundle_inputs(io: StageIO) -> tuple[dict, dict]:
    receipt = json.loads(io.read("receipt"))
    inputs = {port: io.input_file(port) for port in _ONNX}
    if (not set(map(io.input_id, _ONNX)) <= set(io.input_parents("receipt"))
            or len({path.parent for path in inputs.values()}) != 1 or _payload(inputs) != receipt["files"]):
        raise ValueError("Stage must use the exact ONNX payload bound to its receipt")
    return receipt, inputs


def _build_fp16storage(io: StageIO, _config: dict) -> None:
    from opendistil.edge_compiler.qwen_onnx_fp16storage import export_onnx_fp16storage

    _export_storage(io, export_onnx_fp16storage)


def _residual_config(config: dict) -> dict:
    from opendistil.edge_compiler.qwen_onnx_residualkv import _selection

    if set(config) != {"layers"} or not isinstance(config["layers"], list):
        raise ValueError("Specify one or two residual cache layers")
    return {"layers": list(_selection(tuple(config["layers"])))}


def _build_residualkv(io: StageIO, config: dict) -> None:
    from functools import partial

    from opendistil.edge_compiler.qwen_onnx_residualkv import export_onnx_residualkv

    _export_storage(io, partial(export_onnx_residualkv, layers=tuple(config["layers"])))


def _export_storage(io: StageIO, export_bundle) -> None:
    source, inputs = _bundle_inputs(io)
    tools = io.source("edge_tools") / "onnx"
    with io.file_outputs(*_ONNX) as paths:
        export = export_bundle(inputs["model"].parent, tools, paths["model"].parent)
        files = _payload(paths)
    io.emit("receipt", json_bytes({
        "manifest_sha256": source["manifest_sha256"], "audit_sha256": source["audit_sha256"],
        "source_receipt_sha256": io.digest("receipt"), "files": files,
        "fused_base_sha256": source["fused_base_sha256"],
        "artifact_bytes": sum(record["bytes"] for record in files.values()), "runtime_files": source["runtime_files"],
        "exporter": export,
    }), parents=tuple(_ONNX))


def _series_config(raw: dict) -> dict:
    ranges = {"context": (2, 2048), "threads": (1, 16), "auxiliary_threads": (1, 16),
              "prefill_chunk": (1, 512), "repeats": (1, 10)}
    if set(raw) != {*ranges, "decode_tokens", "mapped_weights"}:
        raise ValueError("Specify context, runtime and auxiliary threads, prefill chunk, repetitions, decode lengths, and mapped weights")
    for key, (low, high) in ranges.items():
        if type(raw[key]) is not int or not low <= raw[key] <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    sizes = raw["decode_tokens"]
    if (type(raw["mapped_weights"]) is not bool or not isinstance(sizes, list) or not 1 <= len(sizes) <= 8
            or any(type(size) is not int or not 1 <= size < raw["context"] for size in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("Expected a boolean mapped_weights and unique decode lengths below context")
    return raw


def _measure_process(command: list[str], env: dict) -> dict:
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        start = monotonic()
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        timed_out = False
        while True:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
            if pid:
                break
            if monotonic() - start >= 180:
                timed_out = True
                child.kill()
                pid, status, usage = os.wait4(child.pid, 0)
                break
            sleep(0.025)
        child.returncode = os.waitstatus_to_exitcode(status)
        result = {"pid": pid, "exit_code": child.returncode, "timed_out": timed_out,
                  "peak_rss_bytes": usage.ru_maxrss, "wall_seconds": monotonic() - start}
        if child.returncode == 0:
            stdout.seek(0)
            try:
                result["observation"] = json.load(stdout)
            except ValueError:
                result["error"] = "Runtime returned no valid JSON evidence"
        else:
            stderr.seek(0)
            result["error"] = stderr.read().decode(errors="replace")[-1500:]
        return result


def _profile(io: StageIO, config: dict) -> None:
    from opendistil.edge_compiler.qwen_onnx import _child_env, _tool_dir

    receipt, inputs = _bundle_inputs(io)
    tools = _tool_dir(io.source("edge_tools") / "onnx")
    python, env = _child_env(tools)
    ort_root = python.parent.parent / "lib/python3.12/site-packages/onnxruntime/capi"
    runtime_files = {name: (ort_root if name.startswith("libonnxruntime.") else tools / "onnxruntime_genai") / name
                     for name in receipt["runtime_files"]}
    if _payload(runtime_files) != receipt["runtime_files"]:
        raise ValueError("Native ONNX Runtime files differ from the audited installation")
    env.pop("ORT_LIB_PATH", None)
    runtime_environment = {name: str(config["auxiliary_threads"]) for name in _THREAD_ENV}
    env.update(runtime_environment)
    target = inputs["model"].parent
    standard = [str(python), "-m", "opendistil.control_plane.onnx_stress_worker", str(target), str(config["context"])]
    samples = []
    for repeat in range(1, config["repeats"] + 1):
        for decode in config["decode_tokens"]:
            suffix = [str(decode), str(config["threads"]), str(config["prefill_chunk"]), str(int(config["mapped_weights"]))]
            sample = _measure_process(standard + suffix, env)
            observation = sample.get("observation", {})
            sample["valid"] = (sample["exit_code"] == 0 and not sample["timed_out"] and sample["peak_rss_bytes"] > 0
                               and observation.get("pid") == sample["pid"] and observation.get("device_type") == "CPU"
                               and observation.get("prompt_tokens") == config["context"] - decode
                               and observation.get("generated_tokens") == decode
                               and observation.get("last_committed_position") == config["context"] - 1)
            samples.append({"repeat": repeat, "requested_decode_tokens": decode, "command": standard + suffix, **sample})
    worst = max(sample["peak_rss_bytes"] for sample in samples)
    over = sum(sample["peak_rss_bytes"] >= _RAM_LIMIT for sample in samples)
    valid = sum(sample["valid"] for sample in samples)
    io.emit("report", json_bytes({
        "source_manifest_sha256": receipt["manifest_sha256"], "source_audit_sha256": receipt["audit_sha256"],
        "artifact_bytes": receipt["artifact_bytes"], "files": receipt["files"], "config": config,
        "runtime_files": receipt["runtime_files"], "bundle_receipt_sha256": io.digest("receipt"),
        "runtime_environment": runtime_environment,
        "backend": "onnxruntime-genai", "provider": "CPUExecutionProvider", "platform": "Darwin arm64",
        "peak_source": "wait4.ru_maxrss byte high-water mark of each fresh runtime process",
        "rss_limit_bytes_exclusive": _RAM_LIMIT, "worst_peak_rss_bytes": worst,
        "invalid_samples": len(samples) - valid, "samples_at_or_above_limit": over,
        "passed": valid == len(samples) and over == 0 and receipt["artifact_bytes"] <= _SIZE_LIMIT,
        "samples": samples,
    }))


def plugins() -> tuple[StagePlugin, ...]:
    payload = {port: Output(f"qwen3.onnx.{port}.v1", name, "runtime_payload") for port, name in _ONNX.items()}
    payload["receipt"] = Output("qwen3.onnx.audited_bundle.v1", "bundle.json", "evidence")
    native_inputs = {port: Port(output.kind, purpose=output.purpose) for port, output in payload.items()}
    native_inputs["edge_tools"] = Port("qwen3.edge_tools.v1", external=True)
    return (
        StagePlugin("import.qwen3_onnx_audited.v1", {"candidate": Port("qwen3.edge_run.v1", external=True),
                    "audit": Port("qwen3.edge_audit.v1", external=True)}, payload, _admission_config, _admit),
        StagePlugin("export.qwen3_onnx_fp16storage.v1", native_inputs, payload, no_config, _build_fp16storage),
        StagePlugin("export.qwen3_onnx_residualkv.v1", native_inputs, payload, _residual_config, _build_residualkv),
        StagePlugin("profile.qwen3_onnx_cpu_series.v1", native_inputs,
                    {"report": Output("qwen3.onnx.stress_report.v1", "profile-series.json", "evidence")}, _series_config, _profile),
    )
