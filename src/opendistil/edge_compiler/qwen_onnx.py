"""Pinned ONNX Runtime GenAI export and CPU profiling for Qwen3 LoRA."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from opendistil.contracts.qwen3_workflow import file_sha256
from opendistil.edge_compiler.qwen_gguf import _write_fused_snapshot


_ROOT = Path(__file__).resolve().parents[3]
_GENAI = "0.20.0"
_GENAI_ARM64_WHEEL_SHA256 = "7732173c0736c45ccbe3f11ba0a8b629f94965e90e11599650a6cea4f4ef4d54"
_ONNX_IR = "1.1.0"
_ORT = "1.32.0"
_TORCH = "2.11.0"
_LIBRARY_FILES = (
    "model.onnx", "model.onnx.data", "genai_config.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
)
_BUILDER_OPTIONS = (
    "embedding_quant_type=int4", "shared_embeddings=true", "prune_lm_head=true",
    "hf_token=false", "hf_remote=false",
)
_MIN_FREE_BYTES = 600_000_000 + 64 * 1024**2
_PREFILL_CHUNK = 128
_PROFILE_TEXT = "OpenDistil measures CPU inference with a bounded context."


def _tool_dir(path: Path) -> Path:
    resolved = Path(path).resolve(strict=True)
    package = resolved / f"onnxruntime_genai-{_GENAI}.dist-info" / "RECORD"
    if not package.is_file():
        raise ValueError(f"Install onnxruntime-genai=={_GENAI} into {resolved}")
    return resolved


def _child_env(tools: Path, *, exporting: bool = False) -> tuple[Path, dict[str, str]]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("The pinned Qwen ONNX tool profile requires Darwin ARM64")
    core = _ROOT / ".venv"
    python = core / "bin/python"
    paths = [tools, _ROOT / "src"]
    if exporting:
        python = _ROOT / "environments/cabin/.venv/bin/python"
        paths.extend((
            tools / "onnxruntime_genai/models", tools.parent / "onnx-builder-deps",
            core / "lib/python3.12/site-packages",
            _ROOT / ".opendistil/tools/llama-b12957/python",
        ))
    if not python.is_file():
        raise FileNotFoundError(f"Missing pinned Qwen ONNX Python environment: {python}")
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYLD_")}
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
    )
    return python, env


def _run(arguments: list[str], env: dict[str, str], step: str) -> str:
    result = subprocess.run(arguments, env=env, capture_output=True, text=True, timeout=900)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{step} failed ({result.returncode}): {detail[-4500:]}")
    return result.stdout


def _probe_command(tools: Path, action: str, directory: Path, *arguments: str) -> dict:
    python, env = _child_env(tools)
    command = [str(python), "-m", "opendistil.edge_compiler.qwen_onnx", action, str(directory), *arguments]
    data = json.loads(_run(command, env, f"Qwen ONNX {action}"))
    return {**data, "command": command}


def export_onnx(base_dir: Path, adapter_dir: Path, tool_dir: Path, output_dir: Path) -> dict:
    """Build a complete INT4 GenAI package from a copy-on-write BF16 merge."""
    base = Path(base_dir).resolve(strict=True)
    adapter = Path(adapter_dir).resolve(strict=True)
    tools = _tool_dir(tool_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() or (output / name).is_symlink() for name in _LIBRARY_FILES):
        raise FileExistsError(f"ONNX runtime payload already exists in {output}")
    if shutil.disk_usage(output).free < _MIN_FREE_BYTES:
        raise OSError(f"Qwen ONNX conversion needs {_MIN_FREE_BYTES} free bytes on its output volume")
    python, env = _child_env(tools, exporting=True)
    builder = tools / "onnxruntime_genai/models/builder.py"
    version_probe = (
        "from importlib.metadata import version; "
        "import json, torch, onnx_ir; "
        "print(json.dumps({name: version(name) for name in "
        "['onnxruntime-genai','onnxruntime','onnx-ir','torch','transformers','numpy']}))"
    )
    versions = json.loads(_run([str(python), "-c", version_probe], env, "Qwen ONNX builder prerequisites"))
    expected = {"onnxruntime-genai": _GENAI, "onnxruntime": _ORT, "onnx-ir": _ONNX_IR, "torch": _TORCH}
    if any(versions[name] != version for name, version in expected.items()):
        raise ValueError(f"Qwen ONNX builder requires pinned versions {expected}, observed {versions}")

    with TemporaryDirectory(prefix=".qwen-onnx-", dir=output) as scratch:
        work = Path(scratch).resolve()
        snapshot = work / "fused"
        snapshot.mkdir()
        changes = _write_fused_snapshot(base, adapter, snapshot)
        fused_sha256 = file_sha256(snapshot / "model.safetensors")
        package = work / "bundle"
        command = [
            str(python), str(builder), "-i", str(snapshot), "-o", str(package),
            "-c", str(work / "cache"), "-p", "int4", "-e", "cpu", "--extra_options", *_BUILDER_OPTIONS,
        ]
        _run(command, env, "Pinned ORT GenAI INT4 builder")
        if {path.name for path in package.iterdir()} != set(_LIBRARY_FILES):
            raise ValueError("ORT GenAI emitted a different file layout than the registered Qwen ONNX recipe")
        inspection = _probe_command(tools, "inspect", package)
        for name in _LIBRARY_FILES:
            os.link(package / name, output / name)
    return {
        "format": "onnxruntime-genai", "precision": "INT4", "target_provider": "CPUExecutionProvider",
        "versions": versions, "builder_sha256": file_sha256(builder),
        "macos_arm64_wheel_sha256": _GENAI_ARM64_WHEEL_SHA256,
        "fused_base_sha256": fused_sha256, "merged_changed_elements": changes,
        "merge_method": "apfs_clone_bf16_mlx_lora_fusion", "builder_options": list(_BUILDER_OPTIONS),
        "builder_command": command, "graph": inspection,
    }


def profile_onnx(model_dir: Path, tool_dir: Path, context: int, threads: int) -> dict:
    """Measure CPU generation at the requested token context in a fresh process."""
    if type(context) is not int or not 2 <= context <= 2048 or type(threads) is not int or threads < 1:
        raise ValueError("Expected context 2 through 2048 and a positive CPU thread count")
    model = Path(model_dir).resolve(strict=True)
    return _probe_command(_tool_dir(tool_dir), "profile", model, str(context), str(threads))


def _inspect(directory: Path) -> dict:
    from collections import Counter

    import onnx

    if any(not (directory / name).is_file() for name in _LIBRARY_FILES):
        raise ValueError("Missing file in the Qwen ONNX Runtime GenAI bundle")
    document = json.loads((directory / "genai_config.json").read_bytes())
    decoder = document["model"]["decoder"]
    if document["model"]["type"] != "qwen3" or decoder["filename"] != "model.onnx":
        raise ValueError("The bundle does not describe the Qwen3 ONNX decoder")
    graph = onnx.load_model(directory / "model.onnx", load_external_data=False).graph
    ops = Counter((node.domain, node.op_type) for node in graph.node)
    bit_widths = Counter(
        attr.i for node in graph.node if node.op_type == "MatMulNBits" for attr in node.attribute if attr.name == "bits"
    )
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    producers = {name: node for node in graph.node for name in node.output}
    quantized_embeddings = set()
    shared_embeddings = set()
    for node in graph.node:
        if node.op_type != "GatherBlockQuantized" or not any(a.name == "bits" and a.i == 4 for a in node.attribute):
            continue
        packed = node.input[0]
        if packed in producers and producers[packed].op_type == "Reshape":
            packed = producers[packed].input[0]
        weight = initializers.get(packed)
        if weight is None or weight.data_type not in {onnx.TensorProto.UINT8, onnx.TensorProto.UINT4, onnx.TensorProto.INT4}:
            raise ValueError("The INT4 Qwen embedding operator has no packed initializer")
        quantized_embeddings.add(packed)
        if any(head.op_type == "MatMulNBits" and packed in head.input for head in graph.node):
            shared_embeddings.add(packed)
    if not bit_widths[4] or not shared_embeddings:
        raise ValueError("The Qwen graph lacks INT4 matrix multiplication or compact embedding tensors")
    external = [tensor for tensor in graph.initializer if tensor.data_location == onnx.TensorProto.EXTERNAL]
    file_size = (directory / "model.onnx.data").stat().st_size
    for tensor in external:
        entries = {item.key: item.value for item in tensor.external_data}
        offset, length = int(entries.get("offset", 0)), int(entries.get("length", 0))
        if entries.get("location") != "model.onnx.data" or offset < 0 or length <= 0 or offset + length > file_size:
            raise ValueError(f"Invalid ONNX external tensor layout for {tensor.name}")
    if not external:
        raise ValueError("The Qwen graph has no external quantized weights")
    cache_names = [
        decoder["inputs"][kind] % layer for kind in ("past_key_names", "past_value_names")
        for layer in range(decoder["num_hidden_layers"])
    ]
    graph_types = {item.name: item.type.tensor_type.elem_type for item in graph.input}
    cache_types = {graph_types[name] for name in cache_names}
    if len(cache_types) != 1:
        raise ValueError("The Qwen ONNX decoder has inconsistent KV tensor types")
    cache_type = cache_types.pop()
    return {
        "int4_matmul_nodes": bit_widths[4], "matmul_bit_width_counts": dict(bit_widths),
        "quantized_embedding_tensor_names": sorted(quantized_embeddings),
        "shared_embedding_tensor_names": sorted(shared_embeddings),
        "gather_block_quantized_nodes": ops[("com.microsoft", "GatherBlockQuantized")],
        "external_tensors": len(external), "external_weights_bytes": file_size,
        "cache_dtype": onnx.TensorProto.DataType.Name(cache_type),
        "cache_element_bytes": onnx.helper.tensor_dtype_to_np_dtype(cache_type).itemsize,
        "kv_layers": decoder["num_hidden_layers"], "kv_heads": decoder["num_key_value_heads"],
        "kv_head_size": decoder["head_size"],
    }


def _profile(directory: Path, context: int, threads: int) -> dict:
    from importlib.metadata import version
    import resource
    from time import perf_counter

    import numpy as np
    import onnxruntime_genai as og

    graph = _inspect(directory)
    config = og.Config(str(directory))
    config.clear_providers()
    config.overlay(json.dumps({"model": {"decoder": {"session_options": {
        "intra_op_num_threads": threads, "inter_op_num_threads": 1,
        "enable_cpu_mem_arena": False, "enable_mem_pattern": False,
    }}}}))
    load_start = perf_counter()
    model = og.Model(config)
    load_seconds = perf_counter() - load_start
    if str(model.device_type).lower() != "cpu":
        raise ValueError(f"Expected CPU Execution Provider, observed {model.device_type}")
    seed_tokens = np.asarray(og.Tokenizer(model).encode(_PROFILE_TEXT), dtype=np.int32)
    decode_count = min(16, max(1, context // 64))
    prompt_count = context - decode_count
    prompt = np.resize(seed_tokens, prompt_count)
    parameters = og.GeneratorParams(model)
    parameters.set_search_options(do_sample=False, batch_size=1, max_length=context + 1, min_length=context)
    generator = og.Generator(model, parameters)
    start = perf_counter()
    for index in range(0, len(prompt), _PREFILL_CHUNK):
        generator.append_tokens(prompt[index : index + _PREFILL_CHUNK])
    prefill_end = perf_counter()
    generator.generate_next_token()
    first = perf_counter()
    for _ in range(decode_count - 1):
        if generator.is_done():
            raise RuntimeError("ONNX Runtime GenAI ended before the requested context was exercised")
        generator.generate_next_token()
    last = perf_counter()
    # Materialize logits at the last sampled token to include its KV entry in the measurement.
    logits = generator.get_logits()
    full_sequence = generator.get_sequence(0)
    if len(full_sequence) != context or not np.isfinite(logits).all():
        raise RuntimeError("ONNX Runtime GenAI did not execute the exact requested context")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    return {
        "runtime": "onnxruntime-genai", "provider": "CPUExecutionProvider", "device_type": str(model.device_type),
        "versions": {name: version(name) for name in ("onnxruntime-genai", "onnxruntime", "numpy")},
        "context": context, "threads": threads, "prefill_chunk_tokens": _PREFILL_CHUNK,
        "prompt_seed_token_ids": seed_tokens.tolist(), "prompt_tokens": prompt_count, "generated_tokens": decode_count,
        "generated_token_ids": full_sequence[prompt_count:].tolist(), "final_logits_shape": list(logits.shape),
        "load_seconds": load_seconds, "prefill_seconds": prefill_end - start,
        "time_to_first_token_seconds": first - start, "decode_seconds_after_first": last - first,
        "decode_tokens_per_second": (decode_count - 1) / (last - first) if decode_count > 1 else None,
        "peak_rss_bytes": peak, "kv_cache_dtype": graph["cache_dtype"],
        "kv_cache_logical_bytes": 2 * graph["kv_layers"] * graph["kv_heads"] * graph["kv_head_size"]
        * context * graph["cache_element_bytes"],
        "configured_max_length": context + 1, "measurement": "fresh_process_peak_rss_with_chunked_prefill",
    }


if __name__ == "__main__":
    action, path, *arguments = sys.argv[1:]
    directory = Path(path)
    output = _inspect(directory) if action == "inspect" else _profile(directory, *map(int, arguments))
    print(json.dumps(output, allow_nan=False))
