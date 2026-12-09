"""Keep the original FP32 attention math and scope its FP32 cache temporaries by layer."""

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from opendistil.contracts.qwen3_workflow import file_sha256
from opendistil.edge_compiler.qwen_gguf import _clone_file
from opendistil.edge_compiler.qwen_onnx import _child_env, _run, _tool_dir


_BASELINE = {
    "model.onnx": "c44b7a2105fbaf7a6e528b90184c4146f4e5ce06608c35cc18098fcc7491f2a5",
    "model.onnx.data": "c88463866d06d7011d1b75b2468b6a3510a53269672eab4f547a19ae84a6bd0f",
    "genai_config.json": "92e6d43fa100111666d8f0a46ce13ef443657e5ddf8e0406dd73bbf7a53d40c5",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "tokenizer_config.json": "abff6e9dcb26f8db399539ab12e87267f928044c3dad1c275712c6ed1e9bf28b",
    "chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
}
_GRAPH = "model.onnx"
_LAYERS = 28
_ROTARY_CACHE = ("cos_cache", "sin_cache")


def _transform(original: Path, target: Path) -> dict:
    import onnx
    from onnx import TensorProto, helper

    data = original.read_bytes()
    if sha256(data).hexdigest() != _BASELINE[_GRAPH]:
        raise ValueError("FP16 KV storage requires the exact audited D1-13 graph")
    model = onnx.load_model_from_string(data)
    graph = model.graph
    cache_pairs = {
        tuple(f"past_key_values.{layer}.{kind}" for kind in ("key", "value")):
        tuple(f"present.{layer}.{kind}" for kind in ("key", "value"))
        for layer in range(_LAYERS)
    }
    past_ports = {name for pair in cache_pairs for name in pair}
    present_ports = {name for pair in cache_pairs.values() for name in pair}
    for ports, names in ((graph.input, past_ports), (graph.output, present_ports)):
        selected = [port for port in ports if port.name in names]
        if {port.name for port in selected} != names or any(
            port.type.tensor_type.elem_type != TensorProto.FLOAT for port in selected
        ):
            raise ValueError("The original FP32 KV cache interface does not match the audited layout")
        for port in selected:
            port.type.tensor_type.elem_type = TensorProto.FLOAT16

    def cast(source: str, target: str, dtype: int):
        return helper.make_node("Cast", [source], [target], name=f"/opendistil/fp16storage/{target}", to=dtype)

    # Use runtime subgraphs to bound the lifetime of the full-size FP32 K/V temporaries.
    # Both branches carry out the same attention computation, including when shape is empty.
    graph.initializer.extend((
        helper.make_tensor("opendistil_sequence_axis", TensorProto.INT64, [], [1]),
        helper.make_tensor("opendistil_zero", TensorProto.INT64, [], [0]),
    ))
    nodes = [
        helper.make_node("Shape", ["input_ids"], ["opendistil_token_shape"]),
        helper.make_node("Gather", ["opendistil_token_shape", "opendistil_sequence_axis"], ["opendistil_sequence_length"]),
        helper.make_node("Greater", ["opendistil_sequence_length", "opendistil_zero"], ["opendistil_prefill_nonempty"]),
    ]

    def attention_scope(node, name: str):
        attention = deepcopy(node)
        body = []
        for index, key in ((3, "key"), (4, "value")):
            expanded = f"{name}_past_{key}"
            body.append(cast(node.input[index], expanded, TensorProto.FLOAT))
            attention.input[index] = expanded
        attention.output[:] = [f"{name}_attention", f"{name}_present_key", f"{name}_present_value"]
        body.append(attention)
        for index, key in ((1, "key"), (2, "value")):
            body.append(cast(attention.output[index], f"{name}_half_{key}", TensorProto.FLOAT16))
        outputs = [helper.make_tensor_value_info(attention.output[0], TensorProto.FLOAT, None)]
        outputs.extend(helper.make_tensor_value_info(f"{name}_half_{key}", TensorProto.FLOAT16, None)
                       for key in ("key", "value"))
        return helper.make_graph(body, name, [], outputs)

    count = 0
    remaining = dict(cache_pairs)
    for node in graph.node:
        if (node.domain, node.op_type) != ("com.microsoft", "GroupQueryAttention"):
            nodes.append(node)
            continue
        past, present = tuple(node.input[3:5]), tuple(node.output[1:3])
        if (
            len(node.input) != 12 or len(node.output) != 3 or any(node.input[9:])
            or tuple(node.input[7:9]) != _ROTARY_CACHE or remaining.pop(past, None) != present
        ):
            raise ValueError("Unexpected GroupQueryAttention cache connection in the audited graph")
        name = f"opendistil_fp16storage_layer_{count}"
        nodes.append(helper.make_node("If", ["opendistil_prefill_nonempty"], list(node.output), name=name,
                                      then_branch=attention_scope(node, f"{name}_nonempty"),
                                      else_branch=attention_scope(node, f"{name}_empty")))
        count += 1
    if remaining or count != _LAYERS:
        raise ValueError("FP16 storage must cover both KV tensors on every attention layer")
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save_model(model, target)
    return {"attention_scopes": count, "casts_per_executed_branch": 4, "past_ports": len(past_ports),
            "present_ports": len(present_ports), "onnx_version": version("onnx")}


def export_onnx_fp16storage(baseline_dir: Path, tool_dir: Path, output_dir: Path) -> dict:
    """Clone unchanged files and replace the graph with FP16 cache I/O and FP32 attention."""
    baseline = Path(baseline_dir).resolve(strict=True)
    python, env = _child_env(_tool_dir(tool_dir))
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in _BASELINE:
        source, target = baseline / name, output / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"ONNX runtime payload already exists in {output}")
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Audited ONNX source missing or is a symlink: {name}")
    with TemporaryDirectory(prefix=".qwen-fp16storage-", dir=output) as directory:
        work = Path(directory)
        for name, digest in _BASELINE.items():
            if name != _GRAPH:
                _clone_file(baseline / name, work / name)
                if file_sha256(work / name) != digest:
                    raise ValueError(f"Audited ONNX bundle digest differs for {name}")
        config = json.loads((work / "genai_config.json").read_bytes())
        if config["search"]["past_present_share_buffer"] is not True:
            raise ValueError("The FP16 storage model requires the original shared KV cache configuration")
        detail = json.loads(_run(
            [str(python), "-m", __name__, str(baseline / _GRAPH), str(work / _GRAPH)], env,
            "Qwen ONNX FP16 KV storage graph derivation",
        ))
        model_digest = file_sha256(work / _GRAPH)
        for name in _BASELINE:
            os.link(work / name, output / name)
    return {
        "format": "onnxruntime-genai", "precision": "INT4", "target_provider": "CPUExecutionProvider",
        "kv_cache_dtype": "FLOAT16", "attention_compute_dtype": "FLOAT", "past_present_share_buffer": True,
        "baseline_files": dict(_BASELINE), "derived_model_sha256": model_digest,
        "unchanged_external_weights_sha256": _BASELINE["model.onnx.data"], "derivation": detail,
    }


if __name__ == "__main__":
    baseline_graph, output_graph = map(Path, sys.argv[1:])
    print(json.dumps(_transform(baseline_graph, output_graph), allow_nan=False))
