"""Store selected scoped Qwen3 cache layers as a primary FP16 value and FP16 residual."""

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
from opendistil.edge_compiler.qwen_onnx_fp16storage import _BASELINE


_GRAPH = "model.onnx"
_CONFIG = "genai_config.json"
_SCOPED = {**_BASELINE, _GRAPH: "73d175a1e615f1e690418bdeae8fbfe6cdb0172da36d8117bdfc4fa35529b906"}
_LAYER_COUNT = 28
_RESIDUAL_SCALE = 2048
_SCALE = "opendistil_kv_residual_scale"
_INVERSE = "opendistil_kv_residual_inverse_scale"
_WRITTEN = "opendistil_kv_residual_written_slots"


def _selection(layers: tuple[int, ...]) -> tuple[int, ...]:
    if not 1 <= len(layers) <= 2 or any(type(layer) is not int or not 0 <= layer < _LAYER_COUNT for layer in layers):
        raise ValueError("Choose one or two scoped Qwen cache layers in [0, 27]")
    if len(set(layers)) != len(layers):
        raise ValueError("Residual Qwen cache layers must be distinct")
    return tuple(sorted(layers))


def _kv_name(port: str, layer: int, component: str) -> str:
    return f"{port}.{layer}.{component}"


def _add_slot_mask(graph, seq_lens: str) -> None:
    from onnx import TensorProto, helper

    prefix = "opendistil_kv_residual"
    cache = _kv_name("past_key_values", 0, "key")
    zero, one, sequence_axis = (f"{prefix}_{name}" for name in ("zero", "one", "sequence_axis"))
    length_axes, cache_axes = (f"{prefix}_{name}" for name in ("length_axes", "cache_axes"))
    graph.initializer.extend((
        helper.make_tensor(zero, TensorProto.INT64, [], [0]),
        helper.make_tensor(one, TensorProto.INT64, [], [1]),
        helper.make_tensor(sequence_axis, TensorProto.INT64, [], [2]),
        helper.make_tensor(length_axes, TensorProto.INT64, [3], [1, 2, 3]),
        helper.make_tensor(cache_axes, TensorProto.INT64, [3], [0, 1, 3]),
    ))
    shape, capacity, positions, grid = (f"{prefix}_{name}" for name in ("shape", "capacity", "positions", "grid"))
    last, end, start, start_grid, end_grid = (f"{prefix}_{name}" for name in
                                             ("last", "end", "start", "start_grid", "end_grid"))
    after_start, before_end = (f"{prefix}_{name}" for name in ("after_start", "before_end"))
    nodes = [
        helper.make_node("Shape", [cache], [shape]),
        helper.make_node("Gather", [shape, sequence_axis], [capacity]),
        helper.make_node("Range", [zero, capacity, one], [positions]),
        helper.make_node("Unsqueeze", [positions, cache_axes], [grid]),
        helper.make_node("Cast", [seq_lens], [last], to=TensorProto.INT64),
        helper.make_node("Add", [last, one], [end]),
        helper.make_node("Sub", [end, "opendistil_sequence_length"], [start]),
        helper.make_node("Unsqueeze", [start, length_axes], [start_grid]),
        helper.make_node("Unsqueeze", [end, length_axes], [end_grid]),
        helper.make_node("GreaterOrEqual", [grid, start_grid], [after_start]),
        helper.make_node("Less", [grid, end_grid], [before_end]),
        helper.make_node("And", [after_start, before_end], [_WRITTEN]),
    ]
    original = list(graph.node)
    first_scope = next(index for index, node in enumerate(original) if node.op_type == "If")
    del graph.node[:]
    graph.node.extend((*original[:first_scope], *nodes, *original[first_scope:]))


def _transform(scoped: Path, target: Path, selected: tuple[int, ...]) -> dict:
    import onnx
    from onnx import TensorProto, helper

    data = scoped.read_bytes()
    if sha256(data).hexdigest() != _SCOPED[_GRAPH]:
        raise ValueError("Residual KV requires the exact D1-14 scoped FP16 ONNX graph")
    model = onnx.load_model_from_string(data)
    graph = model.graph
    scopes = {node.name: node for node in graph.node if node.op_type == "If"}
    graph.initializer.extend((
        helper.make_tensor(_SCALE, TensorProto.FLOAT, [], [_RESIDUAL_SCALE]),
        helper.make_tensor(_INVERSE, TensorProto.FLOAT, [], [1 / _RESIDUAL_SCALE]),
    ))

    for ordinal, layer in enumerate(selected, start=_LAYER_COUNT):
        scope = scopes[f"opendistil_fp16storage_layer_{layer}"]
        for component in ("key", "value"):
            for ports, port in ((graph.input, "past_key_values"), (graph.output, "present")):
                source = next(item for item in ports if item.name == _kv_name(port, layer, component))
                extra = deepcopy(source)
                extra.name = _kv_name(port, ordinal, component)
                ports.append(extra)
            scope.output.append(_kv_name("present", ordinal, component))
        for attribute in scope.attribute:
            body = attribute.g
            primary = list(body.node)
            attention = primary[2]
            before = primary[:2]
            after = primary[3:]
            for index, component in enumerate(("key", "value")):
                prefix = f"{body.name}_residual_{component}"
                residual_input = _kv_name("past_key_values", ordinal, component)
                low = f"{prefix}_low"
                scaled = f"{prefix}_unscaled"
                restored = f"{prefix}_restored"
                before.extend((
                    helper.make_node("Cast", [residual_input], [low], to=TensorProto.FLOAT),
                    helper.make_node("Mul", [low, _INVERSE], [scaled]),
                    helper.make_node("Add", [attention.input[3 + index], scaled], [restored]),
                ))
                attention.input[3 + index] = restored

                primary_half = primary[3 + index].output[0]
                primary_float = f"{prefix}_primary_float"
                error = f"{prefix}_error"
                amplified = f"{prefix}_amplified"
                residual_output = f"{prefix}_half"
                after.extend((
                    helper.make_node("Cast", [primary_half], [primary_float], to=TensorProto.FLOAT),
                    helper.make_node("Sub", [attention.output[1 + index], primary_float], [error]),
                    helper.make_node("Mul", [error, _SCALE], [amplified]),
                    helper.make_node("Cast", [amplified], [residual_output], to=TensorProto.FLOAT16),
                ))
                # Re-splitting an unchanged rounded sum can switch halves at a midpoint.
                # Keep the previous bytes for both planes outside the newly written slot range.
                primary_output = f"{prefix}_fixed_primary"
                fixed_residual = f"{prefix}_fixed_residual"
                after.extend((
                    helper.make_node("Where", [_WRITTEN, primary_half, _kv_name("past_key_values", layer, component)],
                                     [primary_output]),
                    helper.make_node("Where", [_WRITTEN, residual_output, residual_input], [fixed_residual]),
                ))
                body.output[1 + index].name = primary_output
                body.output.append(helper.make_tensor_value_info(fixed_residual, TensorProto.FLOAT16, None))
            del body.node[:]
            body.node.extend((*before, attention, *after))

    first_scope = scopes["opendistil_fp16storage_layer_0"]
    seq_lens = next(node.input[5] for node in first_scope.attribute[0].g.node if node.op_type == "GroupQueryAttention")
    _add_slot_mask(graph, seq_lens)
    onnx.save_model(model, target)
    return {
        "protected_layers": list(selected),
        "residual_layer_map": {str(layer): _LAYER_COUNT + index for index, layer in enumerate(selected)},
        "residual_scale": _RESIDUAL_SCALE,
        "preserve_unwritten_slots": True,
        "version": version("onnx"),
    }


def export_onnx_residualkv(scoped_dir: Path, tool_dir: Path, output_dir: Path, layers: tuple[int, ...]) -> dict:
    """Derive a candidate from the pinned scoped bundle with unchanged packed weights."""
    selected = _selection(layers)
    scoped = Path(scoped_dir).resolve(strict=True)
    python, env = _child_env(_tool_dir(tool_dir))
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in _SCOPED:
        source, target = scoped / name, output / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"ONNX runtime payload already exists in {output}")
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Scoped ONNX source missing or is a symlink: {name}")

    with TemporaryDirectory(prefix=".qwen-residualkv-", dir=output) as directory:
        work = Path(directory)
        for name, digest in _SCOPED.items():
            if name != _GRAPH:
                _clone_file(scoped / name, work / name)
                if file_sha256(work / name) != digest:
                    raise ValueError(f"Scoped ONNX bundle digest differs for {name}")
        config_path = work / _CONFIG
        config = json.loads(config_path.read_bytes())
        decoder = config["model"]["decoder"]
        if decoder["num_hidden_layers"] != _LAYER_COUNT or not config["search"]["past_present_share_buffer"]:
            raise ValueError("Residual KV requires the scoped cache configuration")
        decoder["num_hidden_layers"] += len(selected)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        details = json.loads(_run([
            str(python), "-m", __name__, str(scoped / _GRAPH), str(work / _GRAPH), *map(str, selected),
        ], env, "Qwen ONNX residual KV graph derivation"))
        digests = {name: file_sha256(work / name) for name in (_GRAPH, _CONFIG)}
        for name in _SCOPED:
            os.link(work / name, output / name)
    return {
        "format": "onnxruntime-genai",
        "precision": "INT4",
        "target_provider": "CPUExecutionProvider",
        "kv_cache_dtype": "FLOAT16",
        "attention_compute_dtype": "FLOAT",
        "past_present_share_buffer": True,
        "residual_encoding": "scaled_fp16_v1",
        "derived_files_sha256": digests,
        "scoped_source_files_sha256": dict(_SCOPED),
        "unchanged_external_weights_sha256": _SCOPED["model.onnx.data"],
        "derivation": details,
    }


if __name__ == "__main__":
    scoped_graph, output_graph, *layers = sys.argv[1:]
    selected_layers = _selection(tuple(map(int, layers)))
    print(json.dumps(_transform(Path(scoped_graph), Path(output_graph), selected_layers), allow_nan=False))
