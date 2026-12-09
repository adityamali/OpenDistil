"""Two-step LoRA smoke against an admitted local Qwen3 checkpoint."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import resource
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tokenizer_utils import TokenizerWrapper


_IGNORE = -100
_SEED = 20261203
_NUM_STEPS = 2
_LEARNING_RATE = 2e-4
_NUM_LAYERS = 2
_LORA_PARAMETERS = {
    "rank": 4,
    "scale": 2.0,
    "dropout": 0.0,
    "keys": ["self_attn.q_proj", "self_attn.v_proj"],
}
_MAX_NEW_TOKENS = 64


@dataclass(frozen=True)
class _TrainingExample:
    row_id: str
    causal_inputs: tuple[int, ...]
    target_positions: tuple[int, ...]
    targets: tuple[int, ...]
    right_padding: int


def _token_ids(value: object, field: str, vocab_size: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} must be a nonempty token sequence")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in value):
        raise ValueError(f"{field} contains a token outside the model vocabulary")
    return tuple(value)


def _training_example(row: dict, *, eos_id: int, pad_id: int, vocab_size: int) -> _TrainingExample:
    prompt = _token_ids(row["prompt_ids"], "prompt_ids", vocab_size)
    response = _token_ids(row["response_ids"], "response_ids", vocab_size)
    inputs = _token_ids(row["input_ids"], "input_ids", vocab_size)
    if len(response) < 2 or response[-1] != eos_id or {eos_id, pad_id}.intersection(response[:-1]):
        raise ValueError("Each response must contain answer tokens followed by its single EOS")
    unpadded = prompt + response
    padding = len(inputs) - len(unpadded)
    if padding < 0 or inputs != unpadded + (pad_id,) * padding:
        raise ValueError("Inputs must contain the exact prompt, response and right padding")
    if tuple(row["attention_mask"]) != (1,) * len(unpadded) + (0,) * padding:
        raise ValueError("Attention mask must exclude exactly the right padding")
    labels = (_IGNORE,) * len(prompt) + response + (_IGNORE,) * padding
    shifted = labels[1:] + (_IGNORE,)
    if tuple(row["labels"]) != labels or tuple(row["next_token_labels"]) != shifted:
        raise ValueError("Both label arrays must supervise exactly the response and its EOS")
    target_positions = tuple(range(len(prompt) - 1, len(unpadded) - 1))
    return _TrainingExample(row["id"], unpadded[:-1], target_positions, response, padding)


def _supervised_loss(model: nn.Module, inputs: mx.array, positions: mx.array, targets: mx.array) -> mx.array:
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(inputs)[0, positions, :].astype(mx.float32)
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def _max_tensor_delta(before: dict[str, mx.array], after: dict[str, mx.array]) -> float:
    import mlx.core as mx

    if before.keys() != after.keys():
        raise ValueError("Adapter tensor keys changed")
    maximum = 0.0
    for name, array in before.items():
        other = after[name]
        if array.shape != other.shape or array.dtype != other.dtype:
            raise ValueError(f"Adapter tensor layout changed for {name}")
        delta = float(mx.max(mx.abs(array.astype(mx.float32) - other.astype(mx.float32))).item())
        if not math.isfinite(delta):
            raise FloatingPointError(f"Non-finite adapter tensor delta for {name}")
        maximum = max(maximum, delta)
    return maximum


def _tensor_digest(tensors: dict[str, mx.array]) -> str:
    import mlx.core as mx
    import numpy as np

    digest = hashlib.sha256()
    for name, array in sorted(tensors.items()):
        digest.update(json.dumps([name, array.shape, str(array.dtype)]).encode() + b"\n")
        digest.update(np.asarray(array.astype(mx.float32), dtype="<f4").tobytes())
    return digest.hexdigest()


def _fit(model: nn.Module, examples: list[_TrainingExample]) -> tuple[dict[str, mx.array], dict]:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.optimizers import Adam
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    linear_to_lora_layers(model, _NUM_LAYERS, _LORA_PARAMETERS)
    model.train()
    weights = dict(tree_flatten(model.trainable_parameters()))
    expected_count = _NUM_LAYERS * len(_LORA_PARAMETERS["keys"]) * 2
    if len(weights) != expected_count or any(
        not name.endswith((".lora_a", ".lora_b")) for name in weights
    ):
        raise ValueError("Unexpected trainable parameters in the frozen Qwen3 LoRA model")
    mx.eval(weights)
    initial_digest = _tensor_digest(weights)
    parameter_count = sum(array.size for array in weights.values())
    optimizer = Adam(learning_rate=_LEARNING_RATE)
    loss_and_grad = nn.value_and_grad(model, _supervised_loss)
    steps = []
    for example in examples:
        loss, gradient = loss_and_grad(
            model,
            mx.array([example.causal_inputs], dtype=mx.int32),
            mx.array(example.target_positions, dtype=mx.int32),
            mx.array(example.targets, dtype=mx.int32),
        )
        grad_norm = mx.sqrt(sum(
            mx.sum(mx.square(value.astype(mx.float32))) for _, value in tree_flatten(gradient)
        ))
        mx.eval(loss, grad_norm)
        loss_value, gradient_l2 = float(loss.item()), float(grad_norm.item())
        if not (math.isfinite(loss_value) and math.isfinite(gradient_l2) and gradient_l2 > 0):
            raise FloatingPointError("LoRA update requires finite loss and a nonzero gradient")
        optimizer.update(model, gradient)
        updated = dict(tree_flatten(model.trainable_parameters()))
        mx.eval(updated, optimizer.state)
        delta = _max_tensor_delta(weights, updated)
        if delta == 0:
            raise FloatingPointError("LoRA optimizer did not change any adapter parameter")
        weights = updated
        steps.append({
            "row_id": example.row_id,
            "supervised_tokens": len(example.targets),
            "supervised_token_ids": list(example.targets),
            "first_target_position": example.target_positions[0],
            "eos_target_position": example.target_positions[-1],
            "right_padding_excluded": example.right_padding,
            "loss": loss_value,
            "gradient_l2": gradient_l2,
            "max_abs_parameter_delta": delta,
        })
    model.eval()
    return weights, {
        "batch_size": 1,
        "optimizer": "adam",
        "learning_rate": _LEARNING_RATE,
        "loss": "selected_response_and_eos_cross_entropy_float32",
        "loss_dtype": "float32",
        "trainable_parameters": parameter_count,
        "adapter_parameter_dtypes": sorted({str(array.dtype) for array in weights.values()}),
        "initial_adapter_sha256": initial_digest,
        "final_adapter_sha256": _tensor_digest(weights),
        "steps": steps,
    }


def _generate(
    model: nn.Module, tokenizer: TokenizerWrapper, prompts: dict[str, tuple[int, ...]], stop_ids: set[int]
) -> list[dict]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    results = []
    for row_id, prompt in prompts.items():
        cache = make_prompt_cache(model)
        generated = []
        inputs = mx.array([prompt], dtype=mx.int32)
        for _ in range(_MAX_NEW_TOKENS):
            next_token = mx.argmax(model(inputs, cache=cache)[0, -1, :])
            token_id = int(next_token.item())
            generated.append(token_id)
            if token_id in stop_ids:
                break
            inputs = next_token.reshape(1, 1).astype(mx.int32)
        stopped = generated[-1] in stop_ids
        content = generated[:-1] if stopped else generated
        results.append({
            "id": row_id,
            "generated_token_ids": generated,
            "raw_text": tokenizer.decode(
                content, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
            "finish_reason": "stop" if stopped else "length",
        })
    return results


def _first_token_logits(model: nn.Module, prompt: tuple[int, ...]) -> mx.array:
    import mlx.core as mx

    logits = model(mx.array([prompt], dtype=mx.int32))[0, -1, :].astype(mx.float32)
    mx.eval(logits)
    return logits


def run_cabin_mlx(
    model_dir: Path, adapter_dir: Path, train_rows: list[dict], eval_rows: list[dict], *, device: str
) -> dict:
    """Train two audited rows, reload the adapter onto a fresh base, and decode both models."""
    if device not in {"metal", "gpu", "cpu"}:
        raise ValueError("MLX cabin device must be metal, gpu or cpu")
    model_dir = model_dir.resolve(strict=True)
    if not model_dir.is_dir() or not any(model_dir.glob("*.safetensors")):
        raise ValueError("Cabin MLX requires a local checkpoint with Safetensors weights")
    if len(train_rows) < _NUM_STEPS or not eval_rows:
        raise ValueError("Cabin smoke requires two training rows and an evaluation row")
    if any(row.keys() != {"id", "prompt_ids"} for row in eval_rows):
        raise ValueError("Evaluation rows must contain only the prompt token IDs and row ID")
    train_ids = [row["id"] for row in train_rows]
    eval_ids = [row["id"] for row in eval_rows]
    row_ids = train_ids + eval_ids
    if any(type(row_id) is not str or not row_id for row_id in row_ids) or len(set(row_ids)) != len(row_ids):
        raise ValueError("Training and evaluation IDs must be nonempty, unique and disjoint")

    import mlx.core as mx

    previous_device = mx.default_device()
    active_device = mx.cpu if device == "cpu" else mx.gpu
    mx.set_default_device(active_device)
    try:
        return _run_on_device(model_dir, adapter_dir.resolve(), train_rows, eval_rows, device)
    finally:
        mx.set_default_device(previous_device)


def _run_on_device(
    model_dir: Path, adapter_dir: Path, train_rows: list[dict], eval_rows: list[dict], device: str
) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    mx.random.seed(_SEED)
    mx.reset_peak_memory()
    local_options = {"local_files_only": True, "trust_remote_code": False}
    model, tokenizer, config = load(model_dir, tokenizer_config=local_options, return_config=True)
    base_parameter_dtype = str(model.model.embed_tokens.weight.dtype)
    vocab_size = config["vocab_size"]
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    configured_stop = config["eos_token_id"]
    stop_ids = {configured_stop} if type(configured_stop) is int else set(configured_stop)
    if config["model_type"] != "qwen3" or eos_id not in stop_ids or pad_id is None:
        raise ValueError("Cabin smoke requires Qwen3 with matching EOS and padding tokens")
    examples = [
        _training_example(row, eos_id=eos_id, pad_id=pad_id, vocab_size=vocab_size)
        for row in train_rows[:_NUM_STEPS]
    ]
    prompts = {row["id"]: _token_ids(row["prompt_ids"], "prompt_ids", vocab_size) for row in eval_rows}
    probe_prompt = next(iter(prompts.values()))
    model.eval()
    baseline_logits = _first_token_logits(model, probe_prompt)
    before = _generate(model, tokenizer, prompts, stop_ids)

    # Model construction and baseline inference cannot alter the adapter initialization seed.
    mx.random.seed(_SEED)
    weights, training = _fit(model, examples)
    trained_logits = _first_token_logits(model, probe_prompt)
    adapter_dir.mkdir(parents=True)
    weights_path = adapter_dir / "adapters.safetensors"
    config_path = adapter_dir / "adapter_config.json"
    mx.save_safetensors(str(weights_path), weights)
    config_path.write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": _NUM_LAYERS,
        "lora_parameters": _LORA_PARAMETERS,
    }, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    model, tokenizer = load(model_dir, tokenizer_config=local_options, adapter_path=str(adapter_dir))
    reload_base_dtype = str(model.model.embed_tokens.weight.dtype)
    if reload_base_dtype != base_parameter_dtype:
        raise ValueError("Reloaded base checkpoint uses a different parameter dtype")
    reloaded = {
        name: value for name, value in tree_flatten(model.parameters())
        if name.endswith((".lora_a", ".lora_b"))
    }
    reload_delta = _max_tensor_delta(weights, reloaded)
    reload_digest = _tensor_digest(reloaded)
    if reload_delta != 0 or reload_digest != training["final_adapter_sha256"]:
        raise ValueError("Reloaded adapter tensors differ from the trained adapter")
    reloaded_logits = _first_token_logits(model, probe_prompt)
    probe_reload_delta = float(mx.max(mx.abs(reloaded_logits - trained_logits)).item())
    probe_training_delta = float(mx.max(mx.abs(trained_logits - baseline_logits)).item())
    if not (math.isfinite(probe_reload_delta) and math.isfinite(probe_training_delta)):
        raise FloatingPointError("Non-finite probe logit comparison")
    after = _generate(model, tokenizer, prompts, stop_ids)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "backend": "mlx-lm",
        "versions": {"mlx": version("mlx"), "mlx-lm": version("mlx-lm")},
        "device": device,
        "mlx_device": str(mx.default_device()),
        "base_parameter_dtype": base_parameter_dtype,
        "seed": _SEED,
        "training": training,
        "adapter": {
            "weights_path": str(weights_path),
            "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "config_path": str(config_path),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "reload_exact": True,
            "max_abs_reload_delta": reload_delta,
            "probe_id": next(iter(prompts)),
            "probe_max_abs_logit_reload_delta": probe_reload_delta,
            "probe_max_abs_logit_training_delta": probe_training_delta,
        },
        "decoding": {
            "method": "greedy",
            "max_new_tokens": _MAX_NEW_TOKENS,
            "stop_token_ids": sorted(stop_ids),
            "response_eos_token_id": eos_id,
            "pad_token_id": pad_id,
        },
        "memory": {
            "mlx_peak_bytes": mx.get_peak_memory(),
            "mlx_active_bytes": mx.get_active_memory(),
            "mlx_cache_bytes": mx.get_cache_memory(),
            "process_peak_rss_bytes": peak_rss if sys.platform == "darwin" else peak_rss * 1024,
        },
        "before": before,
        "after": after,
    }
