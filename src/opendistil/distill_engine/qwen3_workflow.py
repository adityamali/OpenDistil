"""Qwen3 response scoring and LoRA fitting stages for local MLX workflows."""

from __future__ import annotations

import gc
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from sys import float_info
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from opendistil.contracts.qwen3_workflow import materialized_adapter, verified_model_dir
from opendistil.distill_engine.cabin_mlx import (
    _LORA_PARAMETERS,
    _NUM_LAYERS,
    _TrainingExample,
    _max_tensor_delta,
    _tensor_digest,
    _training_example,
)
from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn
    from numpy.typing import NDArray


_NORMALIZATION_ATOL = 1e-9


@dataclass(frozen=True)
class _BoundTraining:
    base: dict
    base_sha256: str
    tokens_sha256: str
    examples: tuple[_TrainingExample, ...]


@dataclass(frozen=True)
class _TeacherBuckets:
    token_ids: NDArray
    distributions: NDArray


def _settings(
    config: dict, *, integers: dict[str, int], positive: tuple[str, ...]
) -> dict:
    fields = set(integers) | set(positive)
    if config.keys() != fields:
        raise ValueError(f"Qwen config requires exactly {', '.join(sorted(fields))}")
    resolved = {}
    for key, minimum in integers.items():
        value = config[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"Qwen {key} must be an integer at least {minimum}")
        resolved[key] = value
    for key in positive:
        value = config[key]
        if type(value) not in (int, float) or not 0 < value <= float_info.max:
            raise ValueError(f"Qwen {key} must be finite and positive")
        resolved[key] = float(value)
    return resolved


def _score_config(config: dict) -> dict:
    return _settings(config, integers={"top_k": 1}, positive=("temperature",))


def _fit_config(config: dict, *, distill: bool) -> dict:
    positive = ("learning_rate", "temperature", "soft_weight") if distill else ("learning_rate",)
    resolved = _settings(config, integers={"seed": 0, "steps": 1}, positive=positive)
    if distill and resolved["soft_weight"] > 1:
        raise ValueError("Qwen KD soft_weight must not exceed one")
    return resolved


def _object(data: bytes, name: str) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _bound_training(io: StageIO) -> _BoundTraining:
    base_bytes, tokens_bytes = io.read("base"), io.read("tokens")
    base = _object(base_bytes, "Base reference")
    tokens = _object(tokens_bytes, "Causal training artifact")
    base_digest = sha256(base_bytes)
    expected = {
        "base_sha256": base_digest,
        "tokenizer_sha256": base["tokenizer_sha256"],
        "vocab_size": base["vocab_size"],
    }
    if any(tokens.get(key) != value for key, value in expected.items()):
        raise ValueError("Training tokens do not bind the current base and tokenizer")
    rows = tokens["rows"]
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a nonempty list of causal training rows")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(row_id, str) or not row_id for row_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Causal training row IDs must be nonempty and unique")
    examples = tuple(
        _training_example(row, eos_id=base["eos_id"], pad_id=base["pad_id"], vocab_size=base["vocab_size"])
        for row in rows
    )
    return _BoundTraining(base, base_digest, sha256(tokens_bytes), examples)


def _teacher_topk(logits: NDArray, *, temperature: float, top_k: int) -> tuple[NDArray, NDArray, NDArray]:
    import numpy as np

    if logits.ndim != 2 or not logits.shape[0] or not 0 < top_k < logits.shape[1]:
        raise ValueError("Teacher scoring needs a nonempty logit matrix and a nonempty residual bucket")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaled = np.asarray(logits, dtype=np.float64)
        scaled = (scaled - scaled.max(axis=1, keepdims=True)) / temperature
    if not np.isfinite(scaled).all():
        raise FloatingPointError("Teacher scoring produced non-finite logits")
    # Stable descending order breaks equal-logit ties by increasing token ID.
    token_ids = np.argsort(-scaled, axis=1, kind="stable")[:, :top_k].copy()
    normalizer = np.logaddexp.reduce(scaled, axis=1)
    selected = np.take_along_axis(scaled, token_ids, axis=1)
    top_probabilities = np.exp(selected - normalizer[:, None])
    np.put_along_axis(scaled, token_ids, -np.inf, axis=1)
    tail_probabilities = np.exp(np.logaddexp.reduce(scaled, axis=1) - normalizer)
    return token_ids, top_probabilities, tail_probabilities


@contextmanager
def _metal_device():
    import mlx.core as mx

    previous = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.reset_peak_memory()
        yield
    finally:
        try:
            gc.collect()
            mx.clear_cache()
        finally:
            mx.set_default_device(previous)


def _load_model(model_dir: Path, base: dict, adapter_dir: Path | None = None) -> nn.Module:
    from mlx_lm import load

    model, tokenizer, config = load(
        model_dir,
        adapter_path=None if adapter_dir is None else str(adapter_dir),
        tokenizer_config={"local_files_only": True, "trust_remote_code": False},
        return_config=True,
    )
    if (
        config.get("model_type") != "qwen3" or config.get("vocab_size") != base["vocab_size"]
        or tokenizer.eos_token_id != base["eos_id"] or tokenizer.pad_token_id != base["pad_id"]
    ):
        raise ValueError("Loaded Qwen model does not match the admitted base vocabulary and special tokens")
    return model


def _runtime(model: nn.Module) -> dict:
    import mlx.core as mx

    return {
        "backend": "mlx-lm",
        "device": "gpu",
        "mlx_device": str(mx.default_device()),
        "versions": {name: version(name) for name in ("mlx", "mlx-lm", "numpy")},
        "base_parameter_dtype": str(model.model.embed_tokens.weight.dtype),
        "selected_logits_dtype": "float32",
        "mlx_peak_bytes": mx.get_peak_memory(),
    }


def _selected_logits(model: nn.Module, inputs: mx.array, positions: mx.array) -> mx.array:
    import mlx.core as mx

    return model(inputs)[0, positions, :].astype(mx.float32)


def _score_model(model_dir: Path, adapter_dir: Path, bound: _BoundTraining, config: dict) -> tuple[list[dict], dict]:
    import mlx.core as mx
    import numpy as np

    model = _load_model(model_dir, bound.base, adapter_dir)
    model.freeze()
    model.eval()
    rows = []
    for example in bound.examples:
        logits = _selected_logits(
            model,
            mx.array([example.causal_inputs], dtype=mx.int32),
            mx.array(example.target_positions, dtype=mx.int32),
        )
        token_ids, probabilities, tail = _teacher_topk(np.asarray(logits), **config)
        rows.append({
            "id": example.row_id,
            "positions": list(example.target_positions),
            "targets": list(example.targets),
            "token_ids": token_ids.tolist(),
            "probabilities": probabilities.tolist(),
            "tail_probabilities": tail.tolist(),
        })
    return rows, {**_runtime(model), "probability_accumulator_dtype": "float64", "teacher_mode": "frozen_eval"}


def _score(io: StageIO, config: dict) -> None:
    bound = _bound_training(io)
    if config["top_k"] >= bound.base["vocab_size"]:
        raise ValueError("Teacher top_k must leave at least one token in the residual bucket")
    weights, adapter_config = io.read("adapter"), io.read("config")
    model_dir = verified_model_dir(bound.base)
    with materialized_adapter(weights, adapter_config) as adapter_dir, _metal_device():
        rows, runtime = _score_model(model_dir, adapter_dir, bound, config)
    io.emit("cache", json_bytes({
        "base_sha256": bound.base_sha256,
        "tokenizer_sha256": bound.base["tokenizer_sha256"],
        "tokens_sha256": bound.tokens_sha256,
        "teacher_adapter_sha256": sha256(weights),
        "teacher_config_sha256": sha256(adapter_config),
        "vocab_size": bound.base["vocab_size"],
        **config,
        "rows": rows,
        "runtime": runtime,
    }))


def _aligned_cache(io: StageIO, bound: _BoundTraining, temperature: float) -> tuple[tuple[_TeacherBuckets, ...], str]:
    import numpy as np

    if not {io.input_id("base"), io.input_id("tokens")} <= set(io.input_parents("cache")):
        raise ValueError("Teacher cache must name the exact current base and training-token artifacts as parents")
    cache_bytes = io.read("cache")
    cache = _object(cache_bytes, "Teacher cache")
    expected = {
        "base_sha256": bound.base_sha256,
        "tokenizer_sha256": bound.base["tokenizer_sha256"],
        "tokens_sha256": bound.tokens_sha256,
        "vocab_size": bound.base["vocab_size"],
        "temperature": temperature,
    }
    if any(cache.get(key) != value for key, value in expected.items()):
        raise ValueError("Teacher cache differs from the current base, tokens or distillation temperature")
    top_k = cache.get("top_k")
    rows = cache.get("rows")
    vocab_size = bound.base["vocab_size"]
    if type(top_k) is not int or not 0 < top_k < vocab_size:
        raise ValueError("Teacher cache top_k must leave at least one token in the residual bucket")
    if not isinstance(rows, list) or len(rows) != len(bound.examples):
        raise ValueError("Teacher cache does not cover the current training rows")

    buckets = []
    for example, row in zip(bound.examples, rows, strict=True):
        if (
            not isinstance(row, dict) or row.get("id") != example.row_id
            or row.get("positions") != list(example.target_positions)
            or row.get("targets") != list(example.targets)
        ):
            raise ValueError("Teacher cache rows or causal target positions differ from training")
        token_ids = np.asarray(row["token_ids"])
        probabilities = np.asarray(row["probabilities"])
        tail = np.asarray(row["tail_probabilities"])
        count = len(example.targets)
        if (
            token_ids.dtype.kind not in "iu" or token_ids.shape != (count, top_k)
            or np.any(token_ids < 0) or np.any(token_ids >= vocab_size)
            or np.any(np.diff(np.sort(token_ids, axis=1), axis=1) == 0)
        ):
            raise ValueError("Teacher cache requires distinct in-vocabulary top-k token IDs at every position")
        if probabilities.shape != token_ids.shape or tail.shape != (count,):
            raise ValueError("Teacher cache probabilities do not match top-k and tail shapes")
        if probabilities.dtype.kind not in "iuf" or tail.dtype.kind not in "iuf":
            raise ValueError("Teacher cache probabilities must be numeric")
        distribution = np.concatenate((probabilities, tail[:, None]), axis=1).astype(np.float64)
        if (
            not np.isfinite(distribution).all() or np.any(distribution < 0) or np.any(distribution > 1)
            or not np.allclose(distribution.sum(axis=1), 1, rtol=0, atol=_NORMALIZATION_ATOL)
        ):
            raise ValueError("Teacher cache top-k plus residual probabilities must be finite and sum to one")
        buckets.append(_TeacherBuckets(token_ids.astype(np.int32), distribution.astype(np.float32)))
    return tuple(buckets), sha256(cache_bytes)


def _loss(
    model: nn.Module, inputs: mx.array, positions: mx.array, targets: mx.array,
    top_ids: mx.array | None, teacher: mx.array | None, temperature: float, soft_weight: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    import mlx.core as mx
    import mlx.nn as nn

    logits = _selected_logits(model, inputs, positions)
    hard_ce = nn.losses.cross_entropy(logits, targets, reduction="mean")
    if teacher is None:
        zero = mx.array(0.0, dtype=mx.float32)
        return hard_ce, hard_ce, zero, zero

    scaled = logits / temperature
    normalizer = mx.logsumexp(scaled, axis=1, keepdims=True)
    top_log_probs = mx.take_along_axis(scaled, top_ids, axis=1) - normalizer
    top_mask = mx.put_along_axis(
        mx.zeros(scaled.shape, dtype=mx.bool_), top_ids,
        mx.ones(top_ids.shape, dtype=mx.bool_), axis=1,
    )
    residual_logits = mx.where(top_mask, float("-inf"), scaled)
    tail_log_prob = mx.logsumexp(residual_logits, axis=1, keepdims=True) - normalizer
    student_log_probs = mx.concatenate((top_log_probs, tail_log_prob), axis=1)
    teacher_log_probs = mx.log(mx.where(teacher > 0, teacher, 1.0))
    forward_kl = mx.mean(mx.sum(teacher * (teacher_log_probs - student_log_probs), axis=1))
    scaled_kl = (temperature ** 2) * forward_kl
    return (1 - soft_weight) * hard_ce + soft_weight * scaled_kl, hard_ce, forward_kl, scaled_kl


def _fit_model(
    model_dir: Path, bound: _BoundTraining, config: dict, buckets: tuple[_TeacherBuckets, ...] | None,
) -> tuple[bytes, dict]:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.optimizers import Adam
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model = _load_model(model_dir, bound.base)
    mx.random.seed(config["seed"])
    model.freeze()
    linear_to_lora_layers(model, _NUM_LAYERS, _LORA_PARAMETERS)
    model.train()
    weights = dict(tree_flatten(model.trainable_parameters()))
    if len(weights) != _NUM_LAYERS * len(_LORA_PARAMETERS["keys"]) * 2 or any(
        not name.endswith((".lora_a", ".lora_b")) for name in weights
    ):
        raise ValueError("Unexpected trainable tensors in the Qwen3 LoRA stage")
    mx.eval(weights)
    initial_digest = _tensor_digest(weights)
    optimizer = Adam(learning_rate=config["learning_rate"])
    loss_and_grad = nn.value_and_grad(model, _loss)
    steps = []
    for step in range(config["steps"]):
        index = step % len(bound.examples)
        example = bound.examples[index]
        bucket = buckets[index] if buckets is not None else None
        values, gradient = loss_and_grad(
            model,
            mx.array([example.causal_inputs], dtype=mx.int32),
            mx.array(example.target_positions, dtype=mx.int32),
            mx.array(example.targets, dtype=mx.int32),
            None if bucket is None else mx.array(bucket.token_ids, dtype=mx.int32),
            None if bucket is None else mx.array(bucket.distributions, dtype=mx.float32),
            config["temperature"], config["soft_weight"],
        )
        norm = mx.sqrt(sum(
            mx.sum(mx.square(value.astype(mx.float32))) for _, value in tree_flatten(gradient)
        ))
        mx.eval(values, norm)
        loss_value, hard_ce, kl, scaled_kl = (float(entry.item()) for entry in values)
        gradient_l2 = float(norm.item())
        if not all(map(math.isfinite, (loss_value, hard_ce, kl, scaled_kl, gradient_l2))) or gradient_l2 <= 0:
            raise FloatingPointError("Qwen LoRA update requires finite losses and a nonzero gradient")
        optimizer.update(model, gradient)
        updated = dict(tree_flatten(model.trainable_parameters()))
        mx.eval(updated, optimizer.state)
        delta = _max_tensor_delta(weights, updated)
        if delta <= 0:
            raise FloatingPointError("Qwen LoRA optimizer did not change any adapter parameter")
        weights = updated
        steps.append({
            "row_id": example.row_id,
            "supervised_tokens": len(example.targets),
            "first_target_position": example.target_positions[0],
            "eos_target_position": example.target_positions[-1],
            "right_padding_excluded": example.right_padding,
            "loss": loss_value,
            "hard_ce": hard_ce,
            "forward_kl": kl,
            "scaled_kl": scaled_kl,
            "gradient_l2": gradient_l2,
            "max_abs_parameter_delta": delta,
        })

    with TemporaryDirectory(prefix="opendistil-qwen-fit-") as directory:
        path = Path(directory) / "adapters.safetensors"
        mx.save_safetensors(str(path), weights)
        payload = path.read_bytes()
    return payload, {
        "initial_adapter_sha256": initial_digest,
        "final_adapter_sha256": _tensor_digest(weights),
        "trainable_parameters": sum(array.size for array in weights.values()),
        "runtime": {**_runtime(model), "loss_dtype": "float32", "optimizer": "adam"},
        "steps": steps,
    }


def _fit(io: StageIO, config: dict) -> None:
    bound = _bound_training(io)
    buckets, cache_sha = None, None
    if "soft_weight" in config:
        buckets, cache_sha = _aligned_cache(io, bound, config["temperature"])
    settings = {"temperature": 1.0, "soft_weight": 0.0, **config}
    model_dir = verified_model_dir(bound.base)
    with _metal_device():
        adapter, evidence = _fit_model(model_dir, bound, settings, buckets)
    adapter_config = json_bytes({
        "fine_tune_type": "lora",
        "num_layers": _NUM_LAYERS,
        "lora_parameters": _LORA_PARAMETERS,
    })
    io.emit("adapter", adapter)
    io.emit("config", adapter_config, parents=("adapter",))
    io.emit("fit", json_bytes({
        "objective": "forward_kl" if buckets is not None else "hard_label",
        "config": settings,
        "base_sha256": bound.base_sha256,
        "tokens_sha256": bound.tokens_sha256,
        "cache_sha256": cache_sha,
        "adapter_sha256": sha256(adapter),
        "adapter_config_sha256": sha256(adapter_config),
        **evidence,
    }), parents=("adapter", "config"))


def plugins() -> tuple[StagePlugin, ...]:
    base = Port("qwen3.base_ref.v1", purpose="model_checkpoint")
    adapter = Port("qwen3.lora_weights.v1", purpose="model_checkpoint")
    config = Port("qwen3.lora_config.v1", purpose="model_checkpoint")
    tokens = Port("qwen3.causal_train.v1", purpose="training")
    cache = Port("qwen3.topk_cache.v1", purpose="training")
    fit_outputs = {
        "adapter": Output(adapter.kind, "adapters.safetensors", "model_checkpoint"),
        "config": Output(config.kind, "adapter_config.json", "model_checkpoint"),
        "fit": Output("qwen3.fit_report.v1", "fit.json", "evidence"),
    }
    return (
        StagePlugin(
            "score.qwen3_topk.v1", {"base": base, "adapter": adapter, "config": config, "tokens": tokens},
            {"cache": Output(cache.kind, "cache.json", "training")}, _score_config, _score,
        ),
        StagePlugin(
            "fit.qwen3_lora_kd.v1", {"base": base, "tokens": tokens, "cache": cache}, fit_outputs,
            lambda raw: _fit_config(raw, distill=True), _fit,
        ),
        StagePlugin(
            "fit.qwen3_lora_sft.v1", {"base": base, "tokens": tokens}, fit_outputs,
            lambda raw: _fit_config(raw, distill=False), _fit,
        ),
    )
