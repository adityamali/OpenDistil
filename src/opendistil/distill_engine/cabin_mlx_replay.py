"""Inference-only replay with the audited cabin smoke decoder."""

from __future__ import annotations

import gc
import json
from importlib.metadata import version
from pathlib import Path

from opendistil.distill_engine.cabin_mlx import _MAX_NEW_TOKENS, _generate, _token_ids


def replay_cabin_variant(
    model_dir: Path,
    adapter_dir: Path | None,
    prompts: dict[str, tuple[int, ...]],
    *,
    device: str,
) -> dict:
    """Decode preflight-approved prompt IDs with one admitted local model variant."""
    if device not in {"metal", "gpu", "cpu"}:
        raise ValueError("MLX cabin device must be metal, gpu or cpu")
    if not prompts or any(type(row_id) is not str or not row_id for row_id in prompts):
        raise ValueError("Replay requires at least one prompt with a nonempty string ID")

    model_dir = model_dir.resolve(strict=True)
    if not model_dir.is_dir() or not any(path.is_file() for path in model_dir.glob("model*.safetensors")):
        raise ValueError("Replay requires a local model checkpoint with Safetensors weights")
    config = json.loads((model_dir / "config.json").read_bytes())
    vocab_size = config.get("vocab_size")
    if config.get("model_type") != "qwen3" or type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("Replay requires a Qwen3 model config with a positive vocabulary size")
    verified_prompts = {
        row_id: _token_ids(prompt, f"prompt {row_id!r}", vocab_size)
        for row_id, prompt in prompts.items()
    }
    if adapter_dir is not None:
        adapter_dir = adapter_dir.resolve(strict=True)
        if not all((adapter_dir / name).is_file() for name in ("adapter_config.json", "adapters.safetensors")):
            raise ValueError("Replay requires both files from the saved MLX LoRA adapter")

    import mlx.core as mx

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    try:
        return _replay_on_device(model_dir, adapter_dir, verified_prompts, device)
    finally:
        try:
            gc.collect()
            mx.clear_cache()
        finally:
            mx.set_default_device(previous_device)


def _replay_on_device(
    model_dir: Path, adapter_dir: Path | None, prompts: dict[str, tuple[int, ...]], device: str
) -> dict:
    import mlx.core as mx
    from mlx_lm import load

    mx.reset_peak_memory()
    model, tokenizer, config = load(
        model_dir,
        adapter_path=None if adapter_dir is None else str(adapter_dir),
        tokenizer_config={"local_files_only": True, "trust_remote_code": False},
        return_config=True,
    )
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    configured_stop = config["eos_token_id"]
    stop_ids = {configured_stop} if type(configured_stop) is int else set(configured_stop)
    if eos_id not in stop_ids or pad_id is None:
        raise ValueError("Replay requires matching Qwen3 EOS and padding tokens")
    model.eval()
    generations = _generate(model, tokenizer, prompts, stop_ids)
    return {
        "runtime": {
            "backend": "mlx-lm",
            "versions": {"mlx": version("mlx"), "mlx-lm": version("mlx-lm")},
            "device": device,
            "mlx_device": str(mx.default_device()),
            "base_parameter_dtype": str(model.model.embed_tokens.weight.dtype),
            "variant": "base" if adapter_dir is None else "adapter",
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
            },
        },
        "generations": generations,
    }
