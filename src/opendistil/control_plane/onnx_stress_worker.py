"""Measure a full-context workload in a fresh CPU process."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter


PROMPT_SEED = "OpenDistil measures CPU inference with a bounded context."


def run(model_dir: Path, context: int, decode: int, threads: int, chunk: int, mapped_weights: bool) -> dict:
    import numpy as np
    import onnxruntime_genai as genai

    document = json.loads((model_dir / "genai_config.json").read_bytes())
    decoder = document["model"]["decoder"]
    options = {
        "intra_op_num_threads": threads,
        "inter_op_num_threads": 1,
        "enable_cpu_mem_arena": False,
        "enable_mem_pattern": False,
    }
    if mapped_weights:
        options["session.use_external_initializer_file_buffers_directly"] = "1"
    config = genai.Config(str(model_dir))
    config.clear_providers()
    config.overlay(json.dumps({"model": {"decoder": {"session_options": options}}}))
    start_load = perf_counter()
    model = genai.Model(config)
    loaded = perf_counter()
    if model.device_type != "CPU":
        raise RuntimeError(f"Expected CPU, observed {model.device_type}")
    seed = np.asarray(genai.Tokenizer(model).encode(PROMPT_SEED), dtype=np.int32)
    prompt = np.resize(seed, context - decode)
    params = genai.GeneratorParams(model)
    params.set_search_options(batch_size=1, max_length=context + 1, min_length=context, do_sample=False)
    gen = genai.Generator(model, params)
    start = perf_counter()
    for begin in range(0, len(prompt), chunk):
        gen.append_tokens(prompt[begin:begin + chunk])
    prefill = perf_counter()
    if gen.token_count() != len(prompt):
        raise RuntimeError("Decoder did not retain the full prompt")
    generated = []
    first = None
    for _ in range(decode):
        if gen.is_done():
            raise RuntimeError("Decoder stopped before the full context")
        gen.generate_next_token()
        if first is None:
            first = perf_counter()
        generated.append(int(gen.get_next_tokens()[0]))
    end_decode = perf_counter()
    logits = gen.get_logits()
    sequence = gen.get_sequence(0)
    if (gen.token_count() != context or not np.array_equal(sequence[:len(prompt)], prompt)
            or sequence[len(prompt):].tolist() != generated
            or logits.shape != (1, 1, document["model"]["vocab_size"]) or not np.isfinite(logits).all()):
        raise RuntimeError("Decoder did not retain the exact prompt and complete generation")
    # The terminal logits call commits the last sampled token. Inspect the native present-key tensor.
    key = gen.get_output(decoder["outputs"]["present_key_names"] % 0)
    expected_shape = (1, decoder["num_key_value_heads"], decoder["head_size"])
    terminal_key = key[:, :, context - 1, :]
    if terminal_key.shape != expected_shape or not np.isfinite(terminal_key).all() or not np.any(terminal_key):
        raise RuntimeError("Final context position has no finite, populated KV entry")
    end = perf_counter()
    return {
        "pid": os.getpid(), "provider": "CPUExecutionProvider", "device_type": model.device_type,
        "genai_version": genai.__version__, "genai_commit": genai.__commit__, "session_options": options,
        "seed_token_ids": seed.tolist(), "prompt_tokens": len(prompt), "generated_tokens": len(generated),
        "generated_token_ids": generated, "sequence_tokens": len(sequence),
        "final_logits_shape": list(logits.shape), "present_key_shape": list(key.shape),
        "present_key_dtype": str(key.dtype), "last_committed_position": len(sequence) - 1,
        "load_seconds": loaded - start_load, "prefill_seconds": prefill - start,
        "first_token_seconds": first - start, "decode_seconds": end_decode - prefill,
        "total_seconds": end - start,
    }


if __name__ == "__main__":
    directory, context, decode, threads, chunk, mapped = sys.argv[1:]
    result = run(Path(directory), int(context), int(decode), int(threads), int(chunk), mapped == "1")
    print(json.dumps(result, allow_nan=False))
