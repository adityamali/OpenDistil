"""Measure a fresh, CPU-only llama.cpp process against a sealed GGUF."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryFile
from time import monotonic, sleep

from opendistil.edge_compiler.qwen_gguf import verified_tool

_TEXT = "The cabin temperature is"


def _command_with_rss(command: list[str]) -> tuple[str, str, int, float]:
    # wait4 reports the high-water RSS of this exact child, including startup and model load.
    with TemporaryFile() as out, TemporaryFile() as err:
        start = monotonic()
        env = {name: value for name, value in os.environ.items() if not name.startswith(("DYLD_", "LLAMA_ARG_"))}
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env)
        deadline = start + 180
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            if monotonic() >= deadline:
                process.kill()
                process.wait()
                raise TimeoutError("llama.cpp CPU profile exceeded 180 seconds")
            sleep(0.025)
        elapsed = monotonic() - start
        err.seek(0)
        diagnostic = err.read().decode(errors="replace")
        if process.returncode:
            raise RuntimeError(f"{Path(command[0]).name} exited {process.returncode}: {diagnostic[-1800:]}")
        out.seek(0)
        peak = usage.ru_maxrss if platform.system() == "Darwin" else usage.ru_maxrss * 1024
        return out.read().decode(errors="replace"), diagnostic, peak, elapsed


def profile_gguf(model: Path, tools: Path, context: int, threads: int) -> dict:
    bench = verified_tool(tools, "llama-bench")
    with bench.open("rb") as binary:
        executable_sha = file_digest(binary, "sha256").hexdigest()
    prompt, decode = context - 1, 1
    arguments = [
        "--offline", "-m", str(model), "-p", "0", "-n", "0", "-pg", f"{prompt},{decode}",
        "-dev", "none", "-ngl", "0", "-nkvo", "1", "-nopo", "1", "-ctk", "f16", "-ctv", "f16",
        "-b", str(min(512, context)), "-ub", str(min(128, context)),
        "-t", str(threads), "--repack", "0", "-r", "1", "--no-warmup", "-o", "json",
    ]
    output, _, peak, elapsed = _command_with_rss([str(bench), *arguments])
    results = json.loads(output)
    if len(results) != 1:
        raise ValueError("Expected one combined llama.cpp prefill and decode result")
    result = results[0]
    if (result["n_prompt"], result["n_gen"], result["n_gpu_layers"]) != (prompt, decode, 0):
        raise ValueError("llama.cpp did not execute the requested CPU workload")
    tokenize = verified_tool(tools, "llama-tokenize")
    token_output, _, _, _ = _command_with_rss([
        str(tokenize), "--offline", "-m", str(model), "--ids", "--no-bos", "-p", _TEXT,
    ])
    ids = json.loads(token_output)
    completion = verified_tool(tools, "llama-completion")
    generated, diagnostic, _, _ = _command_with_rss([
        str(completion), "--offline", "-m", str(model), "-dev", "none", "-ngl", "0", "-nkvo",
        "--no-op-offload", "-t", str(threads), "-c", str(max(context, 16)), "-n", "2", "--ignore-eos",
        "--temp", "0", "--no-warmup", "--no-conversation", "--no-display-prompt", "--perf", "-p", _TEXT,
    ])
    timing = re.search(r"prompt eval time\s*=\s*([0-9.]+) ms", diagnostic)
    if not ids or not generated.strip():
        raise ValueError("llama.cpp short completion did not produce usable output")
    return {
        "runtime": "llama.cpp",
        "cpu_only": True,
        "executable_sha256": executable_sha,
        "peak_rss_bytes": peak,
        "peak_rss_source": "wait4.ru_maxrss (single fresh child process)",
        "prompt_tokens": prompt,
        "generated_tokens": decode,
        "workload": "llama-bench synthetic token IDs, combined prefill and one decode",
        "prefill_and_decode_ms": result["avg_ns"] / 1_000_000,
        "process_wall_ms": elapsed * 1000,
        "runtime_result": result,
        "arguments": arguments[:2] + [model.name] + arguments[3:],
        "text_smoke": {
            "prompt": _TEXT, "prompt_token_ids": ids, "text": generated.strip(),
            "prompt_eval_ms": float(timing[1]) if timing else None,
        },
    }
