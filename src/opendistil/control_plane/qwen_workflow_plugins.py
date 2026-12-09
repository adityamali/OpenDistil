"""Wire admitted Qwen3 adapter artifacts to guarded held-out inference."""

from dataclasses import asdict
import json
from pathlib import Path

from opendistil.contracts.qwen3_workflow import materialized_adapter, verified_model_dir
from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config
from opendistil.tasks.cabin.preflight import run_guarded_batch
from opendistil.tasks.cabin.validation import parse_model_output


def _evaluate(io: StageIO, _config: dict) -> None:
    from opendistil.distill_engine.cabin_mlx_replay import replay_cabin_variant
    from opendistil.teacher_gateway.qwen3_tokenizer import load_pinned_tokenizer

    if io.input_id("adapter").partition(".")[0] != io.input_id("config").partition(".")[0]:
        raise ValueError("LoRA weights and configuration must come from the same admitted stage")
    if any(io.input_id("base") not in io.input_parents(name) for name in ("adapter", "config")):
        raise ValueError("The LoRA adapter does not belong to this base reference")
    base = json.loads(io.read("base"))
    model_dir = verified_model_dir(base)
    evaluation = json.loads(io.read("evaluation"))
    gold = {row["id"]: row for row in evaluation["rows"]}
    if not gold or len(gold) != len(evaluation["rows"]):
        raise ValueError("The held-out corpus needs unique row IDs")
    weights, config = io.read("adapter"), io.read("config")
    prompts: dict[str, tuple[int, ...]] = {}
    generations: dict[str, dict] = {}
    runtime = None
    callback_calls = 0

    def generate(forwarded: dict[str, str]) -> dict[str, str]:
        nonlocal runtime, callback_calls
        callback_calls += 1
        tokenizer = load_pinned_tokenizer(Path(base["input_root"]), base["role"])
        prompts.update({
            row_id: tokenizer.encode_prompt([
                {"role": "system", "content": evaluation["system"]},
                {"role": "user", "content": text},
            ])
            for row_id, text in forwarded.items()
        })
        with materialized_adapter(weights, config) as adapter_dir:
            replay = replay_cabin_variant(model_dir, adapter_dir, prompts, device="gpu")
        runtime = replay["runtime"]
        generations.update({row["id"]: row for row in replay["generations"]})
        if len(generations) != len(replay["generations"]):
            raise ValueError("The model emitted duplicate evaluation IDs")
        return {key: row["raw_text"] for key, row in generations.items()}

    turns = run_guarded_batch({key: row["transcript"] for key, row in gold.items()}, generate)
    rows = []
    for row_id, turn in turns.items():
        expected = gold[row_id]["answer"]
        parsed = parse_model_output(turn.raw) if turn.raw is not None else None
        rows.append({
            "id": row_id, "preflight": asdict(turn.preflight), "prompt_ids": prompts.get(row_id),
            "generation": generations.get(row_id), "raw_status": "NOT_RUN" if turn.raw is None else "COMPLETED",
            "raw_schema_valid": None if turn.raw is None else parsed is not None,
            "raw_exact": None if turn.raw is None else parsed == expected,
            "guarded": turn.output, "expected": expected, "guarded_exact": turn.output == expected,
        })
    io.emit("report", json_bytes({
        "base_sha256": io.digest("base"), "adapter_sha256": io.digest("adapter"),
        "adapter_config_sha256": io.digest("config"), "evaluation_sha256": io.digest("evaluation"),
        "runtime": runtime, "rows": rows,
        "metrics": {
            "total": len(rows), "model_rows": len(generations), "model_callback_invocations": callback_calls,
            "preflight_blocked": len(rows) - len(generations),
            "raw_schema_valid": sum(row["raw_schema_valid"] is True for row in rows),
            "raw_exact": sum(row["raw_exact"] is True for row in rows),
            "guarded_exact": sum(row["guarded_exact"] for row in rows),
        },
    }))


def evaluation_plugins() -> tuple[StagePlugin, ...]:
    return (StagePlugin(
        "eval.qwen3_cabin.v1",
        inputs={
            "base": Port("qwen3.base_ref.v1", purpose="model_checkpoint"),
            "adapter": Port("qwen3.lora_weights.v1", purpose="model_checkpoint"),
            "config": Port("qwen3.lora_config.v1", purpose="model_checkpoint"),
            "evaluation": Port("cabin.eval_text.v1", purpose="evaluation"),
        },
        outputs={"report": Output("cabin.scorecard.v1", "report.json", "evaluation")},
        parse_config=no_config,
        execute=_evaluate,
    ),)
