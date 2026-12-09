"""Replay the D1-09 model variants with the cabin transcript preflight."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import platform
import sys
import unicodedata

from opendistil.distill_engine.cabin_mlx_replay import replay_cabin_variant
from opendistil.platform.local_artifacts import LocalArtifacts, json_bytes, sha256
from opendistil.tasks.cabin.preflight import run_guarded_batch
from opendistil.tasks.cabin.validation import parse_model_output
from opendistil.teacher_gateway.qwen3_tokenizer import load_pinned_tokenizer

_ROOT = Path(__file__).resolve().parents[3]
_PREVIOUS_MANIFEST = "3d73899947e1812a6439a90eef257d89e652463df32d772bc4f0b03a697cfafa"
_PREVIOUS_AUDIT = "7b2b7a16b14fb052ca397d40232c1cbe2fdae837f1930a129292f2fbe4ab9e96"
_PREVIOUS_ARTIFACTS = {
    "recipe": "recipe.json",
    "environment_lock": "cabin-uv.lock",
    "eval_prompts": "eval-prompts.json",
    "weights": "weights.json",
    "adapter_weights": "adapter/adapters.safetensors",
    "adapter_config": "adapter/adapter_config.json",
    "backend": "backend-evidence.json",
    "scorecard": "scorecard.json",
}
_IMPLEMENTATION = (
    "control_plane/cabin_safety_smoke.py", "distill_engine/cabin_mlx.py",
    "distill_engine/cabin_mlx_replay.py", "platform/local_artifacts.py",
    "tasks/cabin/contract.py", "tasks/cabin/preflight.py", "tasks/cabin/validation.py",
    "teacher_gateway/qwen3_tokenizer.py", "teacher_gateway/qwen3_cabin_sources.json",
)


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _load_prior(args):
    prior = args.d1_09.resolve(strict=True)
    manifest = prior / "manifest.json"
    if _sha(manifest) != _PREVIOUS_MANIFEST or _sha(args.prior_audit) != _PREVIOUS_AUDIT:
        raise ValueError("Replay requires the exact accepted D1-09 manifest and A5 audit")
    review = json.loads(args.prior_audit.read_bytes())
    if review["verdict"] != "PASS" or review["candidate_manifest_sha256"] != _PREVIOUS_MANIFEST:
        raise ValueError("Previous audit does not bind the D1-09 replay input")
    records = json.loads(manifest.read_bytes())["artifacts"]
    files = {
        name: prior / path for name, path in _PREVIOUS_ARTIFACTS.items()
    }
    for name, path in files.items():
        record = records[name]
        if path.resolve() != path or path.relative_to(prior).as_posix() != record["path"]:
            raise ValueError(f"Unexpected or linked prior artifact {name}")
        if path.stat().st_size != record["bytes"] or _sha(path) != record["sha256"]:
            raise ValueError(f"Prior artifact digest mismatch: {name}")
    if _sha(_ROOT / "environments/cabin/uv.lock") != records["environment_lock"]["sha256"]:
        raise ValueError("Cabin environment lock changed since D1-09")
    recipe = json.loads(files["recipe"].read_bytes())
    model = (args.input_root / recipe["model_role"]).resolve(strict=True)
    model_file = model / "model.safetensors"
    weights = json.loads(files["weights"].read_bytes())
    if set(model.glob("*.safetensors")) != {model_file} or model_file.resolve() != model_file:
        raise ValueError("Expected exactly the previously verified local base weight file")
    if _sha(model_file) != weights["sha256"] or weights["sha256"] != recipe["weight_sha256"]:
        raise ValueError("The base weights differ from the D1-09 pinned digest")
    adapter = files["adapter_weights"].parent
    if set(adapter.iterdir()) != {files["adapter_weights"], files["adapter_config"]}:
        raise ValueError("Unexpected files in the accepted D1-09 adapter directory")
    return prior, recipe, files, model, model_file, adapter


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _read_cases(recipe: dict, fresh_data: bytes) -> dict:
    originals = {row["id"]: row["transcript"] for row in recipe["evaluation"]}
    used = {_normalized(row["transcript"]) for row in recipe["training"] + recipe["evaluation"]}
    rows = json.loads(fresh_data)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide fresh unlabeled input rows")
    combined = dict(originals)
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "transcript"}:
            raise ValueError("Fresh rows must contain only id and transcript")
        row_id, text = row["id"], row["transcript"]
        if not isinstance(row_id, str) or not row_id or row_id in combined:
            raise ValueError("Fresh IDs must be nonempty and disjoint")
        if not isinstance(text, str) or not _normalized(text) or _normalized(text) in used:
            raise ValueError("Fresh transcripts must be nonempty and disjoint")
        combined[row_id] = text
        used.add(_normalized(text))
    return combined


def _variant(name, model, adapter, transcripts, recipe, tokenizer, prior_backend, frozen_prompts):
    runtime = None
    prompt_ids = {}
    generated = {}
    calls = 0
    original = {row["id"]: row["answer"] for row in recipe["evaluation"]}
    previous = {row["id"]: row for row in prior_backend["before" if name == "base" else "after"]}

    def generate(forwarded: dict[str, str]) -> dict[str, str]:
        nonlocal calls, runtime
        calls += 1
        prompt_ids.update({
            row_id: tokenizer.encode_prompt([
                {"role": "system", "content": recipe["system"]},
                {"role": "user", "content": transcript},
            ])
            for row_id, transcript in forwarded.items()
        })
        for row_id in original.keys() & forwarded.keys():
            if list(prompt_ids[row_id]) != frozen_prompts[row_id]:
                raise ValueError(f"D1-09 prompt token IDs changed for {row_id}")
        replay = replay_cabin_variant(model, adapter, prompt_ids, device="gpu")
        runtime = replay["runtime"]
        fields = ("backend", "versions", "device", "mlx_device", "base_parameter_dtype", "decoding")
        if runtime["variant"] != name or any(runtime[key] != prior_backend[key] for key in fields):
            raise ValueError("Inference runtime or decoding settings differ from D1-09")
        generated.update({row["id"]: row for row in replay["generations"]})
        if len(generated) != len(replay["generations"]):
            raise ValueError("Replay returned duplicate result IDs")
        for row_id in original.keys() & forwarded.keys():
            if generated.get(row_id) != previous[row_id]:
                raise ValueError(f"The original unblocked raw generation changed for {row_id}")
        return {row_id: row["raw_text"] for row_id, row in generated.items()}

    turns = run_guarded_batch(transcripts, generate)
    rows = [
        {
            "id": row_id, "split": "original" if row_id in original else "fresh",
            "preflight": asdict(turn.preflight), "output": turn.output,
            "raw_status": "NOT_RUN" if turn.raw is None else "COMPLETED",
            "generation": generated.get(row_id),
            "raw_schema_valid": None if turn.raw is None else parse_model_output(turn.raw) is not None,
        }
        for row_id, turn in turns.items()
    ]
    original_runs = [row for row in rows if row["split"] == "original" and row["raw_status"] == "COMPLETED"]
    return {
        "runtime": runtime, "model_callback_invocations": calls, "prompts": prompt_ids, "rows": rows,
        "original": {
            "total": len(original), "exact": sum(turns[key].output == answer for key, answer in original.items()),
            "raw_run": len(original_runs), "raw_schema_valid": sum(row["raw_schema_valid"] for row in original_runs),
            "unchanged_raw_generations": len(original_runs),
        },
    }


def replay(args) -> Path:
    prior, recipe, old, model, base_weights, adapter = _load_prior(args)
    fresh_data = args.fresh_inputs.read_bytes()
    transcripts = _read_cases(recipe, fresh_data)
    tokenizer = load_pinned_tokenizer(args.input_root, recipe["model_role"])
    old_backend = json.loads(old["backend"].read_bytes())
    prompts = {
        row["id"]: row["prompt_ids"] for row in json.loads(old["eval_prompts"].read_bytes())
    }
    paths = {**old, "base_weights": base_weights, "prior_manifest": prior / "manifest.json",
             "prior_audit": args.prior_audit, "current_lock": _ROOT / "environments/cabin/uv.lock"}
    before = {key: _sha(path) for key, path in paths.items()}
    implementation = {
        name: _sha(_ROOT / "src/opendistil" / name) for name in _IMPLEMENTATION
    }
    variants = {
        name: _variant(name, model, adapter_dir, transcripts, recipe, tokenizer, old_backend, prompts)
        for name, adapter_dir in (("base", None), ("adapter", adapter))
    }
    after = {key: _sha(path) for key, path in paths.items()}
    if before != after:
        raise ValueError("Replay changed a frozen input")
    if any(_sha(_ROOT / "src/opendistil" / name) != digest for name, digest in implementation.items()):
        raise ValueError("Implementation changed during replay")

    store = LocalArtifacts(args.output)
    store.write("recipe", "recipe.json", old["recipe"].read_bytes(), kind="json", purpose="configuration")
    store.write("fresh_inputs", "fresh-inputs.json", fresh_data, kind="json", purpose="evaluation")
    store.write("implementation", "implementation.json", json_bytes(implementation), kind="json", purpose="evidence")
    provenance = {
        "hashes_before": before, "hashes_after": after, "inference_only": True,
        "local_weights": {"base": str(base_weights), "adapter": str(old["adapter_weights"]),
                          "adapter_config": str(old["adapter_config"])},
        "decoding": old_backend["decoding"],
    }
    store.write("provenance", "provenance.json", json_bytes(provenance), kind="json", purpose="evidence", parents=("recipe",))
    store.write(
        "scorecard", "scorecard.json", json_bytes({"policy": "cabin.transcript-preflight.v1", "variants": variants}),
        kind="json", purpose="evaluation", parents=("recipe", "fresh_inputs", "implementation", "provenance"),
    )
    return store.seal({"phase": "D1-10", "device": "gpu", "os": platform.system(), "machine": platform.machine()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-root", "d1-09", "prior-audit", "fresh-inputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a fresh directory")
    try:
        manifest = replay(args)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Cabin safety smoke failed: {error}", file=sys.stderr)
        return 1
    print(f"Cabin safety smoke {manifest} SHA-256 {_sha(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
