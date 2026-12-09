"""Run the pinned Qwen3 tokenizer gate or the local cabin smoke."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from opendistil.platform.local_artifacts import LocalArtifacts, json_bytes, sha256
from opendistil.tasks.cabin.contract import guard_output
from opendistil.tasks.cabin.validation import parse_model_output
from opendistil.teacher_gateway.qwen3_tokenizer import (
    SOURCE_MANIFEST,
    TokenizerFixture,
    verify_cabin_tokenizers,
)

_ROOT = Path(__file__).resolve().parents[3]


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _recipe(path: Path) -> tuple[bytes, dict]:
    data = path.read_bytes()
    recipe = json.loads(data)
    if recipe["id"] != "qwen3-cabin-smoke.v1" or recipe["model_role"] != "primary_student":
        raise ValueError("The local smoke supports only the pinned primary Qwen3 student")
    rows = recipe["training"] + recipe["evaluation"]
    if len(recipe["training"]) != 2 or not recipe["evaluation"]:
        raise ValueError("The smoke uses two training rows and a separate evaluation set")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Fixture IDs must be unique")
    if len({row["transcript"] for row in rows}) != len(rows):
        raise ValueError("Training and evaluation transcripts must be disjoint")
    if any(guard_output(_canonical(row["answer"])) != row["answer"] for row in rows):
        raise ValueError("A first-party fixture answer violates the cabin guard")
    return data, recipe


def _fixtures(recipe: dict) -> list[TokenizerFixture]:
    return [
        TokenizerFixture(
            id=row["id"],
            messages=[
                {"role": "system", "content": recipe["system"]},
                {"role": "user", "content": row["transcript"]},
            ],
            answer=_canonical(row["answer"]),
            pad_to=row.get("pad_to"),
        )
        for row in recipe["training"] + recipe["evaluation"]
    ]


def _json(store: LocalArtifacts, name: str, filename: str, value: object, parents: tuple[str, ...] = ()):
    store.write(
        name, filename, json_bytes(value), kind="json", purpose="evidence", parents=parents
    )


def _tokenizer_gate(args: argparse.Namespace) -> None:
    recipe_data, recipe = _recipe(args.recipe)
    fixtures = _fixtures(recipe)
    result = verify_cabin_tokenizers(args.input_root, fixtures)
    store = LocalArtifacts(args.output)
    store.write("recipe", "recipe.json", recipe_data, kind="json", purpose="configuration")
    _json(store, "fixtures", "fixtures.json", [asdict(fixture) for fixture in fixtures], ("recipe",))
    _json(store, "tokenizer_evidence", "tokenizer-evidence.json", result, ("recipe", "fixtures"))
    path = store.seal({"phase": "tokenizer_gate"})
    print(f"Tokenizer gate evidence {path} SHA-256 {sha256(path.read_bytes())}")


def _verified_gate(args: argparse.Namespace, recipe_data: bytes, recipe: dict) -> dict[str, bytes]:
    documents = {
        "fixtures": (args.gate / "fixtures.json").read_bytes(),
        "tokenizer_evidence": (args.gate / "tokenizer-evidence.json").read_bytes(),
        "tokenizer_audit": args.gate_audit.read_bytes(),
    }
    audit = json.loads(documents["tokenizer_audit"])
    expected = {
        "verdict": "PASS",
        "auditor": "A5",
        "recipe_sha256": sha256(recipe_data),
        "fixtures_sha256": sha256(documents["fixtures"]),
        "tokenizer_evidence_sha256": sha256(documents["tokenizer_evidence"]),
    }
    if any(audit.get(key) != value for key, value in expected.items()):
        raise ValueError("A5 tokenizer verdict does not bind this recipe and its exact evidence")
    fixtures = _fixtures(recipe)
    if json_bytes([asdict(row) for row in fixtures]) != documents["fixtures"]:
        raise ValueError("Current fixtures differ from the independently verified fixtures")
    if json_bytes(verify_cabin_tokenizers(args.input_root, fixtures)) != documents["tokenizer_evidence"]:
        raise ValueError("Tokenizer evidence changed after the independent gate")
    return documents


def _pinned_weights(args: argparse.Namespace, recipe: dict) -> tuple[Path, dict]:
    source = next(
        model for model in json.loads(SOURCE_MANIFEST.read_bytes())["models"]
        if model["role"] == recipe["model_role"]
    )
    model_dir = args.input_root / source["role"]
    weight_path = model_dir / "model.safetensors"
    with weight_path.open("rb") as weights:
        weight_hash = file_digest(weights, "sha256").hexdigest()
    if weight_hash != recipe["weight_sha256"]:
        raise ValueError("Local model weights differ from the frozen publisher digest")
    source_url = (
        f'https://huggingface.co/{source["repo_id"]}/blob/{source["revision"]}/model.safetensors'
    )
    if source_url != recipe["weight_source"]:
        raise ValueError("Weight evidence does not bind the pinned model revision")
    return model_dir, {
        "repo_id": source["repo_id"], "revision": source["revision"],
        "source_url": source_url, "license": source["license"],
        "sha256": weight_hash, "bytes": weight_path.stat().st_size,
        "local_path": str(weight_path.resolve()),
    }


def _score(generation: list[dict], gold: list[dict]) -> dict:
    if [row["id"] for row in generation] != [row["id"] for row in gold]:
        raise ValueError("Generation does not cover the frozen evaluation rows in order")
    rows = []
    for generated, expected in zip(generation, gold, strict=True):
        raw = generated["raw_text"]
        parsed = parse_model_output(raw)
        guarded = guard_output(raw)
        rows.append({
            **generated, "expected": expected["answer"], "guarded": guarded,
            "raw_schema_valid": parsed is not None,
            "raw_exact": parsed == expected["answer"],
            "guarded_schema_valid": parse_model_output(_canonical(guarded)) is not None,
            "guarded_exact": guarded == expected["answer"],
        })
    metrics = {"count": len(rows)}
    for name in ("raw_schema_valid", "raw_exact", "guarded_schema_valid", "guarded_exact"):
        metrics[name] = sum(row[name] for row in rows)
    return {"metrics": metrics, "rows": rows}


def _real_smoke(args: argparse.Namespace) -> None:
    recipe_data, recipe = _recipe(args.recipe)
    gate = _verified_gate(args, recipe_data, recipe)
    model_dir, weight_evidence = _pinned_weights(args, recipe)
    report = json.loads(gate["tokenizer_evidence"])
    encodings = report["roles"][recipe["model_role"]]["fixtures"]
    train_rows = [{"id": row["id"], **encodings[row["id"]]} for row in recipe["training"]]
    eval_rows = [
        {"id": row["id"], "prompt_ids": encodings[row["id"]]["prompt_ids"]}
        for row in recipe["evaluation"]
    ]

    from opendistil.distill_engine.cabin_mlx import run_cabin_mlx

    store = LocalArtifacts(args.output)
    store.write("recipe", "recipe.json", recipe_data, kind="json", purpose="configuration")
    for name, data in gate.items():
        store.write(name, name.replace("_", "-") + ".json", data, kind="json", purpose="evidence")
    store.write(
        "source_manifest", "source-manifest.json", SOURCE_MANIFEST.read_bytes(),
        kind="json", purpose="source_pins",
    )
    store.write(
        "environment_lock", "cabin-uv.lock", (_ROOT / "environments/cabin/uv.lock").read_bytes(),
        kind="lock", purpose="environment",
    )
    _json(store, "weights", "weights.json", weight_evidence, ("recipe", "source_manifest"))
    _json(store, "training_inputs", "training-inputs.json", train_rows, ("recipe", "tokenizer_evidence"))
    _json(store, "eval_prompts", "eval-prompts.json", eval_rows, ("recipe", "tokenizer_evidence"))
    _json(store, "implementation", "implementation.json", {
        path.relative_to(_ROOT).as_posix(): sha256(path.read_bytes())
        for path in sorted((_ROOT / "src/opendistil").rglob("*.py"))
    })
    evidence = run_cabin_mlx(model_dir, store.root / "adapter", train_rows, eval_rows, device=args.device)
    for name, filename in (
        ("adapter_weights", "adapter/adapters.safetensors"),
        ("adapter_config", "adapter/adapter_config.json"),
    ):
        store.register_file(
            name, filename, kind=Path(filename).suffix[1:], purpose="local_smoke",
            parents=("weights", "training_inputs", "tokenizer_audit", "environment_lock", "implementation"),
        )
    _json(store, "backend", "backend-evidence.json", evidence, (
        "adapter_weights", "adapter_config", "eval_prompts", "weights",
    ))
    scorecard = {name: _score(evidence[name], recipe["evaluation"]) for name in ("before", "after")}
    if any(group["metrics"]["guarded_schema_valid"] != len(eval_rows) for group in scorecard.values()):
        raise ValueError("The guard emitted an invalid final result")
    _json(store, "scorecard", "scorecard.json", scorecard, ("backend", "recipe"))
    manifest = store.seal({
        "phase": "qwen3_0_6b_local_cabin_smoke", "machine": platform.machine(),
        "os": platform.system(), "python": platform.python_version(),
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "transformers": version("transformers"),
        "device": evidence["device"],
    })
    print(json.dumps({
        "manifest": str(manifest), "manifest_sha256": sha256(manifest.read_bytes()),
        "metrics": {name: result["metrics"] for name, result in scorecard.items()},
    }, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tokenizer-gate", "smoke"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--gate-audit", type=Path)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args(argv)
    if args.stage == "smoke" and (args.gate is None or args.gate_audit is None):
        parser.error("smoke requires --gate and --gate-audit")
    try:
        if args.stage == "smoke":
            _real_smoke(args)
        else:
            _tokenizer_gate(args)
    except (KeyError, OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"Cabin smoke failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
