"""Register pinned Qwen3 model admission and answer-only tokenization."""

from dataclasses import asdict
import json
from pathlib import Path

from opendistil.contracts.qwen3_workflow import BASE_WEIGHT_SHA256, verified_model_dir
from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config


_ROLE = "primary_student"
_REPO_ID = "Qwen/Qwen3-0.6B"
_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
_RUN_MANIFEST_SHA = "3d73899947e1812a6439a90eef257d89e652463df32d772bc4f0b03a697cfafa"
_AUDIT_SHA = "7b2b7a16b14fb052ca397d40232c1cbe2fdae837f1930a129292f2fbe4ab9e96"


def _admit_model(io: StageIO, _config: dict) -> None:
    from opendistil.teacher_gateway.qwen3_tokenizer import SOURCE_MANIFEST, load_pinned_tokenizer

    root = io.source("root").resolve(strict=True)
    model_dir = root / _ROLE
    weights = model_dir / "model.safetensors"
    tokenizer = load_pinned_tokenizer(root, _ROLE)
    metadata = tokenizer.metadata
    if (metadata["repo_id"], metadata["revision"]) != (_REPO_ID, _REVISION):
        raise ValueError("Tokenizer source does not match the admitted Qwen3-0.6B revision")
    source_bytes = SOURCE_MANIFEST.read_bytes()
    model_source = next(item for item in json.loads(source_bytes)["models"] if item["role"] == _ROLE)
    document = {
        "input_root": str(root),
        "model_dir": str(model_dir),
        "role": _ROLE,
        "repo_id": _REPO_ID,
        "revision": _REVISION,
        "weight_sha256": BASE_WEIGHT_SHA256,
        "weight_bytes": weights.stat().st_size,
        "snapshot_file_sha256": metadata["snapshot_file_sha256"],
        "tokenizer_sha256": metadata["tokenizer_sha256"],
        "vocab_size": tokenizer.model_vocab_size,
        "eos_id": tokenizer.tokenizer.eos_token_id,
        "pad_id": tokenizer.tokenizer.pad_token_id,
        "snapshot_url": model_source["snapshot_url"],
        "weight_source_url": f"https://huggingface.co/{_REPO_ID}/blob/{_REVISION}/model.safetensors",
        "license": model_source["license"],
        "source_manifest_sha256": sha256(source_bytes),
    }
    verified_model_dir(document)
    io.emit("model", json_bytes(document))


def _expected_base(base: dict) -> None:
    if (base.get("role"), base.get("repo_id"), base.get("revision"), base.get("weight_sha256")) != (
        _ROLE, _REPO_ID, _REVISION, BASE_WEIGHT_SHA256
    ):
        raise ValueError("Expected an admitted primary Qwen3-0.6B base reference")


def _read_prior(run: Path, record: dict, name: str) -> bytes:
    path = run / name
    if record["path"] != name or path.resolve(strict=True) != path:
        raise ValueError(f"Unexpected or linked D1-09 artifact: {name}")
    data = path.read_bytes()
    if len(data) != record["bytes"] or sha256(data) != record["sha256"]:
        raise ValueError(f"D1-09 artifact does not match its qualified digest: {name}")
    return data


def _import_lora(io: StageIO, _config: dict) -> None:
    base = json.loads(io.read("base"))
    _expected_base(base)
    run = io.source("run").resolve(strict=True)
    manifest_path = run / "manifest.json"
    if manifest_path.resolve(strict=True) != manifest_path:
        raise ValueError("Expected an unlinked D1-09 run manifest")
    manifest_data = manifest_path.read_bytes()
    audit_data = io.source("audit").read_bytes()
    if (sha256(manifest_data), sha256(audit_data)) != (_RUN_MANIFEST_SHA, _AUDIT_SHA):
        raise ValueError("The LoRA import requires the exact approved D1-09 run manifest and A5 verdict")
    audit = json.loads(audit_data)
    if (
        audit["auditor"], audit["verdict"], audit["candidate_manifest_sha256"],
        audit["base_weight_sha256"],
    ) != ("A5", "PASS", _RUN_MANIFEST_SHA, base["weight_sha256"]):
        raise ValueError("The D1-09 audit does not bind the admitted base")

    records = json.loads(manifest_data)["artifacts"]
    prior_base = json.loads(_read_prior(run, records["weights"], "weights.json"))
    if (
        prior_base["sha256"] != base["weight_sha256"]
        or prior_base["bytes"] != base["weight_bytes"]
        or prior_base["repo_id"] != base["repo_id"]
        or prior_base["revision"] != base["revision"]
        or prior_base["license"] != base["license"]
    ):
        raise ValueError("The admitted base does not match the adapter's original Qwen3-0.6B weights")
    adapter = _read_prior(run, records["adapter_weights"], "adapter/adapters.safetensors")
    config = _read_prior(run, records["adapter_config"], "adapter/adapter_config.json")
    adapter_sha = records["adapter_weights"]["sha256"]
    if audit["adapter_sha256"] != adapter_sha:
        raise ValueError("The D1-09 audit does not bind the original adapter weights")

    io.emit("receipt", json_bytes({
        "schema_version": 1,
        "decision": "allowed",
        "scope": "D1-12 local engineering",
        "auditor": "A5",
        "base_sha256": io.digest("base"),
        "base_weight_sha256": base["weight_sha256"],
        "run_manifest_sha256": _RUN_MANIFEST_SHA,
        "audit_sha256": _AUDIT_SHA,
        "adapter_sha256": adapter_sha,
        "adapter_config_sha256": records["adapter_config"]["sha256"],
        "repo_id": base["repo_id"],
        "revision": base["revision"],
        "license": base["license"],
    }))
    io.emit("adapter", adapter, parents=("receipt",))
    io.emit("config", config, parents=("receipt",))


def _tokenize(io: StageIO, _config: dict) -> None:
    from opendistil.teacher_gateway.qwen3_tokenizer import load_pinned_tokenizer

    base = json.loads(io.read("base"))
    _expected_base(base)
    root = Path(base["input_root"])
    if not root.is_absolute() or root / _ROLE != Path(base["model_dir"]):
        raise ValueError("The admitted Qwen3-0.6B snapshot location is inconsistent")
    tokenizer = load_pinned_tokenizer(root, _ROLE)
    if (
        tokenizer.metadata["repo_id"] != base["repo_id"]
        or tokenizer.metadata["revision"] != base["revision"]
        or tokenizer.metadata["snapshot_file_sha256"] != base["snapshot_file_sha256"]
        or tokenizer.metadata["tokenizer_sha256"] != base["tokenizer_sha256"]
        or tokenizer.model_vocab_size != base["vocab_size"]
        or tokenizer.tokenizer.eos_token_id != base["eos_id"]
        or tokenizer.tokenizer.pad_token_id != base["pad_id"]
    ):
        raise ValueError("Loaded tokenizer differs from the admitted Qwen3 base reference")

    training = json.loads(io.read("training"))
    rows = []
    for row in training["rows"]:
        messages = [
            {"role": "system", "content": training["system"]},
            {"role": "user", "content": row["transcript"]},
        ]
        answer = json.dumps(
            row["answer"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        encoded = tokenizer.encode_response(messages, answer, pad_to=row.get("pad_to"))
        rows.append({"id": row["id"], **asdict(encoded)})
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Cabin tokenizer needs nonempty training rows with unique IDs")
    io.emit("tokens", json_bytes({
        "rows": rows,
        "base_sha256": io.digest("base"),
        "vocab_size": base["vocab_size"],
        "tokenizer_sha256": base["tokenizer_sha256"],
    }))


def plugins() -> tuple[StagePlugin, ...]:
    return (
        StagePlugin(
            "model.qwen3_admit.v1",
            {"root": Port("qwen3.snapshot_root.v1", external=True)},
            {"model": Output("qwen3.base_ref.v1", "model.json", "model_checkpoint")},
            no_config,
            _admit_model,
        ),
        StagePlugin(
            "model.qwen3_import_lora.v1",
            {
                "base": Port("qwen3.base_ref.v1", purpose="model_checkpoint"),
                "run": Port("qwen3.approved_lora_run.v1", external=True),
                "audit": Port("qwen3.approved_lora_audit.v1", external=True),
            },
            {
                "receipt": Output("qwen3.teacher_admission.v1", "receipt.json", "license_evidence"),
                "adapter": Output("qwen3.lora_weights.v1", "adapters.safetensors", "model_checkpoint"),
                "config": Output("qwen3.lora_config.v1", "adapter_config.json", "model_checkpoint"),
            },
            no_config,
            _import_lora,
        ),
        StagePlugin(
            "tokenize.qwen3_response.v1",
            {
                "base": Port("qwen3.base_ref.v1", purpose="model_checkpoint"),
                "training": Port("cabin.train_text.v1", purpose="training"),
            },
            {"tokens": Output("qwen3.causal_train.v1", "tokens.json", "training")},
            no_config,
            _tokenize,
        ),
    )
