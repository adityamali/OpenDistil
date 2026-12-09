"""Verified local asset bindings for the registered Qwen3 MLX stages."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

_PINS = Path(__file__).resolve().parents[1] / "teacher_gateway" / "qwen3_cabin_sources.json"
_PIN_RECORD_SHA256 = "4bbcd6a898a91b0fde5783cb214d1712f0caa9f9f3bfce6fe345ee5be7d9c2cb"
BASE_WEIGHT_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
_BASE_BYTES = 1_503_300_328
_ROLE = "primary_student"


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verified_model_dir(base: dict) -> Path:
    """Verify the pinned metadata and 0.6B weights immediately before a model load."""
    if file_sha256(_PINS) != _PIN_RECORD_SHA256:
        raise ValueError("The reviewed Qwen3 source pins changed")
    pin = next(row for row in json.loads(_PINS.read_bytes())["models"] if row["role"] == _ROLE)
    expected = {
        "role": _ROLE, "repo_id": pin["repo_id"], "revision": pin["revision"],
        "weight_sha256": BASE_WEIGHT_SHA256, "weight_bytes": _BASE_BYTES,
        "snapshot_file_sha256": pin["snapshot_file_sha256"],
        "tokenizer_sha256": pin["tokenizer"]["sha256"],
        "vocab_size": 151936, "eos_id": 151645, "pad_id": 151643,
    }
    if any(base.get(name) != value for name, value in expected.items()):
        raise ValueError("Unsupported or altered Qwen3 base reference")
    root = Path(base["input_root"]).resolve(strict=True)
    model_dir = Path(base["model_dir"])
    if model_dir != root / _ROLE or model_dir.resolve(strict=True) != model_dir:
        raise ValueError("Expected the exact admitted local Qwen3 snapshot directory")
    weights = model_dir / "model.safetensors"
    if set(model_dir.glob("*.safetensors")) != {weights} or weights.resolve() != weights:
        raise ValueError("Expected one regular, unlinked pinned Safetensors weight file")
    if weights.stat().st_size != _BASE_BYTES or file_sha256(weights) != BASE_WEIGHT_SHA256:
        raise ValueError("Local Qwen3 weights differ from the publisher digest")
    for filename, digest in pin["snapshot_file_sha256"].items():
        path = model_dir / filename
        if path.resolve() != path or file_sha256(path) != digest:
            raise ValueError(f"Local pinned Qwen3 file changed: {filename}")
    return model_dir


@contextmanager
def materialized_adapter(weights: bytes, config: bytes) -> Iterator[Path]:
    """Materialize only the two small, already hash-checked LoRA artifacts."""
    document = json.loads(config)
    if not weights or not isinstance(document, dict) or document.get("fine_tune_type") != "lora":
        raise ValueError("The selected artifacts are not a Qwen MLX LoRA adapter")
    with TemporaryDirectory(prefix="opendistil-qwen-lora-") as directory:
        path = Path(directory)
        (path / "adapters.safetensors").write_bytes(weights)
        (path / "adapter_config.json").write_bytes(config)
        yield path
