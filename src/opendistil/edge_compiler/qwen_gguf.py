"""Offline Qwen3 LoRA fusion and Q4_K_M export using pinned llama.cpp tools."""

from __future__ import annotations

import ctypes
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


LLAMA_BUILD = "b12957"
LLAMA_COMMIT = "c1d374661d60cfe7c5902daa29324c1c70aa4b1a"
_BINARY_SHA256 = "b442e7ec35d8e24e3c56f55505caf0cfd08e42804f4052677ea13f80123ba68a"
_SOURCE_SHA256 = "cb68a233c4a6d5e4ee685ccf2b325d767cbf0e1e34696ce1d9ec54b7514950c5"
_TOOL_NAMES = frozenset({"llama-bench", "llama-completion", "llama-quantize", "llama-tokenize"})
_MODEL_METADATA = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                   "vocab.json", "merges.txt", "LICENSE")
_SUPPORTED_PROJECTIONS = frozenset({"self_attn.q_proj", "self_attn.v_proj"})
_MAX_ARTIFACT_BYTES = 600_000_000


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _verified_archive(path: Path, expected: str) -> Path:
    if not path.is_file() or _digest(path) != expected:
        raise ValueError(f"Expected the pinned llama.cpp archive: {path.name}")
    return path


def _verify_extracted(archive: tarfile.TarFile, member: tarfile.TarInfo, path: Path) -> None:
    if member.issym():
        if not path.is_symlink() or os.readlink(path) != member.linkname:
            raise ValueError(f"Extracted tool link differs from the pinned archive: {path.name}")
        return
    if not member.isfile() or not path.is_file() or path.is_symlink() or path.stat().st_size != member.size:
        raise ValueError(f"Missing or invalid tool file: {path.name}")
    with archive.extractfile(member) as handle:
        if _digest(path) != file_digest(handle, "sha256").hexdigest():
            raise ValueError(f"Extracted tool differs from the pinned archive: {path.name}")


def verified_tool(tool_dir: Path, name: str) -> Path:
    """Verify the requested binary and its local dylibs against the published archive."""
    if name not in _TOOL_NAMES:
        raise ValueError(f"Unrecognized llama.cpp executable: {name}")
    tools = Path(tool_dir).resolve(strict=True)
    binary_dir = tools / "bin"
    binaries = _verified_archive(tools / "macos-arm64.tar.gz", _BINARY_SHA256)
    libraries = set()
    found = False
    with tarfile.open(binaries, "r:gz") as archive:
        for member in archive:
            relative = member.name.removeprefix(f"llama-{LLAMA_BUILD}/")
            if "/" in relative or (relative != name and not relative.endswith(".dylib")):
                continue
            _verify_extracted(archive, member, binary_dir / relative)
            if relative == name:
                found = True
            else:
                libraries.add(relative)
    path = binary_dir / name
    if not found or not os.access(path, os.X_OK) or libraries != {item.name for item in binary_dir.glob("*.dylib")}:
        raise ValueError(f"Missing pinned {name} or incorrect llama.cpp dylib layout")
    return path


def _verified_converter(tool_dir: Path) -> Path:
    source_dir = tool_dir / "source"
    source = _verified_archive(tool_dir / "source.tar.gz", _SOURCE_SHA256)
    converter = "convert_hf_to_gguf.py"
    prefixes = ("conversion/", "gguf-py/gguf/")
    expected = set()
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            relative = member.name.removeprefix(f"llama.cpp-{LLAMA_COMMIT}/")
            if not member.isfile() or (relative != converter and not relative.startswith(prefixes)):
                continue
            _verify_extracted(archive, member, source_dir / relative)
            expected.add(relative)
    actual = {path.relative_to(source_dir).as_posix() for path in source_dir.rglob("*.py")
              if not path.relative_to(source_dir).as_posix().startswith("gguf-py/")
              or path.relative_to(source_dir).as_posix().startswith("gguf-py/gguf/")}
    if converter not in expected or actual != {path for path in expected if path.endswith(".py")}:
        raise ValueError("Missing pinned converter or altered converter module layout")
    return source_dir / converter


def merge_lora_bf16(weight: NDArray[np.uint16], lora_a: NDArray[np.float32],
                    lora_b: NDArray[np.float32], scale: float) -> NDArray[np.uint16]:
    """Fuse one float32 MLX LoRA pair into little-endian BF16 weight bits."""
    import numpy as np

    if (weight.dtype != np.dtype("<u2") or weight.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2
            or lora_a.dtype != np.dtype("<f4") or lora_b.dtype != np.dtype("<f4")
            or not all(lora_a.shape) or not all(lora_b.shape)
            or lora_a.shape != (weight.shape[1], lora_b.shape[0]) or lora_b.shape[1] != weight.shape[0]
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid Qwen BF16 base or float32 MLX LoRA dimensions/scale")

    def expand(bits: NDArray[np.uint16]) -> NDArray[np.float32]:
        return (bits.astype("<u4") << 16).view("<f4")

    def round_bf16(value: NDArray[np.float32]) -> NDArray[np.uint16]:
        if not np.isfinite(value).all():
            raise ValueError("Qwen LoRA fusion produced nonfinite parameters")
        bits = value.view("<u4")
        return ((bits + (0x7FFF + ((bits >> 16) & 1))) >> 16).astype("<u2")

    delta = (np.float32(scale) * lora_b.T) @ lora_a.T
    return round_bf16(expand(weight) + expand(round_bf16(delta)))


def _safetensors_index(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if not 0 < size <= 1 << 20:
            raise ValueError(f"Invalid Safetensors header length: {path.name}")
        document = json.loads(handle.read(size))
    if not isinstance(document, dict):
        raise ValueError(f"Invalid Safetensors header: {path.name}")
    return size + 8, {key: value for key, value in document.items() if key != "__metadata__"}


def _tensor_layout(spec: dict, dtype: str, file_size: int, data_offset: int) -> tuple[int, int, tuple[int, int]]:
    offsets, shape = spec.get("data_offsets"), spec.get("shape")
    if (spec.get("dtype") != dtype or not isinstance(offsets, list) or len(offsets) != 2
            or not isinstance(shape, list) or len(shape) != 2
            or any(type(value) is not int or value < 0 for value in offsets)
            or any(type(value) is not int or value <= 0 for value in shape)):
        raise ValueError(f"Invalid {dtype} Safetensors matrix layout")
    start, end = (data_offset + value for value in offsets)
    if end > file_size or end - start != math.prod(shape) * {"BF16": 2, "F32": 4}[dtype]:
        raise ValueError(f"Invalid {dtype} Safetensors matrix bounds")
    return start, end, (shape[0], shape[1])


def _clone_file(source: Path, target: Path) -> None:
    if sys.platform != "darwin":
        raise ValueError("This Qwen GGUF tool profile requires Darwin arm64 and an APFS cloneable volume")
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
    clonefile.restype = ctypes.c_int
    if clonefile(os.fsencode(source), os.fsencode(target), 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"APFS copy-on-write clone failed: {os.strerror(error)}", str(target))


def _write_fused_snapshot(base_dir: Path, adapter_dir: Path, snapshot: Path) -> dict[str, int]:
    import numpy as np

    base_config = json.loads((base_dir / "config.json").read_bytes())
    config = json.loads((adapter_dir / "adapter_config.json").read_bytes())
    lora = config["lora_parameters"]
    total_layers, layers = base_config["num_hidden_layers"], config["num_layers"]
    rank, scale, keys = lora["rank"], lora["scale"], lora["keys"]
    if (base_config.get("model_type") != "qwen3" or config.get("fine_tune_type") != "lora"
            or type(layers) is not int or not 0 < layers <= total_layers or type(rank) is not int or rank <= 0
            or not isinstance(keys, list) or not keys or len(keys) != len(set(keys))
            or not set(keys) <= _SUPPORTED_PROJECTIONS or type(scale) not in (int, float)):
        raise ValueError("Expected a dense Qwen3 base and an MLX q/v-projection LoRA adapter")

    original = base_dir / "model.safetensors"
    adapter = adapter_dir / "adapters.safetensors"
    base_offset, base_tensors = _safetensors_index(original)
    adapter_offset, adapter_tensors = _safetensors_index(adapter)
    bases = [f"model.layers.{layer}.{projection}" for layer in range(total_layers - layers, total_layers)
             for projection in keys]
    if set(adapter_tensors) != {f"{base}.{suffix}" for base in bases for suffix in ("lora_a", "lora_b")}:
        raise ValueError("MLX adapter tensors do not match the declared Qwen layers and projections")

    # Copy only small metadata. The original weight blocks are shared by the new APFS inode.
    for name in _MODEL_METADATA:
        shutil.copyfile(base_dir / name, snapshot / name)
    fused = snapshot / original.name
    _clone_file(original, fused)
    original_size, adapter_size = original.stat().st_size, adapter.stat().st_size
    changed = {}
    with fused.open("r+b") as target, adapter.open("rb") as source:
        for name in bases:
            start, end, shape = _tensor_layout(base_tensors[f"{name}.weight"], "BF16", original_size, base_offset)
            target.seek(start)
            weight = np.frombuffer(target.read(end - start), dtype="<u2").reshape(shape)
            factors = []
            for suffix in ("lora_a", "lora_b"):
                first, last, dims = _tensor_layout(adapter_tensors[f"{name}.{suffix}"], "F32", adapter_size,
                                                  adapter_offset)
                source.seek(first)
                factors.append(np.frombuffer(source.read(last - first), dtype="<f4").reshape(dims))
            if factors[0].shape[1] != rank:
                raise ValueError(f"LoRA tensor rank does not match the config: {name}")
            merged = merge_lora_bf16(weight, *factors, scale)
            changed[name] = int(np.count_nonzero(merged != weight))
            target.seek(start)
            target.write(merged.tobytes())
    if not any(changed.values()):
        raise ValueError("No BF16 base parameters changed during LoRA fusion")
    return changed


def _run(arguments: list[str], *, env: dict[str, str], step: str) -> None:
    completed = subprocess.run(arguments, env=env, capture_output=True, text=True, timeout=900)
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"{step} failed ({completed.returncode}): {detail[-2500:]}")


def export_gguf(base_dir: Path, adapter_dir: Path, tool_dir: Path, output_path: Path) -> dict:
    """Fuse the adapter and quantize a single self-contained GGUF without a full HF copy."""
    base_dir, adapter_dir, tool_dir = (Path(path).resolve(strict=True) for path in (base_dir, adapter_dir, tool_dir))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"GGUF output already exists: {output_path}")
    quantizer = verified_tool(tool_dir, "llama-quantize")
    converter = _verified_converter(tool_dir)
    python_deps = tool_dir / "python"
    installed = {entry.metadata["Name"].lower(): entry.version for entry in distributions(path=[str(python_deps)])}
    if installed.get("torch") != "2.11.0":
        raise ValueError("The pinned llama.cpp converter requires torch 2.11.0 in <tool_dir>/python")
    base_weight = base_dir / "model.safetensors"
    required = base_weight.stat().st_size + _MAX_ARTIFACT_BYTES + 128 * 1024**2
    if shutil.disk_usage(output_path.parent).free < required:
        raise OSError(f"The GGUF export needs {required} free bytes for temporary BF16 GGUF and final Q4_K_M")

    env = {key: value for key, value in os.environ.items() if not key.startswith("DYLD_")}
    env.update(PYTHONPATH=str(python_deps), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with TemporaryDirectory(prefix=".qwen-gguf-", dir=output_path.parent) as scratch:
        root = Path(scratch).resolve()
        snapshot = root / "fused"
        snapshot.mkdir()
        changed = _write_fused_snapshot(base_dir, adapter_dir, snapshot)
        fused_sha256 = _digest(snapshot / base_weight.name)
        intermediate = root / "merged-bf16.gguf"
        quantized = root / "model.gguf"
        _run([sys.executable, str(converter), str(snapshot), "--outtype", "bf16", "--outfile", str(intermediate)],
             env=env, step="Qwen BF16 GGUF conversion")
        _run([str(quantizer), "--max-buffer-size", "256", str(intermediate), str(quantized), "Q4_K_M", "4"],
             env=env, step="Qwen GGUF Q4_K_M quantization")
        with quantized.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("llama.cpp did not emit a GGUF model")
        size = quantized.stat().st_size
        digest = _digest(quantized)
        os.link(quantized, output_path)

    return {
        "format": "gguf", "quantization": "Q4_K_M", "bytes": size, "sha256": digest,
        "llama_cpp": {"build": LLAMA_BUILD, "commit": LLAMA_COMMIT, "binary_archive_sha256": _BINARY_SHA256,
                      "source_archive_sha256": _SOURCE_SHA256, "quantizer_sha256": _digest(quantizer),
                      "converter_torch": installed["torch"]},
        "base_weights_sha256": _digest(base_weight),
        "adapter_weights_sha256": _digest(adapter_dir / "adapters.safetensors"),
        "adapter_config_sha256": _digest(adapter_dir / "adapter_config.json"),
        "merge": {"method": "APFS clone and BF16 MLX LoRA fusion", "dtype": "bf16",
                  "fused_weights_sha256": fused_sha256, "changed_elements_by_tensor": changed},
    }
