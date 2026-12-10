"""Record the exact CI candidate and the small, non-sensitive evidence files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expect_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"Invalid numeric field: {field}")
    return value


def expect_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"Invalid Boolean field: {field}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=("fast", "image-cpu", "qwen-mlx", "qwen-edge"))
    parser.add_argument("--status", choices=("PASS", "FAIL"), default="PASS")
    parser.add_argument("--exit-code", type=int)
    parser.add_argument("--run", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.evidence.resolve(strict=True)
    repo = Path(__file__).resolve().parents[1]
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    tracked = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    source_paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=repo
    ).split(b"\0")
    source_digest = hashlib.sha256()
    for raw in sorted(path for path in source_paths if path):
        path = repo / os.fsdecode(raw)
        if path.is_file():
            source_digest.update(raw + b"\0" + sha256(path).encode() + b"\n")
    files = {}
    if args.kind == "fast":
        for directory, child_dirs, child_files in os.walk(root):
            child_dirs[:] = sorted(set(child_dirs) - {"uv-cache", "wheel-env", "sdist-env"})
            for name in sorted(child_files):
                path = Path(directory) / name
                if path.name != "receipt.json" and path.is_file():
                    files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    receipt = {
        "schema": "opendistil.ci-evidence.v1",
        "kind": args.kind,
        "status": args.status,
        "commit": source_sha,
        "source_sha256": source_digest.hexdigest(),
        "source_tree_clean": not bool(tracked),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "python": sys.version.split()[0],
        "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
        "device": {"system": platform.system(), "machine": platform.machine()},
        "files": files,
    }
    if args.exit_code is not None:
        receipt["exit_code"] = args.exit_code
    if args.run:
        runs = []
        for run_arg in args.run:
            run = run_arg.resolve(strict=True)
            manifest = run / "manifest.json"
            document = json.loads(manifest.read_bytes())
            reports = {}
            for name, record in document["artifacts"].items():
                if record["path"].endswith("/report.json") and record["purpose"] == "evaluation":
                    report = json.loads((run / record["path"]).read_bytes())
                    if args.kind == "image-cpu":
                        if report["providers"] != ["CPUExecutionProvider"]:
                            raise ValueError("Unexpected image CPU execution provider")
                        reports[name] = {
                            "native_correct": expect_int(report["native"]["correct"], "native.correct"),
                            "runtime_correct": expect_int(report["runtime"]["correct"], "runtime.correct"),
                            "count": expect_int(report["runtime"]["count"], "runtime.count"),
                            "gates": {
                                key: expect_bool(report["gates"][key], f"gates.{key}")
                                for key in ("accuracy", "logits_match", "predictions_match")
                            },
                            "providers": ["CPUExecutionProvider"],
                        }
                    else:
                        allowed = {
                            "guarded_exact", "model_callback_invocations", "model_rows",
                            "preflight_blocked", "raw_exact", "raw_schema_valid", "total",
                        }
                        metrics = report["metrics"]
                        reports[name] = {"metrics": {
                            key: value for key, value in metrics.items()
                            if key in allowed and type(value) in (int, float)
                        }}
            run_receipt = {"manifest_sha256": sha256(manifest), "reports": reports}
            if args.kind == "qwen-edge":
                profiles = {}
                scalar_fields = {
                    "peak_rss_bytes", "generated_tokens", "prefill_and_decode_ms",
                    "process_wall_ms", "prefill_seconds", "decode_tokens_per_second",
                    "load_seconds", "kv_cache_logical_bytes",
                }
                for name, record in document["artifacts"].items():
                    if name in {"profile_gguf.report", "profile_onnx.report"} and record["path"].endswith("/profile.json"):
                        profile_path = run / record["path"]
                        profile = json.loads(profile_path.read_bytes())
                        metrics = profile["metrics"]
                        budgets = profile["budgets"]
                        profiles[name] = {
                            "report_sha256": sha256(profile_path),
                            "artifact_bytes": expect_int(profile["artifact_bytes"], "profile.artifact_bytes"),
                            "context": expect_int(profile["context"], "profile.context"),
                            "budgets": {
                                "artifact_bytes": expect_int(budgets["artifact_bytes"], "budgets.artifact_bytes"),
                                "artifact_pass": expect_bool(budgets["artifact_pass"], "budgets.artifact_pass"),
                                "peak_rss_bytes": expect_int(budgets["peak_rss_bytes"], "budgets.peak_rss_bytes"),
                                "peak_rss_pass": expect_bool(budgets["peak_rss_pass"], "budgets.peak_rss_pass"),
                            },
                            "metrics": {
                                key: value for key, value in metrics.items()
                                if key in scalar_fields and type(value) in (int, float)
                            },
                        }
                run_receipt["profiles"] = profiles
            runs.append(run_receipt)
        receipt["runs"] = runs
    (root / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: receipt[key] for key in ("kind", "status", "commit", "source_tree_clean")}, sort_keys=True))


if __name__ == "__main__":
    main()
