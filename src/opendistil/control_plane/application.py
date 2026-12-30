"""Shared local run inspection and evidence verification."""

import hashlib
import json
from graphlib import TopologicalSorter
from pathlib import Path
import re

from opendistil.platform.workflow import WorkflowError


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _json_document(data: bytes):
    """Decode finite JSON with unique keys and bounded nesting for public output."""
    def constant(value):
        raise ValueError("Non-finite JSON")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    document = json.loads(data, parse_constant=constant, object_pairs_hook=pairs)
    pending = [(document, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > 128:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(value, dict):
            for key in value:
                key.encode("utf-8")
            pending.extend((item, depth + 1) for item in value.values())
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)
        elif isinstance(value, str):
            value.encode("utf-8")
        elif isinstance(value, float):
            # JSON numbers such as 1e999 can overflow even without NaN tokens.
            import math
            if not math.isfinite(value):
                raise ValueError("Non-finite JSON")
    return document


def _digest(value) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _manifest_contract(document: dict) -> None:
    if (not isinstance(document, dict) or type(document.get("version")) is not int
            or document["version"] != 1 or not isinstance(document.get("environment"), dict)
            or not _digest(document.get("recipe_sha256"))):
        raise ValueError("Invalid manifest header")
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts or "recipe" not in artifacts:
        raise ValueError("Invalid artifact collection")
    paths = set()
    graph = {}
    for name, record in artifacts.items():
        if not isinstance(name, str) or not name or not isinstance(record, dict):
            raise ValueError("Invalid artifact record")
        if any(not isinstance(record.get(key), str) or not record[key]
               for key in ("path", "kind", "purpose")):
            raise ValueError("Missing artifact metadata")
        if (not _digest(record.get("sha256")) or type(record.get("bytes")) is not int
                or record["bytes"] < 0):
            raise ValueError("Invalid artifact identity")
        relative = Path(record["path"])
        if (relative.is_absolute() or not relative.parts or ".." in relative.parts
                or str(relative) != record["path"] or str(relative) == "manifest.json"
                or str(relative) in paths):
            raise ValueError("Invalid or aliased artifact path")
        paths.add(str(relative))
        parents = record.get("parents")
        if (not isinstance(parents, list) or any(not isinstance(item, str) for item in parents)
                or len(set(parents)) != len(parents) or not set(parents) <= artifacts.keys()):
            raise ValueError("Invalid artifact parents")
        graph[name] = parents
    if document["recipe_sha256"] != artifacts["recipe"]["sha256"]:
        raise ValueError("Recipe fingerprint mismatch")
    tuple(TopologicalSorter(graph).static_order())


def inspect_run(directory: Path, expected_sha256: str | None = None) -> dict:
    """Verify a sealed v1 run. A trusted digest additionally establishes identity."""
    try:
        directory = Path(directory).resolve(strict=True)
        path = directory / "manifest.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Manifest is not a regular non-symlink file")
        data = path.read_bytes()
        if expected_sha256 is not None and (not _digest(expected_sha256)
                or hashlib.sha256(data).hexdigest() != expected_sha256):
            raise ValueError("Manifest changed")
        document = _json_document(data)
        _manifest_contract(document)
        manifest_stat = path.stat()
        identities = {(manifest_stat.st_dev, manifest_stat.st_ino)}
        for record in document["artifacts"].values():
            artifact = directory / record["path"]
            if artifact.resolve(strict=True) != artifact or not artifact.is_file():
                raise ValueError("Artifact path contains a symlink or is not a file")
            artifact_stat = artifact.stat()
            identity = (artifact_stat.st_dev, artifact_stat.st_ino)
            if identity in identities:
                raise ValueError("Artifact aliases another file in this manifest")
            identities.add(identity)
            if artifact_stat.st_size != record["bytes"]:
                raise ValueError("Artifact size changed")
            digest = hashlib.sha256()
            with artifact.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError("Artifact digest changed")
        return document
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise WorkflowError("Run evidence verification failed") from error


def run_scorecards(directory: Path, expected_sha256: str | None = None) -> dict:
    """Return task-defined JSON reports, with stable errors for malformed evidence."""
    document = inspect_run(directory, expected_sha256)
    try:
        directory = Path(directory).resolve(strict=True)
        reports = {}
        for name, record in document["artifacts"].items():
            if record["path"].endswith("/report.json") and record["purpose"] == "evaluation":
                data = (directory / record["path"]).read_bytes()
                if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError("Report changed")
                reports[name] = _json_document(data)
        return reports
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise WorkflowError("Run scorecard decoding failed") from error
