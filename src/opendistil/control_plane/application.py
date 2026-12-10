"""Shared local run inspection and evidence verification."""

import hashlib
import json
from pathlib import Path

from opendistil.platform.workflow import WorkflowError


def inspect_run(directory: Path, expected_sha256: str | None = None) -> dict:
    """Verify a sealed run, optionally anchored to an operator receipt."""
    directory = directory.resolve(strict=True)
    path = directory / "manifest.json"
    try:
        if path.is_symlink():
            raise ValueError("Manifest symlink")
        data = path.read_bytes()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Manifest changed")
        document = json.loads(data)
        if document["version"] != 1 or not isinstance(document["artifacts"], dict):
            raise ValueError("Invalid manifest")
        for record in document["artifacts"].values():
            relative = Path(record["path"])
            artifact = directory / relative
            if relative.is_absolute() or ".." in relative.parts or artifact.is_symlink():
                raise ValueError("Invalid artifact path")
            if not artifact.resolve().is_relative_to(directory) or not artifact.is_file():
                raise ValueError("Artifact leaves run")
            if not set(record["parents"]) <= document["artifacts"].keys():
                raise ValueError("Unknown parent")
            if artifact.stat().st_size != record["bytes"]:
                raise ValueError("Artifact size changed")
            digest = hashlib.sha256()
            with artifact.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError("Artifact digest changed")
        return document
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise WorkflowError("Run evidence verification failed") from error


def run_scorecards(directory: Path, expected_sha256: str | None = None) -> dict:
    document = inspect_run(directory, expected_sha256)
    return {name: json.loads((directory / record["path"]).read_bytes())
            for name, record in document["artifacts"].items()
            if record["path"].endswith("/report.json") and record["purpose"] == "evaluation"}
