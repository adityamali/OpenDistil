"""Exclusive, hash-checked evidence directories for local workflow runs."""

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


class LocalArtifacts:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=False)
        self.root = root.resolve()
        self.artifacts: dict[str, dict] = {}

    def _path(self, relative: str) -> Path:
        relative_path = Path(relative)
        if relative_path.is_absolute() or not relative_path.parts or ".." in relative_path.parts:
            raise ValueError(f"Invalid artifact path {relative!r}")
        path = self.root / relative_path
        if path.resolve() != path:
            raise ValueError(f"Artifact path contains a symlink: {relative!r}")
        return path

    def _check_registration(self, name: str, relative: str, parents: tuple[str, ...]) -> None:
        if name in self.artifacts or relative == "manifest.json":
            raise ValueError(f"Reserved or duplicate artifact: {name!r}, {relative!r}")
        if any(record["path"] == relative for record in self.artifacts.values()):
            raise ValueError(f"Duplicate artifact path {relative!r}")
        if any(parent not in self.artifacts for parent in parents):
            raise ValueError(f"Unsealed parent for {name!r}")

    def write(
        self,
        name: str,
        relative: str,
        data: bytes,
        *,
        kind: str,
        purpose: str,
        parents: tuple[str, ...] = (),
    ) -> None:
        self._check_registration(name, relative, parents)
        path = self._path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
        self.register_file(name, relative, kind=kind, purpose=purpose, parents=parents)

    def register_file(
        self,
        name: str,
        relative: str,
        *,
        kind: str,
        purpose: str,
        parents: tuple[str, ...] = (),
    ) -> None:
        self._check_registration(name, relative, parents)
        count, digest = self._file_identity(self._path(relative))
        self.artifacts[name] = {
            "path": relative,
            "sha256": digest,
            "bytes": count,
            "kind": kind,
            "purpose": purpose,
            "parents": list(parents),
        }

    def digest(self, name: str) -> str:
        return self.artifacts[name]["sha256"]

    @staticmethod
    def _file_identity(path: Path) -> tuple[int, str]:
        if not path.is_file():
            raise ValueError(f"Artifact is not a regular file: {path.name!r}")
        count = 0
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                count += len(chunk)
                digest.update(chunk)
        return count, digest.hexdigest()

    def verified_file(self, name: str) -> Path:
        record = self.artifacts[name]
        path = self._path(record["path"])
        if self._file_identity(path) != (record["bytes"], record["sha256"]):
            raise ValueError(f"Artifact changed after registration: {name!r}")
        return path

    def adopt_file(self, name: str, relative: str, staged: Path, **metadata) -> None:
        self._check_registration(name, relative, metadata["parents"])
        path = self._path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The staged file is on the same volume. An exclusive link publishes it without copying bytes.
        path.hardlink_to(staged)
        self.register_file(name, relative, **metadata)

    def read(self, name: str) -> bytes:
        record = self.artifacts[name]
        data = self._path(record["path"]).read_bytes()
        if len(data) != record["bytes"] or sha256(data) != record["sha256"]:
            raise ValueError(f"Artifact changed after registration: {name!r}")
        return data

    def seal(self, environment: dict) -> Path:
        for name in self.artifacts:
            self.verified_file(name)
        manifest = {
            "version": 1,
            "recipe_sha256": self.digest("recipe"),
            "environment": environment,
            "artifacts": self.artifacts,
        }
        # An incomplete run has no final manifest. Publish only the complete document.
        staged = self._path(".manifest.tmp")
        with staged.open("xb") as handle:
            handle.write(json_bytes(manifest))
        output = self._path("manifest.json")
        staged.rename(output)
        return output
