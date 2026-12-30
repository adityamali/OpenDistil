"""Pinned local search catalogs and synthetic prefix relevance pairs."""

from bisect import bisect_left
from io import BytesIO
import re

from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin

_DEMO_NAME = "tzdb-2026f-zone.tab"
_DEMO_LICENSE = "LicenseRef-TZDB-Public-Domain"
_DEMO_SHA = "46c645c1c7bc4926b8644db3417efd9c4dc826775384d7b82856596c17e371af"


def _config(raw: dict) -> dict:
    if set(raw) != {"source_name", "license", "sha256"} or not all(
        isinstance(value, str) and value.strip() == value and value for value in raw.values()
    ):
        raise ValueError("Search requires source_name, license and sha256 strings")
    if not re.fullmatch("[0-9a-f]{64}", raw["sha256"]):
        raise ValueError("Expected lowercase SHA-256")
    if raw["source_name"] == _DEMO_NAME or raw["license"] == _DEMO_LICENSE:
        if (raw["source_name"], raw["license"], raw["sha256"]) != (_DEMO_NAME, _DEMO_LICENSE, _DEMO_SHA):
            raise ValueError("Search demo requires the pinned tzdb catalog")
    elif raw["license"] != "LicenseRef-FirstParty":
        raise ValueError("Expected an explicitly declared local first-party catalog")
    return dict(raw)


def _catalog(data: bytes, expected: str) -> list[str]:
    from opendistil.tasks.search import normalize

    if sha256(data) != expected:
        raise ValueError("Search catalog digest mismatch")
    titles = [normalize(line) for line in data.decode("utf-8").splitlines()]
    if not 30 <= len(titles) <= 2000 or any(not 5 <= len(t) <= 128 for t in titles):
        raise ValueError("Expected 30–2000 titles of 5–128 normalized characters each")
    if len(set(titles)) != len(titles):
        raise ValueError("Duplicate normalized titles")
    return sorted(titles)


def _probes(titles: list[str], used: set[str]):
    """Generate one partial prefix and one single-edit prefix per title when possible."""
    from opendistil.tasks.search import normalize

    for title in titles:
        seed = int(sha256(title.encode())[:8], 16)
        # Try longer prefixes on collisions, retaining every target in the candidate pool.
        length = min(3 + seed % 4, len(title) - 1)
        for kind in ("prefix", "typo"):
            for end in range(length if kind == "prefix" else max(4, length), len(title)):
                prefix = title[:end]
                query = prefix
                if kind == "typo":
                    index = 1 + seed % (end - 2)
                    a, b = prefix[index:index + 2]
                    edit = b + a if a != b and (seed >> 8) % 2 else b
                    query = prefix[:index] + edit + prefix[index + 2:]
                query = normalize(query)
                if len(query) < 3 or query in used or (kind == "typo" and title.startswith(query)):
                    continue
                used.add(query)
                yield {"query": query, "target": title, "kind": kind}
                break


def _pairs(titles: list[str], examples: list[dict]) -> bytes:
    import numpy as np

    from opendistil.tasks.search import features

    rows, labels, ids = [], [], []
    for example in examples:
        query, target = example["query"], example["target"]
        # Mine nearby lexical competitors without a quadratic scan of large catalogs.
        position = bisect_left(titles, query)
        pool = [t for t in titles[max(0, position - 32):position + 32] if t != target]
        candidates = [target, *pool]
        matrix = features(query, candidates)
        negatives = np.argsort(-matrix[1:, 0], kind="stable")[:4] + 1
        example["negatives"] = [candidates[i] for i in negatives]
        for i in [0, *negatives]:
            rows.append(matrix[i])
            labels.append(int(i == 0))
            ids.append(sha256(json_bytes([query, candidates[i]])))
    output = BytesIO()
    np.savez(output, features=np.asarray(rows, dtype=np.float32),
             labels=np.asarray(labels, dtype=np.int64), image_ids=np.asarray(ids))
    return output.getvalue()


def _execute(io: StageIO, config: dict) -> None:
    source = io.source("source")
    if not source.is_file() or source.stat().st_size > 2_000_000:
        raise ValueError("Expected a regular search catalog file up to 2 MB")
    data = source.read_bytes()
    titles = _catalog(data, config["sha256"])
    ordered = sorted(titles, key=lambda t: sha256(t.encode()))
    count = len(titles) // 5
    training_titles = sorted(ordered[count:])
    used = set(titles)
    train = list(_probes(training_titles, used))
    evaluation = list(_probes(sorted(ordered[:count]), used))
    for examples in (train, evaluation):
        if {e["kind"] for e in examples} != {"prefix", "typo"}:
            raise ValueError("Search split lacks distinct prefix or typo examples")
    training = _pairs(training_titles, train)
    lineage = {
        "schema_version": 1, **config, "bytes": len(data),
        "scope": "local reference workflow",
        "purposes": ["training", "evaluation", "inference"],
        "split": "first floor(n/5) titles by SHA-256 of normalized UTF-8 for evaluation",
        "synthetic_queries": True,
        "training_titles": training_titles, "training_examples": train,
        "training_sha256": sha256(training),
        "row_order": "target followed by four mined negatives per example",
        "id_scheme": "sha256(json_bytes([query, candidate]))",
    }
    io.emit("lineage", json_bytes(lineage))
    io.emit("training", training, parents=("lineage",))
    io.emit("catalog", json_bytes(titles), parents=("lineage",))
    io.emit("holdout", json_bytes(evaluation), parents=("lineage",))


def plugins() -> tuple[StagePlugin, ...]:
    return (StagePlugin(
        "dataset.search.v1", {"source": Port("search.source.v1", external=True)},
        {
            "catalog": Output("search.catalog.v1", "catalog.json", "inference"),
            "training": Output("search.training.v1", "training.npz", "training"),
            "holdout": Output("search.holdout.v1", "holdout.json", "evaluation"),
            "lineage": Output("search.lineage.v1", "lineage.json", "evidence"),
        }, _config, _execute,
    ),)
