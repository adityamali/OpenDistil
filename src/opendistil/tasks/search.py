"""Search v1. The neural ranker scores one query and candidate at a time."""

import json
from pathlib import Path
import unicodedata

from opendistil.platform.local_artifacts import sha256
from opendistil.platform.workflow import WorkflowError


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def features(query: str, titles: list[str]):
    """Compute prefix edit similarity and lexical signals for normalized strings."""
    import numpy as np

    n = len(query)
    if not 1 <= n <= 128:
        raise ValueError("Expected a query of 1 to 128 characters")
    masks = {}
    for i, char in enumerate(query):
        masks[char] = masks.get(char, 0) | (1 << i)
    high = 1 << (n - 1)
    pairs = set(zip(query, query[1:]))
    rows = []
    for title in titles:
        # Myers bit-vector edit distance to the closest candidate prefix.
        positive, negative, distance, best = -1, 0, n, n
        for char in title[:n + 2]:
            matches = masks.get(char, 0)
            vertical = matches | negative
            horizontal = (((matches & positive) + positive) ^ positive) | matches
            plus = negative | ~(horizontal | positive)
            minus = positive & horizontal
            distance += bool(plus & high) - bool(minus & high)
            best = min(best, distance)
            plus = (plus << 1) | 1
            negative = plus & vertical
            positive = (minus << 1) | ~(vertical | plus)
        prefix = title[:n]
        same = sum(a == b for a, b in zip(query, prefix))
        common = next((i for i, (a, b) in enumerate(zip(query, prefix)) if a != b), len(prefix))
        swapped = (common + 1 < len(prefix) and
                   query == prefix[:common] + prefix[common:common + 2][::-1] + prefix[common + 2:])
        rows.append((1 - best / n, prefix == query, swapped, same / n, common / n,
                     len(pairs.intersection(zip(prefix, prefix[1:]))) / max(1, len(pairs)),
                     query in title, title.startswith(query[0]), min(n / len(title), 1), n > len(title)))
    return np.asarray(rows, dtype=np.float32)


def rank(logits, titles):
    """Use the binary log odds with stable catalog-order tie breaking."""
    import numpy as np

    if logits.shape != (len(titles), 2) or not np.isfinite(logits).all():
        raise WorkflowError("Expected finite binary search logits")
    order = np.argsort(logits[:, 0] - logits[:, 1], kind="stable")
    return [titles[i] for i in order[:5]]


class SearchIndex:
    """A reusable offline session for a trusted exported model and its catalog."""

    def __init__(self, model: Path, catalog: Path):
        from opendistil.edge_compiler.search import load_session

        data = Path(catalog).read_bytes()
        payload = Path(model).read_bytes()
        try:
            self.session = load_session(payload)
            meta = self.session.get_modelmeta().custom_metadata_map
            if meta.get("catalog_sha256") != sha256(data) or meta.get("features_version") != "1":
                raise ValueError("Model and catalog mismatch")
            self.titles = json.loads(data)
            if (not isinstance(self.titles, list) or not 30 <= len(self.titles) <= 2000
                    or any(not isinstance(t, str) or not 5 <= len(t) <= 128 or normalize(t) != t
                           for t in self.titles) or len(set(self.titles)) != len(self.titles)):
                raise ValueError("Invalid catalog")
        except Exception as exc:
            raise WorkflowError("Invalid search model or mismatched catalog") from exc

    def suggest(self, query: str) -> list[str]:
        query = normalize(query)
        if not query:
            return []
        if len(query) > 128:
            raise WorkflowError("Search queries must be at most 128 characters")
        matrix = features(query, self.titles)
        logits = self.session.run(["logits"], {"features": matrix})[0]
        return rank(logits, self.titles)
