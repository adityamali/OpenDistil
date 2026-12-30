"""Top-five ranking quality for single-target suggestion queries."""

from math import fsum


def metrics(ranked: list[list[str]], targets: list[str]) -> dict:
    """Give misses zero credit, including targets appearing below fifth place."""
    if not targets or len(ranked) != len(targets):
        raise ValueError("Search evaluation needs one ranking per target and at least one target")
    reciprocal_ranks = []
    for suggestions, target in zip(ranked, targets, strict=True):
        if not isinstance(target, str) or not target or not isinstance(suggestions, list):
            raise ValueError("Expected a target string and a list of suggestions")
        top = suggestions[:5]
        if any(not isinstance(item, str) or not item for item in top) or len(set(top)) != len(top):
            raise ValueError("Top-five suggestions must be distinct nonempty strings")
        reciprocal_ranks.append(1 / (top.index(target) + 1) if target in top else 0.0)
    count = len(targets)
    return {
        "count": count,
        "mrr_at_5": fsum(reciprocal_ranks) / count,
        "hit_at_5": sum(rank > 0 for rank in reciprocal_ranks) / count,
    }
