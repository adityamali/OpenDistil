"""Offline autoregressive word completion with a two-token neural context."""

from pathlib import Path
from math import log
import unicodedata

from opendistil.contracts.dense_classifier import ClassifierWeights
from opendistil.platform.workflow import WorkflowError


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def context_matrix(contexts, size):
    import numpy as np

    pairs = np.asarray(contexts, dtype=np.int64)
    matrix = np.zeros((len(pairs), 2 * size), dtype=np.float32)
    matrix[np.arange(len(pairs))[:, None], pairs + [0, size]] = 1
    return matrix


class QueryGenerator:
    """Load only the student tensors and word vocabulary. No corpus is required."""

    def __init__(self, model: Path):
        import numpy as np

        try:
            if Path(model).stat().st_size >= 200_000_000:
                raise ValueError("Oversized model")
            with np.load(model, allow_pickle=False) as data:
                names = ("w_in", "b_in", "w_out", "b_out")
                if sorted(data.files) != sorted((*names, "vocab")):
                    raise ValueError("Unexpected payload")
                vocab = data["vocab"]
                if vocab.ndim != 1 or vocab.dtype.kind != "U":
                    raise ValueError("Invalid vocabulary")
                self._bind(vocab.tolist(), ClassifierWeights(*(data[k] for k in names)))
        except Exception as exc:
            raise WorkflowError("Invalid query generator") from exc

    @classmethod
    def from_weights(cls, words, weights):
        instance = cls.__new__(cls)
        instance._bind(words, weights)
        return instance

    def _bind(self, words, weights):
        import numpy as np

        size, width = len(words), weights.b_in.size
        if (not 2 <= size <= 512 or words[0] != "<eos>" or len(set(words)) != size
                or any(w.split() != [w] or normalize(w) != w for w in words)):
            raise ValueError("Invalid words")
        shapes = ((2 * size, width), (width,), (width, size), (size,))
        tensors = weights.w_in, weights.b_in, weights.w_out, weights.b_out
        if not width or any(a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                            for a, shape in zip(tensors, shapes, strict=True)):
            raise ValueError("Invalid network")
        self.words, self.weights = words, weights
        self.ids = {word: i for i, word in enumerate(words) if i}

    def suggest(self, query: str) -> list[str]:
        """Beam search over token probabilities, ending only on a learned EOS."""
        import numpy as np
        from opendistil.distill_engine.dense_classifier import predict_logits

        prefix = normalize(query)
        if not prefix:
            return []
        if len(prefix) > 128:
            raise WorkflowError("Query exceeds 128 characters")
        given = prefix.split()
        fragment = "" if query[-1].isspace() or given[-1] in self.ids else given.pop()
        size = len(self.words)
        if any(word not in self.ids for word in given[-2:]):
            return []
        initial = [0, 0] + [self.ids[word] for word in given[-2:]]
        paths = [tuple(initial[-2:])]
        costs = np.zeros(1, dtype=np.float64)
        complete = []
        for step in range(9):
            matrix = context_matrix([path[-2:] for path in paths], size)
            logits = predict_logits(matrix, self.weights)
            logits -= logits.max(axis=1, keepdims=True)
            scores = costs[:, None] + logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            if step:
                complete.extend((float(scores[i, 0]), path[2:]) for i, path in enumerate(paths))
            elif fragment:
                scores[:, [not word.startswith(fragment) for word in self.words]] = -np.inf
            elif scores[0, 0] > log(0.8):
                return []  # A confident end-of-query prediction needs no continuation.
            scores[:, 0] = -np.inf
            if step == 8:
                break
            best = np.argsort(-scores.ravel(), kind="stable")[:16]
            best = best[np.isfinite(scores.ravel()[best])]
            if not len(best):
                break
            costs = scores.ravel()[best]
            if complete and max(complete)[0] - log(10) > costs[0]:
                break
            paths = [paths[i // size] + (int(i % size),) for i in best]

        complete.sort(key=lambda pair: -pair[0])
        # Prefer distinct next words, then fill remaining slots with alternate endings.
        # Do not pad the list with paths below one tenth of the best phrase probability.
        first, alternatives, seen = [], [], set()
        for score, path in complete:
            if score < complete[0][0] - log(10):
                break
            words = given + [self.words[i] for i in path]
            pairs = list(zip(words, words[1:]))
            if len(set(pairs)) != len(pairs):
                continue
            (alternatives if path[0] in seen else first).append(" ".join(words))
            seen.add(path[0])
        return (first + alternatives)[:5]
