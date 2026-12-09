"""Protected holdout reading and scoring for the Optdigits CPU recipe."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

_PIXEL_COUNT = 64
_MAX_PIXEL_VALUE = 16
_CLASSES = 10
_HELDOUT_ROWS = 1797


@dataclass(frozen=True, slots=True)
class Heldout:
    pixels: NDArray[np.uint8]
    labels: NDArray[np.int64]
    image_ids: NDArray[np.str_]


def read_heldout(raw: bytes) -> Heldout:
    """Read the official Optdigits test bytes after fitting is complete."""
    lines = raw.splitlines()
    if len(lines) != _HELDOUT_ROWS:
        raise ValueError(f"Expected {_HELDOUT_ROWS} held-out rows, got {len(lines)}")

    pixels = np.empty((_HELDOUT_ROWS, _PIXEL_COUNT), dtype=np.uint8)
    labels = np.empty(_HELDOUT_ROWS, dtype=np.int64)
    image_ids = np.empty(_HELDOUT_ROWS, dtype="U64")
    for index, line in enumerate(lines):
        columns = line.split(b",")
        if len(columns) != _PIXEL_COUNT + 1:
            raise ValueError(f"Holdout row {index + 1} must have {_PIXEL_COUNT} pixels and a label")
        try:
            image = bytes(int(column) for column in columns[:-1])
            label = int(columns[-1])
        except ValueError as error:
            raise ValueError(f"Holdout row {index + 1} contains an invalid integer") from error
        if max(image) > _MAX_PIXEL_VALUE or not 0 <= label < _CLASSES:
            raise ValueError(f"Holdout row {index + 1} contains out-of-range values")
        pixels[index] = np.frombuffer(image, dtype=np.uint8)
        labels[index] = label
        image_ids[index] = sha256(image).hexdigest()

    for array in (pixels, labels, image_ids):
        array.flags.writeable = False
    return Heldout(pixels, labels, image_ids)


def classification_metrics(logits: NDArray, labels: NDArray) -> dict:
    scores = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if labels.ndim != 1 or not labels.size or scores.shape != (labels.size, _CLASSES):
        raise ValueError("Expected one label and ten logits per example in a nonempty batch")
    if not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= _CLASSES)):
        raise ValueError("Labels must be integers in class order 0–9")
    if not np.isfinite(scores).all():
        raise ValueError("Classification logits must be finite")

    matches = scores.argmax(axis=1) == labels
    correct = int(matches.sum())
    shifted = scores - scores.max(axis=1, keepdims=True)
    row_log_partitions = np.log(np.exp(shifted).sum(axis=1))
    row_log_probabilities = shifted[np.arange(labels.size), labels] - row_log_partitions
    return {
        "accuracy": correct / labels.size,
        "nll": float(-row_log_probabilities.mean()),
        "count": int(labels.size),
        "correct": correct,
        "per_class": {
            str(label): {
                "count": int((labels == label).sum()),
                "correct": int(((labels == label) & matches).sum()),
            }
            for label in range(_CLASSES)
        },
    }
