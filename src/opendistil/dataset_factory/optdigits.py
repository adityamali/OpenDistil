"""Prepare the original UCI Optdigits training split by exact image identity."""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SOURCE_DOI = "10.24432/C50P49"
SOURCE_CITATION = (
    "Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits "
    "[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49."
)
SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits"
)
LICENSE_ID = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
TRAIN_SHA256 = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
TEST_SHA256 = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
CLASS_ORDER = tuple(range(10))

_PIXEL_COUNT = 64
_MAX_PIXEL_VALUE = 16
_TRAIN_ROWS = 3823
_TEST_ROWS = 1797


@dataclass(frozen=True)
class TrainingDataset:
    features: NDArray[np.float32]
    labels: NDArray[np.int64]
    image_ids: NDArray[np.str_]
    original_count: int
    removed_holdout_overlap: int
    removed_train_duplicate: int
    heldout_image_ids: tuple[str, ...]


def _read_pinned(path: Path, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{path.name} SHA-256 mismatch: expected {expected_sha256}, got {digest}")
    return data


def _pixel_rows(
    data: bytes, filename: str, expected_count: int
) -> Iterator[tuple[bytes, bytes]]:
    rows = data.splitlines()
    if len(rows) != expected_count:
        raise ValueError(f"{filename} has {len(rows)} rows, expected {expected_count}")

    for number, row in enumerate(rows, start=1):
        columns = row.split(b",")
        if len(columns) != _PIXEL_COUNT + 1:
            raise ValueError(f"{filename} row {number} must have 64 pixels and one label")
        try:
            pixels = bytes(int(value) for value in columns[:_PIXEL_COUNT])
        except ValueError as error:
            raise ValueError(f"{filename} row {number} contains an invalid pixel") from error
        if max(pixels) > _MAX_PIXEL_VALUE:
            raise ValueError(f"{filename} row {number} contains a pixel outside 0–16")
        yield pixels, columns[_PIXEL_COUNT]


def prepare_training(
    source_dir: Path, *, train_sha256: str, test_sha256: str
) -> TrainingDataset:
    """Verify pinned source bytes and exclude holdout pixels from model training."""
    if (train_sha256, test_sha256) != (TRAIN_SHA256, TEST_SHA256):
        raise ValueError("Optdigits recipe SHA-256 mismatch against the trusted UCI source pins")

    raw_train = _read_pinned(source_dir / "optdigits.tra", TRAIN_SHA256)
    raw_test = _read_pinned(source_dir / "optdigits.tes", TEST_SHA256)
    heldout_ids = {
        sha256(pixels).hexdigest()
        for pixels, _ in _pixel_rows(raw_test, "optdigits.tes", _TEST_ROWS)
    }

    seen_labels: dict[str, int] = {}
    accepted_pixels: list[bytes] = []
    accepted_labels: list[int] = []
    accepted_ids: list[str] = []
    removed_holdout_overlap = 0
    removed_train_duplicate = 0

    for number, (pixels, label_bytes) in enumerate(
        _pixel_rows(raw_train, "optdigits.tra", _TRAIN_ROWS), start=1
    ):
        try:
            label = int(label_bytes)
        except ValueError as error:
            raise ValueError(f"optdigits.tra row {number} contains an invalid label") from error
        if label not in CLASS_ORDER:
            raise ValueError(f"optdigits.tra row {number} contains a label outside 0–9")

        image_id = sha256(pixels).hexdigest()
        previous_label = seen_labels.get(image_id)
        if previous_label is not None and previous_label != label:
            raise ValueError(f"optdigits.tra row {number} conflicts with an earlier image label")
        seen_labels[image_id] = label

        if image_id in heldout_ids:
            removed_holdout_overlap += 1
        elif previous_label is not None:
            removed_train_duplicate += 1
        else:
            accepted_pixels.append(pixels)
            accepted_labels.append(label)
            accepted_ids.append(image_id)

    if not accepted_pixels:
        raise ValueError("No training images remain after exact overlap filtering")

    features = np.frombuffer(b"".join(accepted_pixels), dtype=np.uint8)
    features = features.reshape(-1, _PIXEL_COUNT).astype(np.float32)
    features /= np.float32(_MAX_PIXEL_VALUE)
    labels = np.asarray(accepted_labels, dtype=np.int64)
    image_ids = np.asarray(accepted_ids, dtype="U64")
    for array in (features, labels, image_ids):
        array.flags.writeable = False

    return TrainingDataset(
        features=features,
        labels=labels,
        image_ids=image_ids,
        original_count=_TRAIN_ROWS,
        removed_holdout_overlap=removed_holdout_overlap,
        removed_train_duplicate=removed_train_duplicate,
        heldout_image_ids=tuple(sorted(heldout_ids)),
    )
