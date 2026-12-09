"""Admission and split preparation for the pinned Optdigits workflow source."""

from io import BytesIO

from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin


def _parse_config(config: dict[str, object]) -> dict[str, object]:
    if config != {}:
        raise ValueError("The Optdigits dataset stage takes an empty configuration")
    return {}


def _execute(io: StageIO, _config: dict[str, object]) -> None:
    import numpy as np

    from opendistil.dataset_factory.optdigits import (
        CLASS_ORDER,
        LICENSE_ID,
        LICENSE_URL,
        SOURCE_CITATION,
        SOURCE_DOI,
        SOURCE_URL,
        TEST_SHA256,
        TRAIN_SHA256,
        prepare_training,
    )

    source = io.source("source")
    training_raw = (source / "optdigits.tra").read_bytes()
    holdout_raw = (source / "optdigits.tes").read_bytes()
    training_sha = sha256(training_raw)
    holdout_sha = sha256(holdout_raw)
    if (training_sha, holdout_sha) != (TRAIN_SHA256, TEST_SHA256):
        raise ValueError("Input files do not match the pinned UCI Optdigits snapshot")

    training = prepare_training(source, train_sha256=training_sha, test_sha256=holdout_sha)
    if set(training.image_ids).intersection(training.heldout_image_ids):
        raise ValueError("Prepared Optdigits training contains held-out image identities")

    buffer = BytesIO()
    np.savez(
        buffer, features=training.features, labels=training.labels, image_ids=training.image_ids
    )
    training_data = buffer.getvalue()
    admission = {
        "schema_version": 1,
        "decision": "allowed",
        "policy": "portable-open-weight.v1",
        "purpose": "training",
        "source_id": "uci.optdigits.v1",
        "source_kind": "public_labeled_dataset",
        "source_url": SOURCE_URL,
        "doi": SOURCE_DOI,
        "citation": SOURCE_CITATION,
        "license_id": LICENSE_ID,
        "license_url": LICENSE_URL,
        "allowed_purposes": ["training", "evaluation", "pixel_overlap_check"],
        "modifications": (
            "Preserve the original writer split, exclude duplicate or overlapping training "
            "images, and scale training pixel counts by 16."
        ),
        "files": {
            "optdigits.tra": {
                "sha256": training_sha, "bytes": len(training_raw), "purpose": "training",
            },
            "optdigits.tes": {
                "sha256": holdout_sha, "bytes": len(holdout_raw),
                "purpose": "evaluation_and_pixel_overlap_check",
            },
        },
        "class_order": CLASS_ORDER,
        "pixel_id_scheme": "sha256_of_64_row_major_uint8_pixels",
        "heldout_use": "pixel_overlap_check_only",
        "train_data_sha256": sha256(training_data),
        "holdout_data_sha256": holdout_sha,
        "original_count": training.original_count,
        "accepted_count": len(training.labels),
        "holdout_count": len(holdout_raw.splitlines()),
        "holdout_unique_count": len(training.heldout_image_ids),
        "removed_holdout_overlap": training.removed_holdout_overlap,
        "removed_train_duplicate": training.removed_train_duplicate,
        "disjoint_pixel_ids": True,
    }
    io.emit("admission", json_bytes(admission))
    io.emit("training", training_data, parents=("admission",))
    io.emit("holdout", holdout_raw, parents=("admission",))


def plugins() -> tuple[StagePlugin, ...]:
    return (
        StagePlugin(
            id="dataset.optdigits.v1",
            inputs={"source": Port("uci.optdigits.source.v1", external=True)},
            outputs={
                "admission": Output("optdigits.admission.v1", "admission.json", "license_evidence"),
                "training": Output("optdigits.training.v1", "training.npz", "training"),
                "holdout": Output("optdigits.holdout.v1", "holdout.csv", "evaluation"),
            },
            parse_config=_parse_config,
            execute=_execute,
        ),
    )
