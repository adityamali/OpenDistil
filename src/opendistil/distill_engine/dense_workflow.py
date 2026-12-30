"""Real CPU classifier fitting and teacher scoring as typed workflow stages."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from io import BytesIO
from sys import float_info
from typing import TYPE_CHECKING

from opendistil.contracts.dense_classifier import ClassifierWeights
from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config

if TYPE_CHECKING:
    from numpy.typing import NDArray


_PARAMETERS = ("w_in", "b_in", "w_out", "b_out")
_TRAIN_ARRAYS = ("features", "labels", "image_ids")
_LOGIT_ARRAYS = ("image_ids", "logits")
_FIT_FIELDS = {"hidden_width", "seed", "epochs", "batch_size", "learning_rate"}
_KD_FIELDS = {"temperature", "soft_weight"}


def _parse_fit_config(raw: Mapping, *, distill: bool) -> dict[str, int | float]:
    fields = _FIT_FIELDS | _KD_FIELDS if distill else _FIT_FIELDS
    if not isinstance(raw, Mapping) or raw.keys() != fields:
        raise ValueError(f"Dense fit config requires exactly {', '.join(sorted(fields))}")
    config = {}
    for field in ("hidden_width", "seed", "epochs", "batch_size"):
        minimum = 0 if field == "seed" else 1
        value = raw[field]
        if type(value) is not int or value < minimum:
            raise ValueError(f"Dense fit {field} must be an integer at least {minimum}")
        config[field] = value
    numeric_fields = ("learning_rate", "temperature", "soft_weight") if distill else ("learning_rate",)
    for field in numeric_fields:
        value = raw[field]
        if type(value) not in (int, float) or not 0 < value <= float_info.max:
            raise ValueError(f"Dense fit {field} must be finite and positive")
        config[field] = float(value)
    if distill and config["soft_weight"] > 1:
        raise ValueError("Dense KD soft_weight must not exceed one")
    return config


def _unpack(data: bytes, fields: tuple[str, ...]) -> tuple[NDArray, ...]:
    import numpy as np

    archive = np.load(BytesIO(data), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a NumPy NPZ artifact")
    with archive:
        if sorted(archive.files) != sorted(fields):
            raise ValueError(f"NPZ artifact requires exactly {', '.join(fields)}")
        return tuple(archive[field] for field in fields)


def _pack(**arrays: NDArray) -> bytes:
    import numpy as np

    output = BytesIO()
    np.savez(output, **arrays)
    return output.getvalue()


def _weights_bytes(weights: ClassifierWeights) -> bytes:
    return _pack(**{name: getattr(weights, name) for name in _PARAMETERS})


def _training_data(io: StageIO) -> tuple[NDArray, NDArray, NDArray, int]:
    import numpy as np

    features, labels, ids = _unpack(io.read("training"), _TRAIN_ARRAYS)
    if features.dtype != np.float32 or features.ndim != 2 or not all(features.shape):
        raise ValueError("Dense training features must be a nonempty float32 matrix")
    if not np.isfinite(features).all():
        raise ValueError("Dense training features must be finite")
    if not np.issubdtype(labels.dtype, np.integer) or labels.shape != (len(features),):
        raise ValueError("Dense training requires one integer label per row")
    if (
        ids.dtype.kind != "U" or ids.shape != labels.shape
        or np.any(ids == "") or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Dense training requires one unique, nonempty image ID per row")
    classes = np.unique(labels)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Dense training labels must cover contiguous zero-based classes")
    return features, labels, ids, len(classes)


def _model(data: bytes, *, feature_count: int, class_count: int) -> ClassifierWeights:
    import numpy as np

    w_in, b_in, w_out, b_out = _unpack(data, _PARAMETERS)
    if b_in.ndim != 1 or not b_in.size:
        raise ValueError("Dense checkpoint has no hidden layer")
    width = b_in.size
    if (
        w_in.shape != (feature_count, width) or w_out.shape != (width, class_count)
        or b_out.shape != (class_count,)
    ):
        raise ValueError("Dense checkpoint tensor shapes do not match the training features and classes")
    if any(array.dtype != np.float32 or not np.isfinite(array).all() for array in (w_in, b_in, w_out, b_out)):
        raise ValueError("Dense checkpoint requires finite float32 parameters")
    return ClassifierWeights(w_in, b_in, w_out, b_out)


def _score(io: StageIO, _config: dict) -> None:
    from opendistil.distill_engine.dense_classifier import predict_logits

    features, _, ids, class_count = _training_data(io)
    weights = _model(io.read("model"), feature_count=features.shape[1], class_count=class_count)
    io.emit("logits", _pack(image_ids=ids, logits=predict_logits(features, weights)))


def _aligned_logits(io: StageIO, ids: NDArray, class_count: int) -> NDArray:
    import numpy as np

    if io.input_id("training") not in io.input_parents("logits"):
        raise ValueError("Teacher logits do not name the current training artifact as a parent")
    cached_ids, logits = _unpack(io.read("logits"), _LOGIT_ARRAYS)
    if not np.array_equal(cached_ids, ids):
        raise ValueError("Teacher logits do not match the training image IDs and order")
    if logits.dtype != np.float32 or logits.shape != (len(ids), class_count) or not np.isfinite(logits).all():
        raise ValueError("Teacher logits require a finite float32 score per training row and class")
    return logits


def _fit(io: StageIO, config: dict[str, int | float]) -> None:
    import numpy as np

    from opendistil.distill_engine.dense_classifier import train_classifier

    features, labels, ids, class_count = _training_data(io)
    distill = "soft_weight" in config
    logits = _aligned_logits(io, ids, class_count) if distill else None
    result = train_classifier(features, labels, class_count=class_count, teacher_logits=logits, **config)
    final_bytes = _weights_bytes(result.weights)
    initial_parameters = tuple(getattr(result.initial_weights, name) for name in _PARAMETERS)
    final_parameters = tuple(getattr(result.weights, name) for name in _PARAMETERS)
    delta = max(
        float(np.max(np.abs(final.astype(np.float64) - initial)))
        for initial, final in zip(initial_parameters, final_parameters, strict=True)
    )
    if not math.isfinite(delta) or delta <= 0:
        raise FloatingPointError("Dense fit did not produce a finite, nonzero parameter update")
    report = {
        "objective": "forward_kl" if distill else "hard_label",
        "config": {"temperature": 1.0, "soft_weight": 0.0, **config},
        "class_count": class_count,
        "training_sha256": io.digest("training"),
        "teacher_logits_sha256": io.digest("logits") if distill else None,
        "initial_weights_sha256": sha256(_weights_bytes(result.initial_weights)),
        "final_weights_sha256": sha256(final_bytes),
        "steps": result.steps,
        "losses": list(result.losses),
        "parameter_count": sum(parameter.size for parameter in final_parameters),
        "max_abs_parameter_delta": delta,
    }
    io.emit("model", final_bytes)
    io.emit("fit", json_bytes(report), parents=("model",))


def _score_same_training(io: StageIO, config: dict) -> None:
    if io.input_id("training") not in io.input_parents("model"):
        raise ValueError("Teacher was fitted on a different training artifact")
    _score(io, config)


def _plugins(dataset: str, family: str, score) -> tuple[StagePlugin, ...]:
    training = Port(f"{dataset}.training.v1", purpose="training")
    model = Port(f"{family}.checkpoint.v1", purpose="model_checkpoint")
    logits = Port(f"{dataset}.class_logits.v1", purpose="training")
    fit_outputs = {
        "model": Output(model.kind, "model.npz", "model_checkpoint"),
        "fit": Output(f"{family}.fit_report.v1", "fit.json", "evidence"),
    }
    return (
        StagePlugin(
            f"fit.{family}_hard.v1", {"training": training}, fit_outputs,
            lambda raw: _parse_fit_config(raw, distill=False), _fit,
        ),
        StagePlugin(
            f"score.{family}_logits.v1", {"training": training, "model": model},
            {"logits": Output(logits.kind, "logits.npz", "training")},
            no_config, score,
        ),
        StagePlugin(
            f"fit.{family}_kd.v1", {"training": training, "logits": logits}, fit_outputs,
            lambda raw: _parse_fit_config(raw, distill=True), _fit,
        ),
    )


def plugins() -> tuple[StagePlugin, ...]:
    return _plugins("optdigits", "dense", _score)


def search_plugins() -> tuple[StagePlugin, ...]:
    """Use the shared dense trainer on query-candidate pairs with distinct artifact kinds."""
    return _plugins("search", "search", _score_same_training)


def _export_generation(io: StageIO, _config: dict) -> None:
    import numpy as np

    dataset = io.input_id("vocabulary").split(".")[0]
    parents = io.input_parents("model")
    if f"{dataset}.training" not in parents or not any(p.endswith(".logits") for p in parents):
        raise ValueError("Expected a distilled model trained with the supplied vocabulary")
    vocab = json.loads(io.read("vocabulary"))
    if (not isinstance(vocab, list) or len(vocab) < 2 or vocab[0] != "<eos>"
            or any(not isinstance(token, str) or token.split() != [token] for token in vocab)
            or len(set(vocab)) != len(vocab)):
        raise ValueError("Expected a unique word vocabulary with <eos> at index zero")
    model = _model(io.read("model"), feature_count=2 * len(vocab), class_count=len(vocab))
    tensors = {name: getattr(model, name) for name in _PARAMETERS}
    io.emit("runtime", _pack(**tensors, vocab=np.asarray(vocab)))


def generation_plugins() -> tuple[StagePlugin, ...]:
    """Train next-word models and bundle the distilled weights with their vocabulary."""
    export = StagePlugin(
        "export.generation.v1",
        {"model": Port("generation.checkpoint.v1", purpose="model_checkpoint"),
         "vocabulary": Port("generation.vocabulary.v1", purpose="training")},
        {"runtime": Output("generation.runtime.v1", "generator.npz", "cpu_inference")},
        no_config, _export_generation,
    )
    return (*_plugins("generation", "generation", _score_same_training), export)
