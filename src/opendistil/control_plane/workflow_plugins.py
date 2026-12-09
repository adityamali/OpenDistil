"""Compose the existing classifier, CPU runtime and held-out evaluator."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin


def _eval_config(raw: dict) -> dict:
    if set(raw) != {"min_accuracy"}:
        raise ValueError("Specify exactly min_accuracy")
    minimum = raw["min_accuracy"]
    if type(minimum) not in (int, float) or not 0 <= minimum <= 1:
        raise ValueError("min_accuracy must be between zero and one")
    return {"min_accuracy": minimum}


def _evaluate(io: StageIO, config: dict) -> None:
    import numpy as np

    from opendistil.contracts.dense_classifier import ClassifierWeights
    from opendistil.distill_engine.dense_classifier import predict_logits
    from opendistil.edge_compiler.dense_classifier_onnx import load_classifier
    from opendistil.eval_harness.image_classification import classification_metrics, read_heldout

    if io.input_id("model") not in io.input_parents("runtime"):
        raise ValueError("The supplied runtime was exported from a different model artifact")
    with np.load(BytesIO(io.read("model")), allow_pickle=False) as arrays:
        model = ClassifierWeights(**{key: arrays[key] for key in ("w_in", "b_in", "w_out", "b_out")})
    heldout = read_heldout(io.read("holdout"))
    native_logits = predict_logits(heldout.pixels.astype(np.float32) / np.float32(16), model)
    payload = io.read("runtime")
    with TemporaryDirectory(prefix="opendistil-onnx-") as directory:
        path = Path(directory) / "model.onnx"
        path.write_bytes(payload)
        classifier = load_classifier(path)
        actual_logits = classifier.predict_logits(heldout.pixels)
        providers = list(classifier.providers)

    scores = classification_metrics(actual_logits, heldout.labels)
    gates = {
        "accuracy": scores["accuracy"] >= config["min_accuracy"],
        "predictions_match": bool(np.array_equal(native_logits.argmax(axis=1), actual_logits.argmax(axis=1))),
        "logits_match": bool(np.allclose(actual_logits, native_logits, atol=5e-5, rtol=1e-5)),
    }
    io.emit("report", json_bytes({
        "native": classification_metrics(native_logits, heldout.labels),
        "runtime": scores,
        "providers": providers,
        "runtime_bytes": len(payload),
        "max_abs_logit_delta": float(np.max(np.abs(actual_logits - native_logits))),
        "gates": gates,
    }))
    if not all(gates.values()):
        raise ValueError(f"Evaluation gates failed: {', '.join(name for name, passed in gates.items() if not passed)}")


def evaluation_plugins() -> tuple[StagePlugin, ...]:
    return (StagePlugin(
        "eval.dense_onnx.v1",
        inputs={
            "model": Port("dense.checkpoint.v1", purpose="model_checkpoint"),
            "runtime": Port("optdigits.onnx.v1", purpose="cpu_inference"),
            "holdout": Port("optdigits.holdout.v1", purpose="evaluation"),
        },
        outputs={"report": Output("classification.scorecard.v1", "report.json", "evaluation")},
        parse_config=_eval_config,
        execute=_evaluate,
    ),)
