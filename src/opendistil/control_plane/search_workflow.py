"""Evaluate the exact offline deployment against the two native reference models."""

from io import BytesIO
import json
from math import ceil
import platform
from time import perf_counter_ns

from opendistil.contracts.dense_classifier import ClassifierWeights
from opendistil.eval_harness.search import metrics
from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StagePlugin, no_config
from opendistil.tasks.search import SearchIndex, features, rank


def _evaluate(io, config):
    import numpy as np
    import onnxruntime
    from opendistil.distill_engine.dense_classifier import predict_logits

    for port in ("student", "catalog"):
        if io.input_id(port) not in io.input_parents("runtime"):
            raise ValueError("Model or catalog does not match the export")
    if io.input_id("catalog").split(".")[0] != io.input_id("holdout").split(".")[0]:
        raise ValueError("Holdout and catalog must share a split")
    training = io.input_id("catalog").split(".")[0] + ".training"
    for port in ("teacher", "hard", "student", "logits"):
        if training not in io.input_parents(port):
            raise ValueError("All models and logits must share the catalog training split")
    if (io.input_id("teacher") not in io.input_parents("logits")
            or io.input_id("logits") not in io.input_parents("student")):
        raise ValueError("Student must use logits from the evaluated teacher")
    if len({io.input_id(port) for port in ("teacher", "hard", "student")}) != 3:
        raise ValueError("Expected distinct teacher, baseline and student models")
    for port in ("teacher", "hard"):
        if any(parent.endswith(".logits") for parent in io.input_parents(port)):
            raise ValueError("Teacher and baseline must use hard labels")
    index = SearchIndex(io.input_file("runtime"), io.input_file("catalog"))
    models = {}
    for name in ("teacher", "hard", "student"):
        with np.load(BytesIO(io.read(name)), allow_pickle=False) as arrays:
            models[name] = ClassifierWeights(**arrays)
    probes = json.loads(io.read("holdout"))
    results = {name: [] for name in models}
    elapsed = []
    max_delta = 0.0
    index.suggest(probes[0]["query"])
    for probe in probes:
        query = probe["query"]
        start = perf_counter_ns()
        suggestions = index.suggest(query)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        if len(set(suggestions)) != 5 or probe["target"] not in index.titles:
            raise ValueError("Invalid search evaluation")
        inputs = features(query, index.titles)
        for name, model in models.items():
            logits = predict_logits(inputs, model)
            if name == "student":
                actual = index.session.run(["logits"], {"features": inputs})[0]
                max_delta = max(max_delta, float(np.max(np.abs(actual - logits))))
                if not np.allclose(logits, actual, atol=5e-5, rtol=1e-5):
                    raise ValueError("Student ONNX logits mismatch")
                results[name].append(suggestions)
            else:
                results[name].append(rank(logits, index.titles))
    scores = {}
    for name, rankings in results.items():
        scores[name] = {}
        for kind in ("all", "prefix", "typo"):
            ids = [i for i, p in enumerate(probes) if kind == "all" or p["kind"] == kind]
            scores[name][kind] = metrics([rankings[i] for i in ids], [probes[i]["target"] for i in ids])
    teacher = scores["teacher"]["all"]["mrr_at_5"]
    student = scores["student"]["all"]["mrr_at_5"]
    elapsed.sort()
    p95 = elapsed[ceil(len(elapsed) * 0.95) - 1]
    sizes = {port: io.input_file(port).stat().st_size for port in ("runtime", "catalog")}
    gates = {"mrr": student >= 0.65, "parity": teacher > 0 and student >= 0.95 * teacher,
             "latency": p95 < 50, "size": sum(sizes.values()) < 200_000_000}
    io.emit("report", json_bytes({
        "scores": scores, "gates": gates, "synthetic_queries": True, "catalog_size": len(index.titles),
        "bytes": sizes, "deployment_bytes": sum(sizes.values()), "max_abs_logit_delta": max_delta,
        "warm_ms": {"p95": p95, "samples": len(elapsed), "max": max(elapsed)},
        "providers": index.session.get_providers(), "platform": platform.platform(),
        "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
        "digests": {port: io.digest(port) for port in ("runtime", "catalog", "holdout")},
    }))
    if not all(gates.values()):
        raise ValueError(f"Search gates failed: {gates}")


def evaluation_plugins():
    checkpoint = Port("search.checkpoint.v1", purpose="model_checkpoint")
    return (StagePlugin("eval.search.v1", {
        "teacher": checkpoint, "hard": checkpoint, "student": checkpoint,
        "logits": Port("search.class_logits.v1", purpose="training"),
        "runtime": Port("search.onnx.v1", purpose="cpu_inference"),
        "catalog": Port("search.catalog.v1", purpose="inference"),
        "holdout": Port("search.holdout.v1", purpose="evaluation"),
    }, {"report": Output("search.scorecard.v1", "report.json", "evaluation")}, no_config, _evaluate),)
