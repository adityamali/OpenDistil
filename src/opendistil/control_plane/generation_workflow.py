"""Verify generative KD lineage and measure whole-phrase completion on the exported student."""

from io import BytesIO
import json
from math import ceil
import platform
from time import perf_counter_ns

from opendistil.contracts.dense_classifier import ClassifierWeights
from opendistil.platform.local_artifacts import json_bytes
from opendistil.platform.workflow import Output, Port, StagePlugin, no_config
from opendistil.tasks.generation import QueryGenerator


def _check_graph(io):
    split = io.input_id("vocabulary").split(".")[0]
    if any(io.input_id(k).split(".")[0] != split for k in ("holdout", "lineage")):
        raise ValueError("Mismatched generation splits")
    for port in ("teacher", "student", "hard", "logits"):
        if f"{split}.training" not in io.input_parents(port):
            raise ValueError("Mismatched training source")
    if (io.input_id("teacher") not in io.input_parents("logits")
            or io.input_id("logits") not in io.input_parents("student")
            or io.input_id("student") not in io.input_parents("runtime")
            or io.input_id("vocabulary") not in io.input_parents("runtime")):
        raise ValueError("Generation lineage mismatch")
    if (io.input_id("teacher") == io.input_id("hard")
            or any(p.endswith(".logits") for k in ("teacher", "hard") for p in io.input_parents(k))):
        raise ValueError("Require distinct hard-label references")


def _measure(generator, probes):
    hits = 0
    novel, prompts, durations = set(), set(), []
    generator.suggest(probes[0]["prefix"])
    for probe in probes:
        targets = set(probe["targets"])
        for field in ("prefix", "prompt"):
            prefix = probe[field] + (" " if field == "prompt" else "")
            start = perf_counter_ns()
            suggestions = generator.suggest(prefix)
            durations.append((perf_counter_ns() - start) / 1e6)
            if any(not text.startswith(prefix) or text == prefix for text in suggestions):
                raise ValueError("Completion does not extend the requested prefix")
            exact = targets.intersection(suggestions)
            if field == "prefix":
                hits += bool(exact)
            else:
                for phrase in exact:
                    if len(phrase[len(prefix):].split()) >= 2:
                        novel.add(phrase)
                        prompts.add(prefix)
    return {
        "hit_at_5": hits / len(probes), "hits": hits, "probes": len(probes),
        "novel_multiword_phrases": len(novel), "multiword_prompts": len(prompts),
        "warm_p95_ms": sorted(durations)[ceil(len(durations) * 0.95) - 1],
        "timed_queries": len(durations),
    }


def _evaluate(io, _config):
    import numpy as np

    _check_graph(io)
    lineage = json.loads(io.read("lineage"))
    probes = json.loads(io.read("holdout"))
    words = json.loads(io.read("vocabulary"))
    training = set(lineage["training_phrases"])
    if not probes or any(training.intersection(p["targets"]) for p in probes):
        raise ValueError("Empty or contaminated evaluation")
    demo = lineage["synthetic_queries"]
    if demo and (len({p["prompt"] for p in probes}) < 30 or any(
            len(p["prefix"].split()[-1]) > 3 or len(p["prompt"]) - len(p["prefix"]) < 2
            or any(t.startswith(p["prompt"] + " ") for t in training) for p in probes)):
        raise ValueError("Invalid held-out combinations")
    path = io.input_file("runtime")
    runtime = QueryGenerator(path)
    scores = {}
    for port in ("teacher", "hard", "student"):
        with np.load(BytesIO(io.read(port)), allow_pickle=False) as arrays:
            weights = ClassifierWeights(**arrays)
            if port == "student" and (words != runtime.words or any(
                    not np.array_equal(arrays[k], getattr(runtime.weights, k)) for k in arrays.files)):
                raise ValueError("Export does not match student")
        generator = runtime if port == "student" else QueryGenerator.from_weights(words, weights)
        scores[port] = _measure(generator, probes)
    result = scores["student"]
    size = path.stat().st_size
    gates = {"bytes": size < 200_000_000, "latency": result["warm_p95_ms"] < 50}
    if demo:
        gates.update(hit_at_5=result["hit_at_5"] >= 0.50,
                     novel=result["novel_multiword_phrases"] >= 5 and result["multiword_prompts"] >= 3)
    io.emit("report", json_bytes({
        "synthetic_queries": demo, "scores": scores, "gates": gates,
        "quality_scope": "travel combinations" if demo else "custom descriptive metrics only",
        "training_phrases": len(training), "vocabulary_size": len(words),
        "model_bytes": size, "model_sha256": io.digest("runtime"),
        "platform": platform.platform(), "numpy": np.__version__,
    }))
    if not all(gates.values()):
        raise ValueError(f"Generation gates failed: {gates}")


def evaluation_plugins():
    model = Port("generation.checkpoint.v1", purpose="model_checkpoint")
    return (StagePlugin("eval.generation.v1", {
        "teacher": model, "hard": model, "student": model,
        "logits": Port("generation.class_logits.v1", purpose="training"),
        "runtime": Port("generation.runtime.v1", purpose="cpu_inference"),
        "vocabulary": Port("generation.vocabulary.v1", purpose="training"),
        "lineage": Port("generation.lineage.v1", purpose="evidence"),
        "holdout": Port("generation.holdout.v1", purpose="evaluation"),
    }, {"report": Output("generation.scorecard.v1", "report.json", "evaluation")}, no_config, _evaluate),)
