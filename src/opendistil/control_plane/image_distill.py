"""Run the admitted Optdigits CPU distillation recipe and seal its evidence."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import tomllib

import numpy as np
import onnx
import onnxruntime as ort

from opendistil.contracts.capabilities import (
    CapabilityRegistry,
    ModelCapabilities,
    ObjectiveContract,
    PlanRequest,
    RuntimeContract,
    SignalContract,
    TaskContract,
)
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
from opendistil.distill_engine.dense_classifier import predict_logits, train_classifier
from opendistil.edge_compiler.dense_classifier_onnx import export_classifier, load_classifier
from opendistil.eval_harness.image_classification import classification_metrics, read_heldout
from opendistil.platform.local_artifacts import LocalArtifacts, json_bytes, sha256

_REPO = Path(__file__).resolve().parents[3]
_TASK = "optdigits.classification.v1"
_RUNTIME = "onnx.cpu.v1"
_FAMILY = "dense-relu-classifier.v1"
_OBJECTIVE = "class-logits.forward-kl.v1"
_MODEL_IDS = {"teacher": "optdigits.teacher.v1", "student": "optdigits.student.v1"}
_WEIGHTS = ("w_in", "b_in", "w_out", "b_out")
_RAW_FILES = {
    "raw_train": ("optdigits.tra", TRAIN_SHA256, "training"),
    "raw_test": ("optdigits.tes", TEST_SHA256, "evaluation_and_pixel_overlap_check"),
}
_BRANCH_WEIGHTS = {
    "teacher": ("teacher_weights", "models/teacher.npz"),
    "hard_label": ("hard_weights", "models/hard-label.npz"),
    "distilled": ("distilled_weights", "models/distilled.npz"),
}


def _json(store, name, relative, value, *, purpose="evidence", parents=()):
    store.write(
        name, relative, json_bytes(value), kind="json", purpose=purpose, parents=parents
    )


def _npz(store, name, relative, *, purpose, parents, **arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    store.write(
        name, relative, buffer.getvalue(), kind="npz", purpose=purpose, parents=parents
    )


def _weights(store, name, relative, weights, *, parents):
    _npz(
        store, name, relative, purpose="model_checkpoint", parents=parents,
        **{field: getattr(weights, field) for field in _WEIGHTS},
    )


def _read_recipe(data):
    recipe = tomllib.loads(data.decode())
    if (recipe["version"], recipe["task"], recipe["runtime"]) != (1, _TASK, _RUNTIME):
        raise ValueError("Unsupported image recipe or CPU runtime")
    if recipe["source"] != {"train_sha256": TRAIN_SHA256, "test_sha256": TEST_SHA256}:
        raise ValueError("Recipe does not name the admitted UCI snapshot")
    if recipe["teacher"]["width"] <= recipe["student"]["width"]:
        raise ValueError("The recipe must define a narrower student")
    training = recipe["training"]
    if training["temperature"] <= 1 or not 0 < training["soft_weight"] < 1:
        raise ValueError("Distillation requires temperature > 1 and a mixed objective")
    return recipe


def _start(source_dir, recipe_data, recipe, output):
    sources = {}
    for name, (filename, digest, _) in _RAW_FILES.items():
        content = (source_dir / filename).read_bytes()
        if sha256(content) != digest:
            raise ValueError(f"{filename} does not match the admitted UCI snapshot")
        sources[name] = content

    store = LocalArtifacts(output)
    store.write("recipe", "recipe.toml", recipe_data, kind="toml", purpose="configuration")
    store.write(
        "dependency_lock", "uv.lock", (_REPO / "uv.lock").read_bytes(),
        kind="lock", purpose="environment",
    )
    sources_to_hash = sorted((_REPO / "src" / "opendistil").rglob("*.py"))
    sources_to_hash.append(_REPO / "pyproject.toml")
    _json(
        store, "implementation", "implementation.json",
        {path.relative_to(_REPO).as_posix(): sha256(path.read_bytes()) for path in sources_to_hash},
    )
    _json(
        store, "source_terms", "source_terms.json",
        {
            "id": "uci.optdigits.v1",
            "source_url": SOURCE_URL,
            "doi": SOURCE_DOI,
            "citation": SOURCE_CITATION,
            "license_id": LICENSE_ID,
            "license_url": LICENSE_URL,
            "source_kind": "public_labeled_dataset",
            "allowed_purposes": ["training", "evaluation", "pixel_overlap_check"],
            "modifications": (
                "Preserve the original writer split, filter duplicate or overlapping "
                "training pixels, and scale pixel counts by 16."
            ),
            "files": {filename: digest for filename, digest, _ in _RAW_FILES.values()},
        },
        purpose="license_evidence",
    )
    for name, (filename, _, purpose) in _RAW_FILES.items():
        store.write(
            name, f"source/{filename}", sources[name], kind="uci_csv", purpose=purpose,
            parents=("source_terms",),
        )
    train = prepare_training(store.root / "source", **recipe["source"])
    _json(
        store, "heldout_ids", "data/heldout-image-ids.json", train.heldout_image_ids,
        purpose="pixel_overlap_check", parents=("raw_test",),
    )
    _npz(
        store, "train_data", "data/train.npz", purpose="training",
        parents=("raw_train", "heldout_ids"),
        features=train.features, labels=train.labels, image_ids=train.image_ids,
    )
    _json(
        store, "admission", "admission.json",
        {
            "decision": "allowed",
            "policy": "portable-open-weight.v1",
            "purpose": "training",
            "source_terms_sha256": store.digest("source_terms"),
            "train_data_sha256": store.digest("train_data"),
            "heldout_use": "pixel_overlap_check_only",
            "original_count": train.original_count,
            "accepted_count": len(train.labels),
            "removed_holdout_overlap": train.removed_holdout_overlap,
            "removed_train_duplicate": train.removed_train_duplicate,
        },
        parents=("source_terms", "train_data", "recipe"),
    )
    return store


def _bind_plan(store, recipe):
    admission = json.loads(store.read("admission"))
    if admission["decision"] != "allowed" or admission["train_data_sha256"] != store.digest("train_data"):
        raise ValueError("Dataset admission does not bind the training artifact")
    layout = "optdigits.class-order@" + sha256(json_bytes(CLASS_ORDER))
    _json(
        store, "catalog", "catalog.json",
        {
            "task": _TASK,
            "runtime": _RUNTIME,
            "objective": _OBJECTIVE,
            "admission_sha256": store.digest("admission"),
            "recipe_sha256": store.digest("recipe"),
            "class_order": CLASS_ORDER,
            "signal": {"schema": "class-logits.float32.v1", "alignment": layout},
            "models": {
                role: {"id": model_id, "family": _FAMILY, "width": recipe[role]["width"]}
                for role, model_id in _MODEL_IDS.items()
            },
        },
        purpose="admitted_model_catalog", parents=("admission", "recipe"),
    )
    catalog = json.loads(store.read("catalog"))
    if catalog["admission_sha256"] != store.digest("admission"):
        raise ValueError("Model catalog admission mismatch")
    task_ids = frozenset({catalog["task"]})
    families = frozenset({_FAMILY})
    signal = SignalContract(**catalog["signal"])
    signals = frozenset({signal})
    layouts = frozenset({signal.alignment})
    teacher = catalog["models"]["teacher"]
    student = catalog["models"]["student"]
    registry = CapabilityRegistry(
        tasks=[TaskContract(_TASK, "pixels.u8.8x8.v1", "class-index.v1", "class-logits.float32.v1")],
        models=[
            ModelCapabilities(teacher["id"], teacher["family"], task_ids, signals=signals),
            ModelCapabilities(student["id"], student["family"], task_ids, student_layouts=layouts),
        ],
        objectives=[ObjectiveContract(catalog["objective"], task_ids, families, signals, layouts)],
        runtimes=[RuntimeContract(catalog["runtime"], task_ids, families)],
    )
    plan = registry.plan(PlanRequest(_TASK, teacher["id"], student["id"], _OBJECTIVE, _RUNTIME))
    return plan, {plan.teacher.id: teacher["width"], plan.student.id: student["width"]}


def _fit(store, recipe, plan, widths):
    with np.load(BytesIO(store.read("train_data")), allow_pickle=False) as data:
        features, labels, image_ids = data["features"], data["labels"], data["image_ids"]
    training = recipe["training"]
    fit_settings = {
        key: training[key] for key in ("epochs", "batch_size", "learning_rate")
    }
    records = {}
    trained = {}
    cache = None
    for branch in ("teacher", "hard_label", "distilled"):
        role = "teacher" if branch == "teacher" else "student"
        model_id = plan.teacher.id if branch == "teacher" else plan.student.id
        kd = branch == "distilled"
        temperature = training["temperature"] if kd else 1.0
        soft_weight = training["soft_weight"] if kd else 0.0
        seed = recipe[role]["seed"]
        result = train_classifier(
            features, labels, hidden_width=widths[model_id], class_count=len(CLASS_ORDER),
            seed=seed, **fit_settings, teacher_logits=cache if kd else None,
            temperature=temperature, soft_weight=soft_weight,
        )
        initial = f"{role}_initial"
        if kd:
            with np.load(BytesIO(store.read(initial)), allow_pickle=False) as pinned:
                if any(not np.array_equal(pinned[key], getattr(result.initial_weights, key))
                       for key in _WEIGHTS):
                    raise ValueError("Student initial parameters differ between branches")
        else:
            _weights(
                store, initial, f"models/{role}-initial.npz", result.initial_weights,
                parents=("catalog",),
            )
        if all(np.array_equal(getattr(result.initial_weights, key), getattr(result.weights, key))
               for key in _WEIGHTS):
            raise ValueError(f"{branch} training left the weights unchanged")

        model_name, model_path = _BRANCH_WEIGHTS[branch]
        train_parents = (initial, "train_data") + (("teacher_logits",) if kd else ())
        _weights(
            store, model_name, model_path, result.weights,
            parents=train_parents + ("recipe", "implementation", "dependency_lock"),
        )
        records[branch] = {
            "initial_sha256": store.digest(initial),
            "final_sha256": store.digest(model_name),
            "train_data_sha256": store.digest("train_data"),
            "teacher_cache_sha256": store.digest("teacher_logits") if kd else None,
            "hidden_width": widths[model_id],
            "seed": seed,
            **fit_settings,
            "steps": result.steps,
            "temperature": temperature,
            "soft_weight": soft_weight,
            "losses": list(result.losses),
        }
        trained[branch] = result.weights

        if branch == "teacher":
            _npz(
                store, "teacher_logits", "data/teacher-logits.npz", purpose="training",
                parents=("teacher_weights", "train_data", "catalog"),
                image_ids=image_ids, logits=predict_logits(features, result.weights),
            )
            with np.load(BytesIO(store.read("teacher_logits")), allow_pickle=False) as array:
                if not np.array_equal(image_ids, array["image_ids"]):
                    raise ValueError("Teacher logits do not align with training image IDs")
                cache = array["logits"]

    _json(
        store, "fit", "fit.json", records,
        parents=("teacher_weights", "hard_weights", "distilled_weights"),
    )
    return trained


def _evaluate(store, recipe, trained):
    runtimes = {}
    for branch in ("teacher", "distilled"):
        relative = f"export/{branch}.onnx"
        path = store.root / relative
        path.parent.mkdir(exist_ok=True)
        export_classifier(trained[branch], path)
        store.register_file(
            f"{branch}_onnx", relative, kind="onnx", purpose="cpu_inference",
            parents=(
                _BRANCH_WEIGHTS[branch][0], "source_terms", "implementation", "dependency_lock"
            ),
        )
        runtimes[branch] = load_classifier(path)

    heldout = read_heldout(store.read("raw_test"))
    normalized = heldout.pixels.astype(np.float32) / np.float32(16)
    logits = {
        branch: predict_logits(normalized, weights) for branch, weights in trained.items()
    }
    for branch, runtime in runtimes.items():
        logits[f"{branch}_ort"] = runtime.predict_logits(heldout.pixels)
    _npz(
        store, "heldout", "eval/heldout.npz", purpose="evaluation",
        parents=(
            "raw_test", "teacher_weights", "hard_weights", "distilled_weights",
            "teacher_onnx", "distilled_onnx",
        ),
        image_ids=heldout.image_ids, labels=heldout.labels, **logits,
    )

    models = {name: classification_metrics(value, heldout.labels) for name, value in logits.items()}
    teachers = models["teacher"]["accuracy"]
    students = models["distilled_ort"]["accuracy"]
    parity = students / teachers if teachers else 0.0
    exports = {
        branch: {
            "bytes": store.artifacts[f"{branch}_onnx"]["bytes"],
            "providers": list(runtime.providers),
            "max_abs_logit_delta": float(np.max(np.abs(logits[branch] - logits[f"{branch}_ort"]))),
        }
        for branch, runtime in runtimes.items()
    }
    required = recipe["gates"]
    gates = {
        "teacher_accuracy": teachers > required["accuracy_above"],
        "distilled_accuracy": students > required["accuracy_above"],
        "teacher_parity": parity >= required["teacher_parity_at_least"],
        "predictions_match": all(
            np.array_equal(logits[name].argmax(axis=1), logits[f"{name}_ort"].argmax(axis=1))
            for name in runtimes
        ),
        "logits_match": all(
            np.allclose(
                logits[f"{name}_ort"], logits[name],
                atol=required["export_atol"], rtol=required["export_rtol"],
            )
            for name in runtimes
        ),
        "smaller_export": exports["distilled"]["bytes"] < exports["teacher"]["bytes"],
    }
    scorecard = {
        "models": models,
        "teacher_parity": parity,
        "kd_accuracy_gain": students - models["hard_label"]["accuracy"],
        "exports": exports,
        "gates": gates,
    }
    _json(
        store, "scorecard", "eval/scorecard.json", scorecard,
        purpose="evaluation", parents=("heldout", "fit", "teacher_onnx", "distilled_onnx", "recipe"),
    )
    return scorecard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        recipe_data = args.recipe.read_bytes()
        recipe = _read_recipe(recipe_data)
        store = _start(args.source_dir, recipe_data, recipe, args.output)
        plan, widths = _bind_plan(store, recipe)
        trained = _fit(store, recipe, plan, widths)
        scorecard = _evaluate(store, recipe, trained)
        manifest = store.seal({
            "system": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "numpy": np.__version__,
            "onnx": onnx.__version__, "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider",
        })
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Image distillation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "manifest": str(manifest), "manifest_sha256": sha256(manifest.read_bytes()),
        "scorecard": str(store.root / "eval" / "scorecard.json"), "gates": scorecard["gates"],
    }, indent=2))
    return 0 if all(scorecard["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
