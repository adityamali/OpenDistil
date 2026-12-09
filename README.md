# OpenDistil

OpenDistil runs local model training, distillation, export, and evaluation from versioned recipes. The first registered workflow uses the pinned UCI Optdigits data and a NumPy classifier with ONNX Runtime CPU inference.

See the [OSS publication checklist](docs/BLUEPRINT.md#oss-publication-checklist) for the work remaining before a public release.

## Local alpha

The [alpha scope and public contracts](docs/ALPHA.md) describe the Python 3.12 SDK, CLI, recipe and run manifest. A local alpha wheel includes the Optdigits recipes. Install it in a clean Python 3.12 environment:

```sh
uv venv --python 3.12
uv pip install 'opendistil[image-cpu] @ ./dist/opendistil-0.1.0a1-py3-none-any.whl'
.venv/bin/opendistil plan --example optdigits-kd
.venv/bin/opendistil run --example optdigits-kd --input dataset=/path/to/optdigits --output ./kd-run
```

For reproducible local verification, install CPU dependencies from the locked export using `uv export --locked --extra image-cpu --no-emit-project`, then install the wheel with `--no-deps`. The SDK can locate the same recipes with `from opendistil.sdk import bundled_recipe`.

## CLI

From the source checkout, use the OpenDistil Python entry point. List registered stages and validate recipe graphs with Python 3.12. Those commands only require the standard library.

```sh
PYTHONPATH=src uv run --no-project --python 3.12 python -m opendistil plugins
PYTHONPATH=src uv run --no-project --python 3.12 python -m opendistil plan --recipe recipes/optdigits_workflow_kd.toml
```

Install the locked CPU dependencies and place the two [pinned Optdigits files](CONTEXT.md#d1-08-local-optdigits-result) in `.opendistil/inputs/optdigits`. Each execution writes to a fresh output directory.

```sh
uv sync --locked --extra image-cpu
PYTHONPATH=src uv run --locked --offline --extra image-cpu python -m opendistil run \
  --recipe recipes/optdigits_workflow_kd.toml \
  --input dataset=.opendistil/inputs/optdigits \
  --output .opendistil/runs/optdigits-kd-example
```

The [distillation recipe](recipes/optdigits_workflow_kd.toml) fits a teacher and matched students, captures teacher logits, exports ONNX models and evaluates on the original holdout. The [supervised recipe](recipes/optdigits_workflow_supervised.toml) uses the same stages for a hard-label student. The CLI returns the manifest and selected outputs.

## Python SDK

```python
from pathlib import Path

from opendistil.sdk import local_workflows

runner = local_workflows()
recipe = Path("recipes/optdigits_workflow_supervised.toml")
plan = runner.plan(recipe)
result = runner.run(
    recipe,
    inputs={"dataset": Path(".opendistil/inputs/optdigits")},
    output=Path(".opendistil/runs/optdigits-supervised-example"),
)
print(result.manifest, result.outputs["scorecard"])
```

Recipes reference versioned stage IDs from the registry. A binding names a supplied input such as `$dataset` or a stage artifact such as `teacher.model`. The planner rejects missing or incompatible bindings, unknown configuration and cyclic dependencies before dispatch. Each run records the resolved graph, source and implementation hashes, and artifact parents.

New trusted Python stages can be registered through [the workflow SDK](src/opendistil/sdk.py). The current runner is local and synchronous. SDK callers select the Qwen registry with `local_workflows("qwen-mlx")`.

## Qwen3 on MLX

The [Qwen recipe](recipes/qwen3_cabin_workflow.toml) links the pinned local Qwen3-0.6B model, the verified cabin corpus and the approved D1-09 LoRA teacher. It prepares response-only masks, captures teacher top-k probabilities and residual mass, trains a fresh student adapter, then reloads it for guarded held-out evaluation. The source records and weights come from the [D1-09 setup](CONTEXT.md#d1-09-qwen3-tokenizer-gate-and-cabin-smoke). The run expects Apple Silicon with native Metal access.

```sh
uv sync --project environments/cabin --locked
PYTHONPATH=src uv run --no-project --python 3.12 python -m opendistil \
  --profile qwen-mlx plan --recipe recipes/qwen3_cabin_workflow.toml
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  uv run --project environments/cabin --locked --offline python -m opendistil \
  --profile qwen-mlx run --recipe recipes/qwen3_cabin_workflow.toml \
  --input snapshots=.opendistil/inputs/qwen3 --input corpus=recipes/cabin_smoke.json \
  --input teacher=.opendistil/runs/cabin-smoke-01 \
  --input teacher_audit=.opendistil/runs/cabin-smoke-a5.json \
  --output .opendistil/runs/qwen-workflow-example
```

The base reference records its local path and immutable file digests. Stages verify the checkpoint before loading it and the run directory stores only the recipe, small evidence artifacts, and LoRA adapter.

## Qwen3 edge export and profiling

The [edge recipe](recipes/qwen3_cabin_edge_workflow.toml) trains the same local Qwen3 student and exports its fitted adapter with the pinned base to GGUF `Q4_K_M` and ONNX Runtime GenAI `INT4`. Each export has a separate CPU profiling stage. The ONNX payload includes its external weights, config, and tokenizer files. Run on Apple Silicon with the same locked cabin environment and the pinned tools listed in [the D1-13 setup](CONTEXT.md#d1-13-qwen3-export-and-cpu-profiling).

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  uv run --project environments/cabin --locked --offline python -m opendistil \
  --profile qwen-mlx run --recipe recipes/qwen3_cabin_edge_workflow.toml \
  --input snapshots=.opendistil/inputs/qwen3 --input corpus=recipes/cabin_smoke.json \
  --input teacher=.opendistil/runs/cabin-smoke-01 \
  --input teacher_audit=.opendistil/runs/cabin-smoke-a5.json \
  --input edge_tools=.opendistil/tools/d1-13 \
  --output .opendistil/runs/qwen-edge-example
```

Each profile reports the complete payload size and the fresh CPU runtime process's peak RSS in bytes after a 2,048-token workload. These are macOS host measurements. The Linux target requires its own run.

To profile an existing verified export, give the export stage an explicit `reuse_receipt_sha256`. The runner reads the producer receipt, A5 audit, and payload from `edge_tools/verified-exports/<backend>`, checks their bindings to the current student and toolchain, and clones the payload on APFS. Profiling still runs in fresh processes. [Verified-reuse evidence and recipe](CONTEXT.md#d1-13-qwen3-export-and-cpu-profiling)

## Repeated ONNX 2K CPU profiles

The [experimental ONNX stress recipe](recipes/qwen3_onnx_cpu_stress.toml) derives shared FP16 KV storage from the audited Qwen3 bundle. It keeps FP32 attention arithmetic, and the INT4 weight data and tokenizer files are byte-identical. Each profile measures a fresh CPU process from launch through the final KV write. The report retains every run and compares the maximum to 1,000,000,000 bytes. The experiment failed its frozen logit-parity check and is separate from the approved default workflow.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  uv run --project environments/cabin --locked --offline python -m opendistil \
  --profile qwen-mlx run --recipe recipes/qwen3_onnx_cpu_stress.toml \
  --input candidate=.opendistil/runs/qwen-edge-verified-01 \
  --input audit=.opendistil/runs/qwen-edge-a5.json \
  --input edge_tools=.opendistil/tools/d1-13 \
  --output .opendistil/runs/qwen-onnx-stress-example
```
