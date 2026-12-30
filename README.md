# OpenDistil

OpenDistil runs local model training, distillation, export and evaluation from versioned recipes. The current public alpha provides a pinned CPU image-classification example using UCI Optdigits, a NumPy student and ONNX Runtime inference. It exposes the same workflow through a Python SDK, CLI and optional local FastAPI service.

## Offline search suggestions

[Generate new phrases](docs/GENERATION.md) with the generate-kd recipe and generation-cpu profile. The offline travel demo uses a small next-word network. Use the generate command or QueryGenerator in Python with only the exported generator.npz file.

[Train and try the search-kd recipe](docs/SEARCH.md) with a pinned place-name catalog or your own titles. The search-cpu profile trains a relevance teacher, distills a smaller student and exports a CPU ONNX model. Use the suggest command or reuse SearchIndex from Python.

## Quickstart

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Install the locked CPU and service dependencies from this checkout:

```sh
uv sync --locked --no-dev --extra image-cpu --extra service
.venv/bin/opendistil plugins
.venv/bin/opendistil plan --example optdigits-kd
```

Download the [original UCI Optdigits train and test files](docs/ALPHA.md#optdigits-inputs) into one directory. The workflow checks their SHA-256 pins before training and keeps the original test split out of model fitting. Run the supervised and cached-logit distillation examples into separate, new directories:

```sh
.venv/bin/opendistil run --example optdigits-supervised \
  --input dataset=/path/to/optdigits --output /path/to/supervised-run
.venv/bin/opendistil run --example optdigits-kd \
  --input dataset=/path/to/optdigits --output /path/to/kd-run
.venv/bin/opendistil verify --run /path/to/kd-run
.venv/bin/opendistil scorecards --run /path/to/kd-run
```

The CLI returns a sealed manifest and selected output paths. The [alpha contract](docs/ALPHA.md) describes recipe bindings, plugin registration and artifact evidence. The [local service guide](docs/SERVICE.md) covers the optional HTTP surface.

## Python SDK

```python
from pathlib import Path
from opendistil.sdk import bundled_recipe, local_workflows

runner = local_workflows()
recipe = bundled_recipe("optdigits-kd")
plan = runner.plan(recipe)
result = runner.run(
    recipe,
    inputs={"dataset": Path("/path/to/optdigits")},
    output=Path("/path/to/kd-run"),
)
print(plan["name"], result.manifest)
```

Trusted Python stages implement typed input and output ports. The planner rejects missing or incompatible bindings before execution. Successful runs record the recipe, resolved plan, dependency lock, implementation hashes and artifact lineage.

## Verification status

The CPU workflows have local Darwin arm64 evidence. The [CI fast gate](docs/CI.md) checks source tests, clean wheel and source-distribution installs, and a synthetic end-to-end workflow. Real model and device results require separate audited runs. Qwen model code is experimental in this source tree; a public runnable recipe and input acquisition path are still pending. Project license and redistribution review are also pending.
