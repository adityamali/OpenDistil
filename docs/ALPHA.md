# OpenDistil 0.1.0a1 scope and public contracts

## Supported paths

| Surface | Alpha scope |
|---|---|
| Core | Python 3.12 local SDK, CLI, TOML planner and explicitly registered Python stages. Planning and plugin discovery require only the standard library. |
| `image-cpu` extra | The pinned Optdigits supervised and cached-logit KD workflows, including ONNX CPU export and held-out evaluation. Verification is scoped to Darwin arm64. Other platforms require their own verification. |
| `search-cpu` profile | [Offline catalog ranking](SEARCH.md) through the search-kd recipe, suggest command and SearchIndex SDK. Uses image-cpu dependencies. |
| `generation-cpu` profile | [Offline phrase generation](GENERATION.md) through generate-kd, the generate command and QueryGenerator SDK. Uses NumPy from the CPU environment. |
| `service` extra | Local authenticated FastAPI access to the same image CPU planner, runner, scorecards and manifest verification. See the [service guide](SERVICE.md). |
| `qwen-mlx` | Experimental Apple silicon source code. The public alpha does not yet include a runnable recipe, approved input acquisition route or installed Qwen profile. Cabin quality and target Linux qualification remain open. |

The operator UI, external deployment and additional model/task combinations remain roadmap items. Plugins are trusted Python registered by the caller and execute in the runner process. A recipe selects only registered plugin IDs.

## Optdigits inputs

Place the original UCI train and test files in one directory and pass that directory as `--input dataset=PATH`. The stage verifies both files against these pins.

| File | SHA-256 |
|---|---|
| [optdigits.tra](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra) | `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd` |
| [optdigits.tes](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes) | `6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8` |

## Version 1 recipe and execution plan

- A UTF-8 TOML recipe has exactly `version = 1`, `name`, `inputs`, `stages` and `outputs`. Input names map to external source kinds. Each stage has exactly `id`, `plugin`, `inputs` and `config`. Recipe, stage, port and binding names match `[a-z][a-z0-9_-]{0,63}`. Plugin IDs are dot-separated names ending in `.vN` for a positive integer version.
- A stage binds each declared port to `$input` for an external source or `stage.output` for an artifact. The planner matches kinds and any required artifact purpose. Every declared external input is used, and at least one named result maps to an existing stage output.
- The planner rejects unknown plugins or fields, invalid config, type or purpose mismatches, unresolved references and cycles before dispatch. The plan is a JSON-compatible object with `version`, `name`, `recipe_sha256`, `inputs`, `outputs` and dependency-ordered `stages`. Each resolved stage exposes `id`, `plugin`, `inputs`, `config` and `outputs`. Independent stages have no contractual relative order.

## SDK and CLI

- Import `local_workflows`, `bundled_recipe`, `WorkflowRunner`, `StagePlugin`, `StageIO`, `Port`, `Output`, `RunResult`, `WorkflowError` and `WORKFLOW_PROFILES` from `opendistil.sdk`. Supply a recipe `Path` to `plan` or `run`. `plugins()` describes the registered stages and ports. `run` accepts named input paths and a fresh output directory and returns a manifest path and named output paths.
- Register a `StagePlugin(id, inputs, outputs, parse_config, execute)` with `WorkflowRunner`. Use `Port(kind, external=False, purpose=None)` and `Output(kind, filename, purpose)` for bindings. The config callback returns a JSON-compatible `dict`. It can raise `ValueError` or `TypeError` to signal invalid config. The execution callback uses `StageIO` to resolve external sources, read or verify bound artifacts, and write declared outputs. Supported methods are `source`, `input_id`, `read`, `digest`, `input_file`, `input_parents`, `emit` and `file_outputs`.
- Run `opendistil plugins`, `opendistil plan --recipe PATH` or `opendistil run --recipe PATH --input NAME=PATH --output PATH`. The `plan` and `run` commands also accept `--example optdigits-supervised` or `--example optdigits-kd` in place of `--recipe`. Use the same names with `bundled_recipe`. The CLI also has `show`, `scorecards` and `verify` for completed runs, each with an optional expected manifest SHA-256. Successful CLI output is JSON. Workflow failures return nonzero with a diagnostic. The SDK raises `WorkflowError` for workflow errors and may propagate filesystem errors.

## Version 1 run manifest

Successful runs write `manifest.json` with `version`, `recipe_sha256`, `environment` and `artifacts`. Each artifact record has `path` relative to the run directory, `kind`, `purpose`, `bytes`, `sha256` and `parents` referencing artifact IDs in the manifest. Stock runs record the recipe, resolved plan, reference dependency lock and implementation hashes. Use the lock to reproduce the dependency environment. A failed execution may leave partial files with no sealed manifest.

Inspection requires integer version 1, an environment object and a nonempty artifact map containing `recipe`. Digests are lowercase SHA-256 hex strings, and `recipe_sha256` must match the recipe artifact. Artifact IDs, kinds and purposes are nonempty strings; byte counts are nonnegative integers. Paths are unique canonical relative paths without traversal or symlinks. Artifact file identities (device and inode) must also be distinct within a manifest, including from the manifest itself; hardlink and case-insensitive aliases are rejected. Parents are distinct artifact IDs forming an acyclic graph. Manifest and artifact paths must refer to regular files.

Inspected JSON uses unique object keys, finite numbers, UTF-8-encodable strings and at most 128 nested levels below the root. Malformed evidence raises `WorkflowError` through shared inspection and scorecard functions. Scorecard values remain task-defined JSON, including finite scalar and array values; there is no classification-specific report shape imposed on other plugins. Structural verification checks consistency. Supply a trusted manifest digest to establish the identity of previously approved evidence.

Keep the documented v1 names, types and meanings compatible across alpha builds. Changes that break a documented contract require a new version. Consumers should tolerate additive manifest and plan fields. Error wording, implementation module layout and experimental profile internals may change.
