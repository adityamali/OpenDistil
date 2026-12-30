# Offline search suggestions

Use this reference when suggestions must come from a known catalog. A small neural network scores each query and candidate using ten lexical features such as prefix edit similarity, character swaps and bigram overlap. It returns five normalized titles in descending order of relevance, with ties in catalog order. It always returns five for a nonblank query, even if none is a good match. Blank queries return an empty list. There is no personalization or free-form generation.

## Try the place-name demo

Run from the checkout on Python 3.12. The existing image-cpu extra provides NumPy, ONNX and ONNX Runtime for both CPU profiles. Once installed, the workflow runs locally without a model download or API key. Use fresh output paths for each run.

```sh
uv sync --locked --extra image-cpu --extra service
.venv/bin/python scripts/search_places.py --output .opendistil/demo/places.txt
.venv/bin/opendistil --profile search-cpu plan --example search-kd
.venv/bin/opendistil --profile search-cpu run --example search-kd \
  --input dataset=.opendistil/demo/places.txt --output .opendistil/demo/kd
.venv/bin/opendistil scorecards --run .opendistil/demo/kd
.venv/bin/opendistil suggest --model .opendistil/demo/kd/stages/export/model.onnx \
  --catalog .opendistil/demo/kd/stages/data/catalog.json --query lnod
```

The helper reads the public-domain tzdb 2026f zone.tab at /usr/share/zoneinfo/zone.tab. If your system has a different version, supply the matching file with `--source PATH` or use your own catalog below. The pinned source SHA-256 is `e2e8e31c4e10f44576c79345e76060591dbb3eef6ce14e006afc8a373caa9593`. The helper takes the final zone component, replaces underscores with spaces, lowercases, deduplicates, drops names shorter than five characters and sorts. The recipe checks the resulting file digest before training.

## Reuse the model

Copy model.onnx and catalog.json together. The model pins the exact catalog bytes and feature version. Keep the run manifest digest separately for trusted verification with `opendistil verify --run PATH --manifest-sha256 HASH`. The two files need OpenDistil's feature code, Python, NumPy and ONNX Runtime on the inference host. An ONNX session alone expects ten floats per candidate. Reuse one session across keystrokes to avoid loading the runtime each time.

```python
from pathlib import Path
from opendistil.sdk import SearchIndex

run = Path(".opendistil/demo/kd")
index = SearchIndex(run / "stages/export/model.onnx", run / "stages/data/catalog.json")
print(index.suggest("lnod"))  # London ranks first on the reference run
```

## Train on your own catalog

Copy [the recipe](../recipes/search_kd.toml). Provide a UTF-8 file up to 2 MB with one first-party title per line. Use 30 to 2,000 unique entries of 5 to 128 characters after NFKC normalization, case folding and whitespace cleanup. Use a descriptive local source_name, set license to `LicenseRef-FirstParty` only for your own approved input and replace sha256 with the lowercase digest from `shasum -a 256 titles.txt`. These declarations describe local use and grant no redistribution rights. Run with the edited recipe or call the SDK.

```sh
.venv/bin/opendistil --profile search-cpu run --recipe my-search.toml \
  --input dataset=titles.txt --output .opendistil/my-search
```

```python
from pathlib import Path
from opendistil.sdk import SearchIndex, local_workflows

result = local_workflows("search-cpu").run(
    Path("my-search.toml"), inputs={"dataset": Path("titles.txt")},
    output=Path(".opendistil/my-search-sdk"),
)
index = SearchIndex(result.outputs["model"], result.outputs["catalog"])
```

## What the scorecard measures

The first fifth of normalized titles by SHA-256 form the evaluation pool. Training excludes those candidates even as negatives. The synthetic generator creates distinct partial prefixes and single-edit probes when possible. Training pairs each intended completion with four nearby competitors. Every query ranks the full catalog at evaluation. Ambiguous prefixes have a single labeled target. Similar titles can therefore be useful suggestions even when they score as misses.

The 64-unit teacher and 12-unit hard-label baseline train on binary relevance. The 12-unit student uses the same initialization as the baseline, with 80% forward KL at temperature 2 and 20% hard-label loss. The recipe compares the exported FP32 student with its native logits and evaluates both references. A failed gate leaves an unsealed run. The minimum mean reciprocal rank at five is 0.65 and 95% of the positive teacher score. A hit at rank k earns 1/k and misses earn zero. The size gate counts model plus catalog below 200,000,000 bytes, excluding installed software. Warm p95 must be below 50 ms for feature extraction, inference and sorting after one warmup. Process startup and loading are excluded. Work grows with catalog size.

On the reference M1, 78 held-out titles produced 155 synthetic probes. The teacher, baseline and deployed student scored 0.9301, 0.9151 and 0.9220 MRR@5 respectively. The student hit 151 targets in five guesses and the baseline hit 152. This benchmark measures spelling and prefix matching. Real query quality needs evaluation on your own representative searches. Timing varies between runs, so compare model and catalog digests separately from the timed manifest.
