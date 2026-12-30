# Offline phrase generation

The [generate-kd recipe](../recipes/generate_kd.toml) learns to predict the next word repeatedly. The exported generator.npz needs only the OpenDistil decoder and NumPy at inference. It contains four dense network tensors and the ordered word vocabulary. No phrase list, training data, network access or teacher is needed. For applications that must only return approved titles, use [catalog search](SEARCH.md).

## Run the travel demo

Use Python 3.12 with the locked CPU environment. The existing image-cpu extra includes NumPy. The pinned public-domain tzdb 2026f table and its preparation steps are described in [the place-name demo](SEARCH.md). If you already generated places.txt, reuse that file. Choose fresh output paths.

```sh
uv sync --locked --extra image-cpu --extra service
.venv/bin/python scripts/search_places.py --output .opendistil/demo-gen/places.txt
.venv/bin/opendistil --profile generation-cpu run --example generate-kd \
  --input dataset=.opendistil/demo-gen/places.txt --output .opendistil/demo-gen/run
.venv/bin/opendistil scorecards --run .opendistil/demo-gen/run
.venv/bin/opendistil generate \
  --model .opendistil/demo-gen/run/stages/export/generator.npz \
  --query "cheap flights to lon"
```

Reuse a loaded model for interactive requests.

```python
from pathlib import Path
from opendistil.sdk import QueryGenerator

generator = QueryGenerator(Path(".opendistil/demo-gen/run/stages/export/generator.npz"))
print(generator.suggest("cheap flights to lon"))
```

For this example, the model generates “cheap flights to london in july” even though all London queries for that intent were withheld. The words and common endings were seen in other combinations. Suggestions are text predictions and do not indicate availability of a trip.

## What is trained

The demo programmatically combines eight intents, 40 places and five endings including the empty ending. It withholds every ending of one intent per place. The remaining 1,400 synthetic queries produce next-token training rows. The previous two token IDs become two concatenated one-hot vectors. Token zero is both the initial padding and the end-of-query label. A 96-unit ReLU teacher scores these rows. The 32-unit student trains with 80% temperature-scaled forward KL at temperature 2 and 20% cross-entropy. A separate hard-label baseline uses the same student initialization.

The decoder normalizes Unicode with NFKC, folds case and collapses whitespace. A known final token is treated as complete. Otherwise the first generated token must match the unfinished word. A trailing space requests a new word. A beam of 16 paths predicts up to eight tokens, including a possible completion of the partial word, followed by a learned stop. The decoder favors distinct next words and drops repeated bigrams and completions below one tenth of the best phrase probability. It returns up to five results. Blank input, unknown words in the last two context positions, unmatched fragments or a confident stop can return an empty list. Normalized queries are limited to 128 characters.

## Evaluate the result

The demo requires at least 30 distinct held-out intent and place pairs, a top-five hit on at least half of partial prompts and at least five correct unseen extensions of two or more words across three prompts. Each three-character city fragment uniquely identifies a place. This is an easy spelling constraint. The second test supplies the full intent and place and measures generation of withheld endings. The tests measure recombination within a small grammar and do not establish real-world relevance. The teacher and hard-label baseline also solve these tests.

The scorecard times warm SDK calls including decoding. It requires p95 below 50 ms and the complete model file below 200,000,000 bytes. Interpreter, library memory and cold startup are excluded. Timing changes manifest digests. Compare model hashes for reproduction and keep the original manifest hash separately for verification.

## Use your own queries

Copy the recipe. In the data stage, choose a local source_name, set license to `LicenseRef-FirstParty` for your own approved phrases and set sha256 to the lowercase digest from `shasum -a 256 queries.txt`. The local declaration grants no rights. Use one UTF-8 query per line, 100 to 3,000 unique normalized queries, up to 2 MB. Each must have 3 or more words, a final word at least 2 characters long, at most 128 printable characters and no reserved `<eos>` token. The training vocabulary including EOS is limited to 512 entries and training to 30,000 token rows.

```sh
.venv/bin/opendistil --profile generation-cpu run --recipe my-generator.toml \
  --input dataset=queries.txt --output .opendistil/my-generator
```

The first fifth of phrases sorted by normalized UTF-8 SHA-256 form the evaluation split. Every evaluation word must occur in training. The custom scorecard reports final-word completion and two-word continuation. Only size and latency are enforced for custom data. Review quality on representative queries before use. The run directory retains phrases in lineage and evaluation artifacts. Only the exported model is needed to generate suggestions.
