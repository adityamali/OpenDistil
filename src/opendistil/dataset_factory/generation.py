"""Prepare pinned travel combinations or local first-party queries for next-word KD."""

from io import BytesIO
from pathlib import Path

from opendistil.dataset_factory.search import _config, _DEMO_NAME
from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin

# Synthetic training grammar only. Neither this table nor the split is deployed.
_PLACES = (
    "london paris tokyo berlin amsterdam athens auckland bangkok brussels cairo "
    "chicago copenhagen denver dubai helsinki istanbul jakarta kolkata lisbon madrid "
    "melbourne nairobi prague seoul shanghai singapore stockholm sydney taipei toronto "
    "vancouver vienna zurich warsaw budapest bogota havana manila perth honolulu"
).split()
_INTENTS = (
    "cheap flights to", "family hotels in", "train tickets to", "things to do in",
    "direct flights to", "guided tours in", "package deals to", "places to stay in",
)
_SUFFIXES = ("", " in july", " in august", " this summer", " next weekend")


def _travel(data: bytes):
    names = set(data.decode("utf-8").splitlines())
    if not names.issuperset(_PLACES):
        raise ValueError("Missing travel destinations")
    training, holdout = [], []
    for index, place in enumerate(_PLACES):
        for intent_id, intent in enumerate(_INTENTS):
            prompt = f"{intent} {place}"
            phrases = [prompt + suffix for suffix in _SUFFIXES]
            if intent_id == index % len(_INTENTS):
                holdout.append({"prefix": f"{intent} {place[:3]}", "prompt": prompt, "targets": phrases})
            else:
                training.extend(phrases)
    return training, holdout


def _first_party(data: bytes):
    from opendistil.tasks.generation import normalize

    phrases = [normalize(line) for line in data.decode("utf-8").splitlines()]
    if not 100 <= len(phrases) <= 3000 or len(set(phrases)) != len(phrases):
        raise ValueError("Expected 100–3000 unique normalized queries")
    for phrase in phrases:
        words = phrase.split()
        if len(phrase) > 128 or not phrase.isprintable():
            raise ValueError("Expected at most 128 printable characters per query")
        if len(words) < 3 or len(words[-1]) < 2 or "<eos>" in words:
            raise ValueError("Expected three or more words, final word length >=2 and no reserved tokens")
    phrases.sort(key=lambda text: sha256(text.encode()))
    count = len(phrases) // 5
    holdout = []
    for phrase in phrases[:count]:
        words = phrase.split()
        fragment = words[-1][:min(len(words[-1]) - 1, 3)]
        holdout.append({"prefix": " ".join([*words[:-1], fragment]),
                        "prompt": " ".join(words[:-2]), "targets": [phrase]})
    return phrases[count:], holdout


def _encode(training, holdout):
    import numpy as np

    from opendistil.tasks.generation import context_matrix

    vocab = ["<eos>", *sorted({word for phrase in training for word in phrase.split()})]
    if len(vocab) > 512:
        raise ValueError("Expected at most 512 vocabulary entries including EOS")
    ids = {word: i for i, word in enumerate(vocab)}
    if any(word not in ids for probe in holdout for target in probe["targets"] for word in target.split()):
        raise ValueError("Held-out token absent from training vocabulary")
    if sum(len(phrase.split()) + 1 for phrase in training) > 30_000:
        raise ValueError("Exceeded 30000 training rows")
    contexts, labels, row_ids = [], [], []
    for i, phrase in enumerate(training):
        tokens = [0, 0, *(ids[word] for word in phrase.split()), 0]
        for j, target in enumerate(tokens[2:]):
            contexts.append((tokens[j], tokens[j + 1]))
            labels.append(target)
            row_ids.append(f"{i}:{j}")
    buffer = BytesIO()
    np.savez(buffer, features=context_matrix(contexts, len(vocab)),
             labels=np.asarray(labels, dtype=np.int64), image_ids=np.asarray(row_ids))
    return buffer.getvalue(), json_bytes(vocab)


def _execute(io: StageIO, config: dict):
    source = io.source("source")
    if not source.is_file() or source.stat().st_size > 2_000_000:
        raise ValueError("Expected a regular file up to 2 MB")
    data = source.read_bytes()
    if sha256(data) != config["sha256"]:
        raise ValueError("Generation source digest mismatch")
    demo = config["source_name"] == _DEMO_NAME
    training, holdout = _travel(data) if demo else _first_party(data)
    encoded, vocabulary = _encode(training, holdout)
    lineage = {
        "schema_version": 1, **config, "bytes": len(data), "scope": "local reference workflow",
        "generator_sha256": sha256(Path(__file__).read_bytes()), "synthetic_queries": demo,
        "split": ("one round-robin intent per destination, including all suffixes" if demo
                  else "first floor(n/5) normalized queries ordered by SHA-256 of UTF-8"),
        "training_phrases": training, "training_sha256": sha256(encoded),
        "vocabulary_sha256": sha256(vocabulary), "id_scheme": "zero-based phrase index:token index",
        "purposes": ["training", "evaluation", "inference"],
    }
    io.emit("lineage", json_bytes(lineage))
    io.emit("vocabulary", vocabulary, parents=("lineage",))
    io.emit("training", encoded, parents=("lineage", "vocabulary"))
    io.emit("holdout", json_bytes(holdout), parents=("lineage",))


def plugins() -> tuple[StagePlugin, ...]:
    return (StagePlugin(
        "dataset.generation.v1", {"source": Port("generation.source.v1", external=True)},
        {
            "vocabulary": Output("generation.vocabulary.v1", "vocabulary.json", "training"),
            "training": Output("generation.training.v1", "training.npz", "training"),
            "holdout": Output("generation.holdout.v1", "holdout.json", "evaluation"),
            "lineage": Output("generation.lineage.v1", "lineage.json", "evidence"),
        }, _config, _execute,
    ),)
