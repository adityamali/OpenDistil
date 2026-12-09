"""Admit the exact first-party D1-09 cabin fixture corpus."""

import json

from opendistil.platform.local_artifacts import json_bytes, sha256
from opendistil.platform.workflow import Output, Port, StageIO, StagePlugin, no_config


_SOURCE_SHA = "ed308c0460ff05bb191da35d0ebe95d3f1bc82ba011d819ba5fbfef89c5b7f2e"
_SOURCE_ID = "qwen3-cabin-smoke.v1"


def _admit(io: StageIO, _config: dict) -> None:
    from opendistil.tasks.cabin.contract import guard_output

    source = io.source("source").read_bytes()
    if sha256(source) != _SOURCE_SHA:
        raise ValueError("Cabin workflow requires the exact approved first-party D1-09 fixture source")
    recipe = json.loads(source)
    system = recipe["system"]
    training, evaluation = recipe["training"], recipe["evaluation"]
    if (
        recipe["id"] != _SOURCE_ID
        or recipe["model_role"] != "primary_student"
        or not isinstance(system, str)
        or not system.strip()
        or len(training) != 2
        or len(evaluation) != 5
    ):
        raise ValueError("D1-09 cabin fixture source has unexpected model, system text or split counts")
    rows = training + evaluation
    ids = [row["id"] for row in rows]
    transcripts = [" ".join(row["transcript"].casefold().split()) for row in rows]
    if not all(ids) or len(set(ids)) != len(rows):
        raise ValueError("Cabin fixture IDs must be nonempty and disjoint")
    if not all(transcripts) or len(set(transcripts)) != len(rows):
        raise ValueError("Cabin fixture transcripts must be nonempty and disjoint")
    for row in rows:
        answer = json.dumps(row["answer"], ensure_ascii=False, allow_nan=False)
        if guard_output(answer) != row["answer"]:
            raise ValueError(f"Cabin fixture answer violates the response contract: {row['id']}")

    training_data = json_bytes({"system": system, "rows": training})
    evaluation_data = json_bytes({"system": system, "rows": evaluation})
    io.emit("admission", json_bytes({
        "schema_version": 1,
        "decision": "allowed",
        "source_id": _SOURCE_ID,
        "source_kind": "first_party_fixtures",
        "source_sha256": _SOURCE_SHA,
        "scope": "D1-12 local engineering",
        "training_count": len(training),
        "evaluation_count": len(evaluation),
        "training_sha256": sha256(training_data),
        "evaluation_sha256": sha256(evaluation_data),
        "disjoint_ids": True,
        "disjoint_transcripts": True,
    }))
    io.emit("training", training_data, parents=("admission",))
    io.emit("evaluation", evaluation_data, parents=("admission",))


def plugins() -> tuple[StagePlugin, ...]:
    return (
        StagePlugin(
            "dataset.cabin_admit.v1",
            {"source": Port("cabin.fixture_source.v1", external=True)},
            {
                "admission": Output("cabin.corpus_admission.v1", "admission.json", "license_evidence"),
                "training": Output("cabin.train_text.v1", "training.json", "training"),
                "evaluation": Output("cabin.eval_text.v1", "evaluation.json", "evaluation"),
            },
            no_config,
            _admit,
        ),
    )
