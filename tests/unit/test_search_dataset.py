"""Synthetic fixtures for search catalog admission and isolation."""

from io import BytesIO
import json

import pytest

from opendistil.dataset_factory import search


def test_demo_pin_and_local_scope_are_distinct():
    demo = dict(source_name=search._DEMO_NAME, license=search._DEMO_LICENSE, sha256=search._DEMO_SHA)
    assert search._config(demo) == demo
    for override in ({"license": "LicenseRef-FirstParty"}, {"source_name": "other"}, {"sha256": "0" * 64}):
        with pytest.raises(ValueError):
            search._config({**demo, **override})
    with pytest.raises(ValueError):
        search._config(dict(source_name="other", license="unknown", sha256="0" * 64))


def test_input_integrity_and_normalized_collisions():
    raw = b"\n".join(f"Title {n}".encode() for n in range(30))
    with pytest.raises(ValueError, match="digest"):
        search._catalog(raw + b"\n", search.sha256(raw))
    duplicate = raw + b"\n TITLE  0"
    with pytest.raises(ValueError, match="Duplicate"):
        search._catalog(duplicate, search.sha256(duplicate))
    for payload in (b"a\n" + raw, b"a" * 129 + b"\n" + raw, b"\n".join(raw.splitlines()[:29])):
        with pytest.raises(ValueError, match="titles"):
            search._catalog(payload, search.sha256(payload))


def test_training_rows_can_be_reconstructed_from_lineage(tmp_path):
    np = pytest.importorskip("numpy")
    from opendistil.tasks.search import features

    source = tmp_path / "titles"
    source.write_text("\n".join(f"{n:03d} example" for n in range(40)))
    config = search._config(dict(source_name="fixture", license="LicenseRef-FirstParty",
                                 sha256=search.sha256(source.read_bytes())))

    class Sink:
        def __init__(self):
            self.outputs = {}

        def source(self, name):
            return source

        def emit(self, name, data, parents=()):
            self.outputs[name] = data

    first, second = Sink(), Sink()
    for sink in (first, second):
        search._execute(sink, config)
    assert first.outputs == second.outputs
    lineage = json.loads(first.outputs["lineage"])
    evaluation = json.loads(first.outputs["holdout"])
    training_titles = set(lineage["training_titles"])
    assert len(training_titles) == 32
    assert training_titles.isdisjoint(e["target"] for e in evaluation)
    heldout_queries = {e["query"] for e in evaluation}
    with np.load(BytesIO(first.outputs["training"]), allow_pickle=False) as rows:
        matrix, labels, ids = rows["features"], rows["labels"], rows["image_ids"]
    assert len(set(ids)) == len(matrix) == 5 * len(lineage["training_examples"])
    for i, example in enumerate(lineage["training_examples"]):
        query = example["query"]
        assert query not in heldout_queries
        titles = [example["target"], *example["negatives"]]
        assert len(set(titles)) == 5 and set(titles) <= training_titles
        block = slice(i * 5, (i + 1) * 5)
        np.testing.assert_array_equal(labels[block], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(matrix[block], features(query, titles))
        assert ids[block].tolist() == [search.sha256(search.json_bytes([query, t])) for t in titles]
