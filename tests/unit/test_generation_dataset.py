"""Isolation, label alignment and admission checks for query generation."""

from io import BytesIO
import json

import pytest

from opendistil.dataset_factory import generation


def test_travel_withholds_entire_combinations_and_unambiguous_fragments():
    # Exercise the combinator independently of the external pinned source.
    training, probes = generation._travel("\n".join(generation._PLACES).encode())
    assert len(set(training)) == len(training) == 1400
    assert len({p["prefix"] for p in probes}) == len(probes) == 40
    vocabulary = {word for phrase in training for word in phrase.split()}
    for probe in probes:
        place = probe["prompt"].split()[-1]
        fragment = probe["prefix"].split()[-1]
        assert {w for w in vocabulary if w.startswith(fragment)} == {place}
        assert not any(phrase.startswith(probe["prompt"]) for phrase in training)
        assert len(set(probe["targets"])) == 5
        assert all(target.startswith(probe["prefix"]) for target in probe["targets"])
        assert all(len(target.split()) >= len(probe["prompt"].split()) + 2
                   for target in probe["targets"][1:])


def test_next_token_rows_reset_each_phrase_and_include_eos():
    np = pytest.importorskip("numpy")
    data, vocab = generation._encode(["b a", "a b"], [])
    assert json.loads(vocab) == ["<eos>", "a", "b"]
    with np.load(BytesIO(data), allow_pickle=False) as rows:
        assert rows["features"].dtype == np.float32
        assert rows["features"].sum(axis=1).tolist() == [2] * 6
        assert rows["features"].reshape(-1, 2, 3).argmax(axis=2).tolist() == [
            [0, 0], [0, 2], [2, 1], [0, 0], [0, 1], [1, 2],
        ]
        assert rows["labels"].tolist() == [2, 1, 0, 1, 2, 0]
        assert rows["image_ids"].tolist() == ["0:0", "0:1", "0:2", "1:0", "1:1", "1:2"]
    with pytest.raises(ValueError, match="absent"):
        generation._encode(["b a"], [{"targets": ["b x"]}])


def test_first_party_split_is_order_independent_and_rejects_duplicates():
    phrases = [f"city {i} route {j} test" for i in range(10) for j in range(10)]
    training, probes = generation._first_party("\n".join(phrases).encode())
    assert len(training) == 80 and len(probes) == 20
    assert (training, probes) == generation._first_party("\n".join(reversed(phrases)).encode())
    assert set(training).isdisjoint(p["targets"][0] for p in probes)
    for line, reason in (("CITY 0 ROUTE 0 TEST", "unique"), ("test <eos> here", "reserved"),
                         ("city route " + "a" * 128, "printable")):
        with pytest.raises(ValueError, match=reason):
            generation._first_party("\n".join([*phrases, line]).encode())
