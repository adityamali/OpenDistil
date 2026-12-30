"""Independent checks for word generation with no phrase table or training files."""

import pytest

from opendistil.sdk import QueryGenerator, WorkflowError, bundled_recipe, local_workflows


@pytest.fixture
def toy_model(tmp_path):
    """A small next-word network whose first and second choices are unambiguous."""
    np = pytest.importorskip("numpy")
    words = ["<eos>", "trips", "to", "rome", "tokyo", "next", "weekend"]
    size = len(words)
    weights = np.zeros((size, size), dtype=np.float32)
    for source, target in enumerate([1, 2, 3, 5, 5, 6, 0]):
        weights[source, target] = 14
    weights[2, 4] = 13
    arrays = {
        "w_in": np.vstack([np.zeros_like(weights), np.eye(size, dtype=np.float32)]),
        "b_in": np.zeros(size, dtype=np.float32),
        "w_out": weights,
        "b_out": np.zeros(size, dtype=np.float32),
        "vocab": np.array(words),
    }
    path = tmp_path / "model.npz"
    np.savez(path, **arrays)
    return np, path, arrays


def test_offline_generation_follows_weights_and_stops_at_eos(toy_model):
    np, path, arrays = toy_model
    generator = QueryGenerator(path)
    expected = ["trips to rome next weekend", "trips to tokyo next weekend"]
    results = generator.suggest("  ＴＲＩＰＳ   TO ")
    # The other paths are many orders of magnitude less probable.
    assert results == expected
    assert all(r.startswith("trips to ") and "<eos>" not in r for r in results)
    assert generator.suggest("trips to t")[0] == expected[1]
    arrays["w_out"][2, 3] = 0
    np.savez(path, **arrays)
    assert QueryGenerator(path).suggest("trips to ") == [expected[1]]


def test_empty_and_unseen_fragments_are_bounded(toy_model):
    _, path, _ = toy_model
    generator = QueryGenerator(path)
    assert generator.suggest("  ") == []
    assert generator.suggest("trips to zzz") == []
    assert generator.suggest("unseen to ") == []
    assert generator.suggest("trips to rome next weekend ") == []
    with pytest.raises(WorkflowError):
        generator.suggest("x" * 129)


@pytest.mark.parametrize("corruption", ["nonfinite", "shape", "duplicate", "phrase", "catalog", "eos"])
def test_invalid_generator_artifacts_fail_cleanly(toy_model, corruption):
    np, path, arrays = toy_model
    if corruption == "nonfinite":
        arrays["b_in"][0] = np.inf
    elif corruption == "shape":
        arrays["w_in"] = arrays["w_in"][:-1]
    elif corruption == "duplicate":
        arrays["vocab"][1] = arrays["vocab"][2]
    elif corruption == "phrase":
        arrays["vocab"][1] = "in june"
    elif corruption == "catalog":
        arrays["catalog"] = np.array(["trips to rome"])
    elif corruption == "eos":
        arrays["vocab"][0] = "stop"
    np.savez(path, **arrays)
    with pytest.raises(WorkflowError):
        QueryGenerator(path)


def test_holdout_is_never_a_training_binding(tmp_path):
    recipe = bundled_recipe("generate-kd")
    bad = tmp_path / "misbound.toml"
    bad.write_text(recipe.read_text().replace('"data.training"', '"data.holdout"'))
    with pytest.raises(WorkflowError, match="kind or purpose"):
        local_workflows("generation-cpu").plan(bad)


def test_unpinned_data_does_not_seal_a_run(tmp_path):
    path = tmp_path / "unapproved.txt"
    path.write_text("a changed query source")
    runner = local_workflows("generation-cpu")
    run = tmp_path / "trial"
    with pytest.raises(WorkflowError, match="Stage 'data'"):
        runner.run(bundled_recipe("generate-kd"), inputs={"dataset": path}, output=run)
    assert not (run / "manifest.json").exists()
