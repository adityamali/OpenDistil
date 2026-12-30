"""Regression checks for the offline suggestion recipe and ranking contract."""

from hashlib import sha256
import tomllib

import pytest

from opendistil.eval_harness.search import metrics
from opendistil.sdk import SearchIndex, WorkflowError, bundled_recipe, local_workflows
from opendistil.tasks.search import features, rank


def test_rank_five_counts_but_rank_six_and_empty_results_do_not():
    ranked = [list("abcde"), list("abcde"), list("abcdef"), []]
    actual = metrics(ranked, ["a", "e", "f", "z"])
    assert actual["mrr_at_5"] == pytest.approx(0.30)
    assert actual["hit_at_5"] == 0.50
    assert actual["count"] == 4


@pytest.mark.parametrize("ranked,targets", [
    ([], []), ([["a"]], ["a", "b"]), ([["a", "a"]], ["a"]), (["a"], ["a"]),
])
def test_invalid_rankings_are_not_scoreable(ranked, targets):
    with pytest.raises(ValueError):
        metrics(ranked, targets)


def test_search_holdout_cannot_train_student(tmp_path):
    recipe = bundled_recipe("search-kd")
    modified = tmp_path / "misbound.toml"
    modified.write_text(recipe.read_text().replace('"data.training"', '"data.holdout"'))
    with pytest.raises(WorkflowError, match="rejects the kind or purpose"):
        local_workflows("search-cpu").plan(modified)


def test_empty_catalog_cannot_seal_a_model(tmp_path):
    dataset = tmp_path / "empty.txt"
    dataset.write_text("  \n")
    run = tmp_path / "failed"
    with pytest.raises(WorkflowError, match="Stage 'data'"):
        local_workflows("search-cpu").run(
            bundled_recipe("search-kd"), inputs={"dataset": dataset}, output=run,
        )
    assert not (run / "manifest.json").exists()


def test_binary_ranking_uses_relative_evidence_and_stable_ties():
    np = pytest.importorskip("numpy")
    scores = np.array([[99, 100], [1, 5], [2, 6], [3, 6], [3, 3], [1, 0]])
    assert rank(scores, list("abcdef")) == list("bcdae")
    with pytest.raises(WorkflowError):
        rank(np.array([[0, np.nan]]), ["item"])


def test_prefix_features_allow_edits_and_swaps():
    pytest.importorskip("numpy")
    assert features("lond", ["london"])[0, 0] == 1.0
    assert features("lxnd", ["london"])[0, 0] == 0.75
    assert features("lnod", ["london"])[0, 2] == 1.0


@pytest.fixture
def custom_catalog(tmp_path):
    for package in ("numpy", "onnx", "onnxruntime"):
        pytest.importorskip(package)
    titles = [sha256(str(i).encode()).hexdigest()[:10] for i in range(40)]
    catalog = tmp_path / "titles.txt"
    catalog.write_text("\n".join(titles))
    original = bundled_recipe("search-kd").read_text()
    config = tomllib.loads(original)["stages"][0]["config"]
    source = original.replace(config["source_name"], "fixture").replace(config["license"], "LicenseRef-FirstParty")
    source = source.replace(config["sha256"], sha256(catalog.read_bytes()).hexdigest())
    return titles, catalog, source


@pytest.mark.parametrize("change,diagnostic", [
    ("teacher", "logits from the evaluated teacher"),
    ("split", "share the catalog training split"),
])
def test_search_evaluation_requires_actual_teacher_and_shared_split(tmp_path, custom_catalog, change, diagnostic):
    _, catalog, source = custom_catalog
    if change == "teacher":
        source = source.replace('teacher = "teacher.model"', 'teacher = "hard.model"')
        source = source.replace('hard = "hard.model"', 'hard = "teacher.model"')
    else:
        parts = source.split("[[stages]]")
        parts.insert(2, parts[1].replace('id = "data"', 'id = "other"'))
        source = "[[stages]]".join(
            part.replace('"data.training"', '"other.training"') if 'id = "hard"' in part else part
            for part in parts
        )
    recipe = tmp_path / "misbound.toml"
    recipe.write_text(source)
    with pytest.raises(WorkflowError, match=diagnostic):
        local_workflows("search-cpu").run(recipe, inputs={"dataset": catalog}, output=tmp_path / "run")
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_custom_catalog_exports_offline_pair_and_rejects_mismatched_catalog(tmp_path, custom_catalog):
    titles, catalog, source = custom_catalog
    # Stop after export so the QA fixture never makes hardware or quality claims.
    source = source.split('[[stages]]\nid = "evaluate"')[0]
    recipe = tmp_path / "custom.toml"
    recipe.write_text(source + '[outputs]\nmodel = "export.runtime"\ncatalog = "data.catalog"\n')
    runner = local_workflows("search-cpu")
    result = runner.run(recipe, inputs={"dataset": catalog}, output=tmp_path / "run")
    index = SearchIndex(result.outputs["model"], result.outputs["catalog"])
    assert index.suggest("  ") == []
    query = titles[0][:5]
    ranked = index.suggest(query)
    assert len(set(ranked)) == len(ranked) == 5 and set(ranked) <= set(titles)
    assert index.suggest("  " + query.upper() + "  ") == ranked
    with pytest.raises(WorkflowError):
        index.suggest("a" * 129)
    damaged = tmp_path / "other.json"
    damaged.write_bytes(result.outputs["catalog"].read_bytes() + b" ")
    with pytest.raises(WorkflowError, match="mismatched catalog"):
        SearchIndex(result.outputs["model"], damaged)
    catalog.write_text(catalog.read_text() + "\nother title")
    with pytest.raises(WorkflowError, match="digest mismatch"):
        runner.run(recipe, inputs={"dataset": catalog}, output=tmp_path / "stale")
