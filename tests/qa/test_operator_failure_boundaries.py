"""Release regressions for malformed evidence and failed local HTTP workflows."""

import asyncio
from copy import deepcopy
from hashlib import sha256
import json
import os
import subprocess
import sys

import pytest

from opendistil.__main__ import main
from opendistil.platform.workflow import no_config
from opendistil.sdk import Output, Port, StagePlugin, WorkflowError, WorkflowRunner, inspect_run, run_scorecards


_RECIPE = """\
version = 1
name = "failure_fixture"
[inputs]
source = "fixture.source.v1"

[[stages]]
id = "evaluate"
plugin = "fixture.evaluate.v1"
[stages.inputs]
source = "$source"
[stages.config]

[outputs]
scorecard = "evaluate.report"
"""
_TOKEN = "synthetic-qa-token"
_SCORE = {"correct": 1, "count": 1}


def workflow(tmp_path, report=b'{"correct": 1, "count": 1}'):
    def evaluate(io, _config):
        io.source("source").read_bytes()
        io.emit("report", report)

    source = tmp_path / "source.txt"
    source.write_text("synthetic data")
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(_RECIPE)
    runner = WorkflowRunner((
        StagePlugin("fixture.evaluate.v1", {"source": Port("fixture.source.v1", external=True)},
                    {"report": Output("fixture.scorecard.v1", "report.json", "evaluation")}, no_config, evaluate),
    ))
    return runner, recipe, source


def sealed_run(tmp_path, **kwargs):
    runner, recipe, source = workflow(tmp_path, **kwargs)
    return runner.run(recipe, inputs={"source": source}, output=tmp_path / "run")


def mutate_alias(manifest):
    manifest["artifacts"]["second.report"] = deepcopy(manifest["artifacts"]["evaluate.report"])


@pytest.mark.parametrize("mutate", (
    pytest.param(mutate_alias, id="aliased-artifact-path"),
    pytest.param(lambda m: m["artifacts"]["evaluate.report"]["parents"].append("recipe"), id="duplicate-parent"),
    pytest.param(lambda m: m.update(artifacts={}), id="empty-artifacts"),
    pytest.param(lambda m: m.pop("environment"), id="missing-environment"),
    pytest.param(lambda m: m["artifacts"]["evaluate.report"].pop("kind"), id="missing-kind"),
    pytest.param(lambda m: m["artifacts"]["evaluate.report"].pop("purpose"), id="missing-purpose"),
    pytest.param(lambda m: m["artifacts"]["evaluate.report"]["parents"].append("evaluate.report"), id="self-parent-cycle"),
    pytest.param(lambda m: (m.clear(), m.update(version=1, artifacts={})), id="version-only-document"),
    pytest.param(lambda m: m["artifacts"]["evaluate.report"].update(parents=""), id="wrong-parent-list-type"),
    pytest.param(lambda m: m.update(recipe_sha256="0" * 64), id="wrong-recipe-fingerprint"),
    pytest.param(lambda m: m.update(version=True), id="wrong-version-type"),
))
def test_unanchored_verification_rejects_malformed_manifest(tmp_path, capsys, mutate):
    run = sealed_run(tmp_path)
    original = json.loads(run.manifest.read_bytes())
    mutate(original)
    run.manifest.write_text(json.dumps(original))

    with pytest.raises(WorkflowError, match="evidence verification failed"):
        inspect_run(run.manifest.parent)

    assert main(["verify", "--run", str(run.manifest.parent)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "opendistil: Run evidence verification failed"


@pytest.mark.parametrize("data", (
    pytest.param(b',"extra":' + b"[" * 1100 + b"0" + b"]" * 1100, id="deep-json"),
    pytest.param(b',"version":1', id="duplicate-object-key"),
    pytest.param(b',"number":1e999', id="overflowing-number"),
    pytest.param(br',"extra":"\ud800"', id="lone-surrogate-value"),
    pytest.param(br',"\udfff":0', id="lone-surrogate-key"),
))
def test_invalid_manifest_json_returns_bounded_cli_and_sdk_errors(tmp_path, capsys, data):
    run = sealed_run(tmp_path)
    run.manifest.write_bytes(run.manifest.read_bytes().rstrip()[:-1] + data + b"}")

    with pytest.raises(WorkflowError, match="evidence verification failed"):
        inspect_run(run.manifest.parent)
    assert main(["verify", "--run", str(run.manifest.parent)]) == 1
    assert capsys.readouterr().err.strip() == "opendistil: Run evidence verification failed"


def test_cyclic_artifact_parent_path_rejects_even_with_correct_anchor(tmp_path, capsys):
    run = sealed_run(tmp_path)
    expected = sha256(run.manifest.read_bytes()).hexdigest()
    parent_path = run.outputs["scorecard"].parent
    parent_path.rename(parent_path.with_name("saved-fixture"))
    parent_path.symlink_to(parent_path.name, target_is_directory=True)

    with pytest.raises(WorkflowError, match="evidence verification failed"):
        inspect_run(run.manifest.parent, expected)
    assert main(["verify", "--run", str(run.manifest.parent), "--manifest-sha256", expected]) == 1
    assert capsys.readouterr().err.strip() == "opendistil: Run evidence verification failed"


def test_manifest_fifo_rejects_without_waiting_for_a_writer(tmp_path):
    directory = tmp_path / "unsealed"
    directory.mkdir()
    os.mkfifo(directory / "manifest.json")
    result = subprocess.run([sys.executable, "-m", "opendistil", "verify", "--run", str(directory)],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert result.stderr.strip() == "opendistil: Run evidence verification failed"


@pytest.mark.parametrize("alias_kind", ("hardlink", "different-case"))
def test_two_manifest_paths_cannot_reference_one_file(tmp_path, alias_kind):
    run = sealed_run(tmp_path)
    original = run.outputs["scorecard"]
    alias = original.with_name("REPORT.JSON")
    if alias_kind == "hardlink":
        alias = original.with_name("copy.json")
        os.link(original, alias)
    elif not alias.is_file() or not alias.samefile(original):
        pytest.skip("Filesystem distinguishes upper and lower case names")

    document = json.loads(run.manifest.read_bytes())
    alias_record = deepcopy(document["artifacts"]["evaluate.report"])
    alias_record["path"] = str(alias.relative_to(run.manifest.parent))
    document["artifacts"]["second.report"] = alias_record
    run.manifest.write_text(json.dumps(document))
    with pytest.raises(WorkflowError, match="evidence verification failed"):
        inspect_run(run.manifest.parent)


@pytest.mark.parametrize("report", (
    pytest.param(b"{", id="broken-json"),
    pytest.param(b'{"count":NaN}', id="nonfinite-json"),
    pytest.param(b'{"count":1,"count":2}', id="duplicate-report-key"),
    pytest.param(b'{"depth":' + b"[" * 130 + b"0" + b"]" * 130 + b"}", id="deep-report"),
    pytest.param(br'{"text":"\ud800"}', id="lone-surrogate"),
))
def test_hash_valid_but_malformed_scorecard_returns_bounded_error(tmp_path, capsys, report):
    run = sealed_run(tmp_path, report=report)
    approved = sha256(run.manifest.read_bytes()).hexdigest()

    with pytest.raises(WorkflowError, match="scorecard decoding failed"):
        run_scorecards(run.manifest.parent, approved)
    assert main(["scorecards", "--run", str(run.manifest.parent), "--manifest-sha256", approved]) == 1
    assert capsys.readouterr().err.strip() == "opendistil: Run scorecard decoding failed"


@pytest.mark.parametrize("report,value", ((b"null", None), (b"[1,2]", [1, 2])))
def test_valid_task_defined_json_scorecard_still_decodes(tmp_path, report, value):
    run = sealed_run(tmp_path, report=report)
    approved = sha256(run.manifest.read_bytes()).hexdigest()
    assert inspect_run(run.manifest.parent, approved) == inspect_run(run.manifest.parent)
    assert run_scorecards(run.manifest.parent, approved) == {"evaluate.report": value}


def test_explicit_empty_manifest_anchor_rejects(tmp_path, capsys):
    run = sealed_run(tmp_path)
    with pytest.raises(WorkflowError, match="evidence verification failed"):
        inspect_run(run.manifest.parent, "")
    assert main(["verify", "--run", str(run.manifest.parent), "--manifest-sha256", ""]) == 1
    assert capsys.readouterr().err.strip() == "opendistil: Run evidence verification failed"


@pytest.fixture
def service(tmp_path):
    pytest.importorskip("fastapi")
    from opendistil.control_plane.http import create_app

    runner, recipe, source = workflow(tmp_path)
    output = tmp_path / "service"
    app = create_app(runner, recipes={"fixture": recipe}, inputs={"source": source}, run_root=output, token=_TOKEN)
    return app, output


def request(app, method, path, body=b""):
    """Send a local ASGI request without adding an HTTP-client dependency."""
    async def invoke():
        messages = []
        pending = True

        async def receive():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)

        await app(
            {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
             "query_string": b"", "root_path": "", "headers": [
                 (b"authorization", f"Bearer {_TOKEN}".encode()), (b"content-type", b"application/json")],
             "client": ("127.0.0.1", 10000), "server": ("127.0.0.1", 8000)},
            receive,
            send,
        )
        start, = (message for message in messages if message["type"] == "http.response.start")
        response = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
        return start["status"], json.loads(response)

    return asyncio.run(invoke())


@pytest.mark.parametrize("body", (b'{"recipe":NaN}', b'{"recipe":Infinity}', b'{"recipe":1e999}'))
@pytest.mark.parametrize("path", ("/plan", "/runs"))
def test_nonfinite_http_validation_is_bounded_and_creates_no_run(service, path, body):
    app, output = service
    assert request(app, "POST", path, body) == (422, {"detail": "Invalid request"})
    assert list((output / ".receipts").iterdir()) == []
    assert request(app, "GET", "/plugins")[0] == 200


def test_missing_binding_keeps_failed_id_inspectable_and_allows_recovery(service):
    app, output = service
    status, response = request(app, "POST", "/runs", b'{"recipe":"fixture","inputs":{}}')
    assert status == 422
    failed_id = response["detail"]["run_id"]
    assert json.loads((output / ".receipts" / failed_id).read_bytes()) == {"status": "failed"}
    assert not (output / failed_id / "manifest.json").exists()

    for method, suffix in (("GET", ""), ("GET", "/scorecards"), ("POST", "/verify")):
        assert request(app, method, f"/runs/{failed_id}{suffix}") == (409, {"detail": "Run has no sealed manifest"})
    assert request(app, "GET", f"/runs/{'0' * 32}") == (404, {"detail": "Unknown run"})

    status, response = request(app, "POST", "/runs", b'{"recipe":"fixture","inputs":{"source":"source"}}')
    assert status == 200 and response["run_id"] != failed_id
    assert request(app, "GET", f"/runs/{response['run_id']}/scorecards") == (200, {"evaluate.report": _SCORE})


@pytest.fixture
def complete_service_run(service):
    app, output = service
    status, response = request(app, "POST", "/runs", b'{"recipe":"fixture","inputs":{"source":"source"}}')
    assert status == 200
    run_id = response["run_id"]
    return app, run_id, output / ".receipts" / run_id


@pytest.mark.parametrize("receipt_data", (
    pytest.param(b'{"status":"complete"}', id="missing-digest"),
    pytest.param(b'{"status":"complete","sha256":null}', id="null-digest"),
    pytest.param(b'{"status":"complete","sha256":""}', id="empty-digest"),
    pytest.param(b'{"status":"complete","extra":' + b"[" * 1100 + b"0" + b"]" * 1100 + b"}", id="deep-receipt"),
))
def test_complete_run_requires_valid_receipt_without_falling_back(complete_service_run, receipt_data):
    app, run_id, receipt_path = complete_service_run
    receipt_path.write_bytes(receipt_data)
    for method, suffix in (("GET", ""), ("GET", "/scorecards"), ("POST", "/verify")):
        status, _ = request(app, method, f"/runs/{run_id}{suffix}")
        assert status == 409


@pytest.mark.parametrize("make_nonregular", (os.mkfifo, lambda path: path.symlink_to(path.with_suffix(".saved"))),
                         ids=("fifo", "symlink"))
def test_complete_run_rejects_nonregular_receipt_before_reading(complete_service_run, monkeypatch, make_nonregular):
    app, run_id, receipt_path = complete_service_run
    receipt_path.rename(receipt_path.with_suffix(".saved"))
    make_nonregular(receipt_path)
    read_bytes = type(receipt_path).read_bytes

    def read(path):
        assert path != receipt_path, "Service tried to read a FIFO or linked receipt"
        return read_bytes(path)

    monkeypatch.setattr(type(receipt_path), "read_bytes", read)
    assert request(app, "GET", f"/runs/{run_id}")[0] == 409
