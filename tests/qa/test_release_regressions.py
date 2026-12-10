"""Fast release checks at the public workflow and evidence boundaries.

These fixtures exercise contract behavior. They do not qualify a model or device.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from opendistil.sdk import (
    Output,
    Port,
    StagePlugin,
    WorkflowError,
    WorkflowRunner,
    inspect_run,
    run_scorecards,
)
from opendistil.platform.workflow import no_config


_ROOT = Path(__file__).resolve().parents[2]
_RECIPE = """\
version = 1
name = "release_fixture"
[inputs]
source = "fixture.source.v1"

[[stages]]
id = "data"
plugin = "fixture.data.v1"
[stages.inputs]
source = "$source"
[stages.config]

[[stages]]
id = "fit"
plugin = "fixture.fit.v1"
[stages.inputs]
training = "data.training"
[stages.config]

[[stages]]
id = "evaluate"
plugin = "fixture.evaluate.v1"
[stages.inputs]
model = "fit.model"
holdout = "data.holdout"
[stages.config]

[outputs]
report = "evaluate.report"
"""


def _runner(fail_fit=None):
    def data(io, _config):
        io.source("source").read_bytes()
        io.emit("training", b"train")
        io.emit("holdout", b"test")

    def fit(io, _config):
        if fail_fit is not None and fail_fit():
            raise RuntimeError("simulated interruption")
        io.emit("model", io.read("training") + b"-model")

    def evaluate(io, _config):
        report = {"correct": io.read("model") == b"train-model" and io.read("holdout") == b"test"}
        io.emit("report", (json.dumps(report) + "\n").encode())

    return WorkflowRunner((
        StagePlugin("fixture.data.v1", {"source": Port("fixture.source.v1", external=True)}, {
            "training": Output("fixture.rows.v1", "training.bin", "training"),
            "holdout": Output("fixture.rows.v1", "holdout.bin", "evaluation"),
        }, no_config, data),
        StagePlugin("fixture.fit.v1", {"training": Port("fixture.rows.v1", purpose="training")}, {
            "model": Output("fixture.model.v1", "model.bin", "model_checkpoint"),
        }, no_config, fit),
        StagePlugin("fixture.evaluate.v1", {
            "model": Port("fixture.model.v1", purpose="model_checkpoint"),
            "holdout": Port("fixture.rows.v1", purpose="evaluation"),
        }, {"report": Output("json", "report.json", "evaluation")}, no_config, evaluate),
    ))


class ReleaseRegressionsTest(unittest.TestCase):
    def setUp(self):
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.recipe = self.root / "recipe.toml"
        self.recipe.write_text(_RECIPE)
        self.source = self.root / "source.txt"
        self.source.write_text("public fixture")
        self.runner = _runner()

    def run_fixture(self, name="run"):
        return self.runner.run(self.recipe, inputs={"source": self.source}, output=self.root / name)

    def test_malformed_binding_fails_before_output_allocation(self):
        recipe = self.recipe.read_text().replace('training = "data.training"', 'training = "missing.rows"')
        self.recipe.write_text(recipe)
        with self.assertRaisesRegex(WorkflowError, "unknown artifact"):
            self.run_fixture()
        self.assertFalse((self.root / "run").exists())

        self.recipe.write_text(_RECIPE)
        with self.assertRaisesRegex(WorkflowError, "Required external bindings"):
            self.runner.run(self.recipe, inputs={}, output=self.root / "missing-binding")
        self.assertFalse((self.root / "missing-binding").exists())

    def test_holdout_cannot_bind_to_training_port(self):
        self.recipe.write_text(_RECIPE.replace('training = "data.training"', 'training = "data.holdout"'))
        with self.assertRaisesRegex(WorkflowError, "rejects the kind or purpose"):
            self.run_fixture()
        self.assertFalse((self.root / "run").exists())

    def test_interrupted_run_remains_unsealed_and_retry_uses_fresh_directory(self):
        state = {"first": True}

        def fail_once():
            first = state["first"]
            state["first"] = False
            return first

        self.runner = _runner(fail_once)
        with self.assertRaisesRegex(WorkflowError, "simulated interruption"):
            self.run_fixture("attempt-1")
        self.assertFalse((self.root / "attempt-1/manifest.json").exists())
        self.assertFalse((self.root / "attempt-1/stages/fit/model.bin").exists())

        result = self.run_fixture("attempt-2")
        self.assertEqual(run_scorecards(result.manifest.parent), {"evaluate.report": {"correct": True}})
        self.assertFalse((self.root / "attempt-1/manifest.json").exists())

    def test_manifest_tampering_is_rejected_by_anchored_sdk_and_cli(self):
        result = self.run_fixture()
        approved = hashlib.sha256(result.manifest.read_bytes()).hexdigest()
        manifest = json.loads(result.manifest.read_bytes())
        manifest["environment"]["machine"] = "altered"
        result.manifest.write_text(json.dumps(manifest))

        with self.assertRaisesRegex(WorkflowError, "evidence verification failed"):
            inspect_run(result.manifest.parent, approved)

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        cli = subprocess.run(
            [sys.executable, "-m", "opendistil", "verify", "--run", str(result.manifest.parent),
             "--manifest-sha256", approved],
            cwd=_ROOT, env=env, text=True, capture_output=True,
        )
        self.assertNotEqual(cli.returncode, 0)
        self.assertIn("evidence verification failed", cli.stderr)

    def test_corrupt_artifact_fails_verification(self):
        result = self.run_fixture()
        approved = hashlib.sha256(result.manifest.read_bytes()).hexdigest()
        original = result.outputs["report"].read_bytes()
        result.outputs["report"].write_bytes(b"?" + original[1:])

        with self.assertRaisesRegex(WorkflowError, "evidence verification failed"):
            inspect_run(result.manifest.parent, approved)
        with self.assertRaisesRegex(WorkflowError, "evidence verification failed"):
            run_scorecards(result.manifest.parent, approved)

    def test_qwen_ci_receipt_excludes_content_and_token_ids(self):
        run = self.root / "qwen-fixture"
        report = run / "stages/eval/report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"metrics": {
            "total": 1,
            "guarded_exact": 1,
            "model_rows": True,
            "text_smoke": {
                "prompt": "PRIVATE_PROMPT_CANARY",
                "text": "PRIVATE_GENERATION_CANARY",
                "prompt_token_ids": [1234567],
            },
            "generated_token_ids": [7654321],
        }}))
        profile_paths = {}
        for backend in ("gguf", "onnx"):
            profile = run / f"stages/profile_{backend}/profile.json"
            profile.parent.mkdir(parents=True)
            profile.write_text(json.dumps({
                "artifact_bytes": 123,
                "context": 256,
                "budgets": {"artifact_pass": True, "peak_rss_pass": True,
                            "artifact_bytes": 1000, "peak_rss_bytes": 1000},
                "metrics": {
                    "peak_rss_bytes": 512,
                    "prompt_seed_token_ids": [1234567],
                    "generated_token_ids": [7654321],
                    "text_smoke": {"prompt": "PRIVATE_PROFILE_PROMPT_CANARY",
                                   "text": "PRIVATE_PROFILE_TEXT_CANARY"},
                    "arguments": ["PRIVATE_MODEL_PATH_CANARY"],
                },
            }))
            profile_paths[f"profile_{backend}.report"] = {
                "path": f"stages/profile_{backend}/profile.json", "purpose": "evaluation",
            }
        (run / "manifest.json").write_text(json.dumps({"artifacts": {
            "eval.report": {"path": "stages/eval/report.json", "purpose": "evaluation"},
            **profile_paths,
        }}))
        evidence = self.root / "ci-evidence"
        evidence.mkdir()
        process = subprocess.run(
            [sys.executable, "-I", str(_ROOT / "scripts/ci_receipt.py"),
             "--evidence", str(evidence), "--kind", "qwen-edge", "--run", str(run)],
            cwd=_ROOT, text=True, capture_output=True,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        receipt_text = (evidence / "receipt.json").read_text()
        run_receipt = json.loads(receipt_text)["runs"][0]
        metrics = run_receipt["reports"]["eval.report"]["metrics"]
        self.assertEqual(metrics, {"guarded_exact": 1, "total": 1})
        self.assertEqual(set(run_receipt["profiles"]), set(profile_paths))
        for name, profile in run_receipt["profiles"].items():
            self.assertEqual(profile["metrics"], {"peak_rss_bytes": 512})
            source = run / profile_paths[name]["path"]
            self.assertEqual(profile["report_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        for private_field in ("PRIVATE_PROMPT_CANARY", "PRIVATE_GENERATION_CANARY",
                              "PRIVATE_PROFILE_PROMPT_CANARY", "PRIVATE_PROFILE_TEXT_CANARY",
                              "PRIVATE_MODEL_PATH_CANARY", "prompt_seed_token_ids",
                              "prompt_token_ids", "generated_token_ids", "text_smoke"):
            self.assertNotIn(private_field, receipt_text)

        gguf = run / profile_paths["profile_gguf.report"]["path"]
        valid_profile = json.loads(gguf.read_text())
        for field in ("artifact_bytes", "context"):
            malformed = {**valid_profile, field: "PRIVATE_SCALAR_CANARY"}
            gguf.write_text(json.dumps(malformed))
            rejected_evidence = self.root / f"rejected-{field}"
            rejected_evidence.mkdir()
            rejected = subprocess.run(
                [sys.executable, "-I", str(_ROOT / "scripts/ci_receipt.py"),
                 "--evidence", str(rejected_evidence), "--kind", "qwen-edge", "--run", str(run)],
                cwd=_ROOT, text=True, capture_output=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertNotIn("PRIVATE_SCALAR_CANARY", rejected.stdout + rejected.stderr)
            self.assertFalse((rejected_evidence / "receipt.json").exists())
        gguf.write_text(json.dumps(valid_profile))


if __name__ == "__main__":
    unittest.main()
