"""File-backed artifacts use the same immutable workflow evidence as byte outputs."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opendistil.sdk import Output, Port, StagePlugin, WorkflowError, WorkflowRunner
from opendistil.platform.workflow import no_config


_RECIPE = """
version = 1
name = "large_file"
[inputs]
[[stages]]
id = "export"
plugin = "fixture.write.v1"
[stages.inputs]
[stages.config]
[[stages]]
id = "profile"
plugin = "fixture.inspect.v1"
[stages.inputs]
model = "export.model"
[stages.config]
[outputs]
report = "profile.report"
"""


class WorkflowFilesTest(unittest.TestCase):
    def run_recipe(self, root, writer, inspect):
        recipe = root / "recipe.toml"
        recipe.write_text(_RECIPE)
        runner = WorkflowRunner((
            StagePlugin("fixture.write.v1", {}, {"model": Output("fixture.weights.v1", "model.bin", "runtime_payload")},
                        no_config, writer),
            StagePlugin("fixture.inspect.v1", {"model": Port("fixture.weights.v1", purpose="runtime_payload")},
                        {"report": Output("json", "report.json", "evidence")}, no_config, inspect),
        ))
        return runner.run(recipe, inputs={}, output=root / "candidate")

    def test_streamed_files_bind_size_digest_and_lineage(self):
        payload = b"weight" * 500_000

        def writer(io, _config):
            with io.file_outputs("model") as paths:
                paths["model"].write_bytes(payload)

        def inspect(io, _config):
            self.assertEqual(io.input_file("model").stat().st_size, len(payload))
            io.emit("report", b"{}")

        with TemporaryDirectory() as temp:
            result = self.run_recipe(Path(temp), writer, inspect)
            records = json.loads(result.manifest.read_text())["artifacts"]
            self.assertEqual(records["export.model"]["bytes"], len(payload))
            self.assertEqual(records["export.model"]["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertIn("export.model", records["profile.report"]["parents"])

    def test_forbids_unsealed_extra_payload(self):
        def writer(io, _config):
            with io.file_outputs("model") as paths:
                paths["model"].write_bytes(b"payload")
                paths["model"].with_name("accidental-sidecar").write_bytes(b"untracked")

        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(WorkflowError, "exactly the declared regular files"):
                self.run_recipe(root, writer, lambda *_: self.fail("Profile must not run"))
            self.assertFalse((root / "candidate/manifest.json").exists())
