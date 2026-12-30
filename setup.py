"""Copy source-of-truth release inputs into the installed package."""

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithResources(build_py):
    def run(self):
        super().run()
        resources = Path(self.build_lib, "opendistil", "_release")
        for source in (
            "pyproject.toml",
            "uv.lock",
            "recipes/generate_kd.toml",
            "recipes/search_kd.toml",
            "recipes/optdigits_workflow_supervised.toml",
            "recipes/optdigits_workflow_kd.toml",
        ):
            target = resources / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


setup(cmdclass={"build_py": BuildWithResources})
