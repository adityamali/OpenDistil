"""Assign stable CI markers to tests by their owned suite directory."""

from pathlib import Path

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        suite = Path(str(item.path)).parent.name
        if suite in {"unit", "contracts", "qa"}:
            item.add_marker(pytest.mark.contract if suite == "contracts" else getattr(pytest.mark, suite))
