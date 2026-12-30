"""Optional historical regression inputs contain local documents and model responses."""

import json
from pathlib import Path

import pytest


def load_replay(path: Path):
    if not path.is_file():
        pytest.skip(f"Local replay unavailable: {path.name}", allow_module_level=True)
    return json.loads(path.read_text())
