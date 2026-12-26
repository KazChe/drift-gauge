"""Shared fixtures: captured span dumps for replay tests.

The JSON files in tests/data/ are produced by the milestone 1 example:
    uv run python examples/milestone1_scripted_agent.py both
Replaying them here needs neither pydantic-ai nor a live tracer.
"""

import json
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).parent / "data"


def load_spans(name: str) -> list[dict]:
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(
            f"{path} missing; generate with "
            "`uv run python examples/milestone1_scripted_agent.py both`"
        )
    return json.loads(path.read_text())


@pytest.fixture
def good_run_spans() -> list[dict]:
    return load_spans("good_run_spans.json")


@pytest.fixture
def loop_run_spans() -> list[dict]:
    return load_spans("loop_run_spans.json")
