"""Shared fixtures for script tests."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_real_agent_ledger(monkeypatch):
    """A developer's real ledger must never receive rows from a test run."""
    monkeypatch.delenv("MLTK_LEDGER_DIR", raising=False)
