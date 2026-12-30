"""Shared pytest fixtures for second-mind-mcp (100% synthetic data only)."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def fixtures_archive() -> Path:
    return Path(__file__).parent / "fixtures" / "raw-archive"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Ensure tests never read or write the developer's live ~/.second-mind."""
    monkeypatch.setenv("SECOND_MIND_HOME", str(tmp_path / "sm-home"))
    monkeypatch.delenv("SECOND_MIND_DB", raising=False)
    monkeypatch.delenv("SECOND_MIND_ARCHIVE", raising=False)
    monkeypatch.delenv("SECOND_MIND_INBOX", raising=False)
    monkeypatch.delenv("SECOND_MIND_DIGEST_DIR", raising=False)
    monkeypatch.delenv("SM_TELEMETRY_LOG", raising=False)
    monkeypatch.delenv("SM_REFRESH_STATE_DIR", raising=False)
    return tmp_path / "sm-home"
