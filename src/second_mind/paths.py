"""Cross-platform path configuration for Second Mind.

Every storage and provider root defaults to standard user-home locations and
can be overridden via environment variables or CLI flags. Works identically on
macOS, Linux, and Windows with no hardcoded machine paths.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

ENV_HOME = "SECOND_MIND_HOME"
ENV_DB = "SECOND_MIND_DB"
ENV_ARCHIVE = "SECOND_MIND_ARCHIVE"
ENV_INBOX = "SECOND_MIND_INBOX"
ENV_DIGEST_DIR = "SECOND_MIND_DIGEST_DIR"
ENV_LOGS_DIR = "SECOND_MIND_LOGS_DIR"
ENV_TELEMETRY_LOG = "SM_TELEMETRY_LOG"
ENV_DISTILL_CWD = "SECOND_MIND_DISTILL_CWD"
ENV_CLAUDE_ROOT = "SECOND_MIND_CLAUDE_ROOT"
ENV_CODEX_ROOT = "SECOND_MIND_CODEX_ROOT"
ENV_KIMI_ROOT = "SECOND_MIND_KIMI_ROOT"
ENV_HOST_LABEL = "SECOND_MIND_HOST"


def home_dir(override: str | Path | None = None) -> Path:
    """Base Second Mind data directory (default: ``~/.second-mind``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_HOME)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".second-mind"


def db_path(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """SQLite database path (default: ``<home>/second-mind.db``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_DB)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / "second-mind.db"


def archive_dir(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """Archived transcript snapshot root (default: ``<home>/raw-archive``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_ARCHIVE)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / "raw-archive"


def inbox_dir(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """Capture note inbox directory (default: ``<home>/inbox``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_INBOX)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / "inbox"


def digest_dir(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """Rendered markdown digest directory (default: ``<home>/digest``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_DIGEST_DIR)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / "digest"


def logs_dir(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """Logs and operational telemetry directory (default: ``<home>/logs``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_LOGS_DIR)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / "logs"


def telemetry_log_path(
    override: str | Path | None = None, *, home: str | Path | None = None
) -> Path:
    """Recall telemetry JSONL log path."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_TELEMETRY_LOG)
    if env:
        return Path(env).expanduser()
    return logs_dir(home=home) / "recall-telemetry.jsonl"


def distill_cwd(override: str | Path | None = None, *, home: str | Path | None = None) -> Path:
    """Isolated working directory for distiller subprocess calls."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_DISTILL_CWD)
    if env:
        return Path(env).expanduser()
    return home_dir(home) / ".distill-cwd"


def claude_root(override: str | Path | None = None) -> Path:
    """Live Claude Code projects directory (default: ``~/.claude/projects``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_CLAUDE_ROOT)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".claude" / "projects"


def codex_root(override: str | Path | None = None) -> Path:
    """Live Codex CLI sessions directory (default: ``~/.codex/sessions``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_CODEX_ROOT)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".codex" / "sessions"


def kimi_root(override: str | Path | None = None) -> Path:
    """Live Kimi Code CLI sessions directory (default: ``~/.kimi/sessions``)."""
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get(ENV_KIMI_ROOT)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".kimi" / "sessions"


def host_label(override: str | None = None) -> str:
    """Safe directory label for the local machine in ``raw-archive/<host>/``."""
    raw = override or os.environ.get(ENV_HOST_LABEL) or socket.gethostname() or "local"
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in raw.strip().lower())
    return cleaned.strip(".-") or "local"
