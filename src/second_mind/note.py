"""In-session capture CLI (``sm-note``).

Redacts the note with ``second_mind.redact``, appends one JSONL line to
``<inbox>/<provider>/<session>.jsonl``, and (unless ``--inbox-only`` is given)
immediately drains it into the SQLite database through the deterministic
resolver so the MCP server can query it right away with zero LLM calls.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import paths, redact

NOTE_KINDS = ("decision", "open_loop", "fact", "preference", "in_flight", "done")
PROVIDERS = ("claude", "codex", "kimi")
MAX_TEXT_CHARS = 600

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sanitize_session(value: str) -> str:
    """Reduce a session identifier to a safe filename segment (max 128 chars)."""
    return _UNSAFE.sub("-", value or "").lstrip(".-")[:128]


def default_session(provider: str, now: datetime) -> str:
    return f"unknown-{provider}-{now.strftime('%Y%m%d')}"


def _redacted(text: str | None) -> str | None:
    if text is None:
        return None
    return redact.redact(text)[0]


def build_line(
    kind: str,
    text: str,
    provider: str,
    session_id: str,
    cwd: str | None,
    entities: list[str],
    expires_on: str | None,
    closes: str | None,
    now: datetime,
) -> dict:
    return {
        "v": 1,
        "ts": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "provider": provider,
        "session_id": session_id,
        "cwd": cwd,
        "kind": kind,
        "text": _redacted(text),
        "entities": [_redacted(e) for e in entities],
        "expires_on": expires_on,
        "closes": _redacted(closes),
    }


def validate(kind: str, text: str, provider: str, expires_on: str | None) -> str | None:
    if kind not in NOTE_KINDS:
        return f"unknown --kind {kind!r}; expected one of {', '.join(NOTE_KINDS)}"
    if provider not in PROVIDERS:
        return f"unknown --provider {provider!r}; expected one of {', '.join(PROVIDERS)}"
    if not text or not text.strip():
        return "--text is empty"
    if len(text) > MAX_TEXT_CHARS:
        return f"--text is {len(text)} characters; the limit is {MAX_TEXT_CHARS}"
    if expires_on is not None and not _DATE.match(expires_on):
        return f"--expires-on {expires_on!r} is not YYYY-MM-DD"
    return None


def write_note(
    inbox_root: str | Path,
    kind: str,
    text: str,
    provider: str = "claude",
    session: str | None = None,
    cwd: str | None = None,
    entities: list[str] | None = None,
    expires_on: str | None = None,
    closes: str | None = None,
    now: datetime | None = None,
) -> Path:
    """Validate, redact, and append one capture note to the inbox."""
    now = now or datetime.now(timezone.utc)
    err = validate(kind, text, provider, expires_on)
    if err:
        raise ValueError(err)
    sid = sanitize_session(session) if session else default_session(provider, now)
    if not sid:
        raise ValueError(f"--session {session!r} has no usable characters")
    line = build_line(
        kind,
        text.strip(),
        provider,
        sid,
        cwd,
        entities or [],
        expires_on,
        closes,
        now,
    )
    folder = Path(inbox_root) / provider
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}.jsonl"
    payload = (json.dumps(line, ensure_ascii=True) + "\n").encode("utf-8")
    with open(path, "ab") as handle:
        handle.write(payload)
    return path


def _split_entities(raw: str | None) -> list[str]:
    return [e.strip() for e in (raw or "").split(",") if e.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sm-note",
        description="Capture a redacted decision, open loop, fact, preference, or in-flight note.",
    )
    ap.add_argument("--kind", required=True, choices=NOTE_KINDS)
    ap.add_argument("--text", required=True)
    ap.add_argument("--session", default=None)
    ap.add_argument("--provider", default="claude", choices=PROVIDERS)
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--entities", default=None, help="Comma-separated entity names")
    ap.add_argument("--expires-on", default=None, help="Expiry date (YYYY-MM-DD)")
    ap.add_argument("--closes", default=None, help="Optional loop text closed by this note")
    ap.add_argument(
        "--db",
        default=None,
        help="SQLite database path (default: $SECOND_MIND_HOME/second-mind.db)",
    )
    ap.add_argument(
        "--inbox",
        default=None,
        help="Inbox directory override (defaults to sibling inbox when --db is set, else $SECOND_MIND_HOME/inbox)",
    )
    ap.add_argument(
        "--inbox-only",
        action="store_true",
        help="Only append to the JSONL inbox without immediately draining into SQLite",
    )
    ap.add_argument(
        "--no-digest",
        action="store_true",
        help="Skip rebuilding markdown digests after draining",
    )
    args = ap.parse_args(argv)

    db = paths.db_path(args.db)
    if args.inbox is not None:
        inbox = Path(args.inbox).expanduser()
    elif os.environ.get(paths.ENV_INBOX):
        inbox = paths.inbox_dir()
    elif args.db is not None:
        inbox = db.parent / "inbox"
    else:
        inbox = paths.inbox_dir()

    try:
        path = write_note(
            inbox,
            args.kind,
            args.text,
            args.provider,
            args.session,
            args.cwd if args.cwd is not None else os.getcwd(),
            _split_entities(args.entities),
            args.expires_on,
            args.closes,
        )
    except ValueError as exc:
        print(f"sm-note: rejected: {exc}", file=sys.stderr)
        return 2

    rel = path.relative_to(inbox).as_posix()
    if args.inbox_only:
        print(f"sm-note: {args.kind} queued in {rel}")
        return 0

    from . import drain as drain_mod

    digest_out = None if args.no_digest else (db.parent / "digest")
    result = drain_mod.drain(
        db,
        inbox,
        digest_out=digest_out,
        rebuild_digest=not args.no_digest,
    )
    if not result["ok"]:
        print(f"sm-note: drain error: {'; '.join(result['errors'])}", file=sys.stderr)
        return 1
    print(f"sm-note: {args.kind} stored in {db} (inbox: {rel})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
