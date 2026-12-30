"""Snapshot archival and incremental, rewrite-safe transcript ingester.

Copies coding-agent transcripts from live provider directories (Claude Code,
Codex CLI, Kimi Code CLI) into a local archive before CLI retention policies
delete them, then incrementally ingests appended bytes into SQLite + FTS5 with
secret/PII redaction, blob capping, self-ingestion guards, and per-file line
reconciliation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import paths, redact, schema
from .parser import UnknownShape, kimi_iso, parse_provider_line, provider_for

BLOB_CAP_BYTES = 10 * 1024
BLOB_KEEP = 4 * 1024
COMPLETE_AFTER_SECONDS = 6 * 60 * 60

_SURROGATE = re.compile("[\ud800-\udfff]")
_SKIP_FILES = {"journal.jsonl"}

DISTILLER_PROMPT_MARKER = "You are a memory distiller for a personal knowledge base."
SELF_PROMPT_MARKERS = (DISTILLER_PROMPT_MARKER,)
_PEEK_BYTES_BY_PROVIDER = {
    "claude": 8 * 1024,
    "codex": 256 * 1024,
    "kimi": 256 * 1024,
}
_OPENING_PROMPT = re.compile(
    rb'"(?:content|text|message)"\s*:\s*"(?:'
    + b"|".join(re.escape(m.encode("utf-8")) for m in SELF_PROMPT_MARKERS)
    + rb")"
)


def strip_surrogates(text: str) -> str:
    """Replace lone UTF-16 surrogates so SQLite UTF-8 storage never fails."""
    return _SURROGATE.sub("\ufffd", text) if text else text


def sanitize_cwd(cwd: str) -> str:
    """Encode a working directory path into Claude Code's project-dir slug."""
    return re.sub(r"[^A-Za-z0-9]", "-", cwd)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _skip_project_dirs() -> set[str]:
    dcwd = str(paths.distill_cwd().resolve())
    return {sanitize_cwd(dcwd)}


def _is_distill_project_dir(name: str, skip_dirs: set[str]) -> bool:
    return name in skip_dirs or name.endswith("--distill-cwd") or name.endswith("-distill-cwd")


def cap_blob(text: str, kind: str, provider: str = "claude") -> tuple[str, int, str | None]:
    """Cap oversized tool-result blobs (and Kimi tool_use) to head+tail+sha256."""
    if kind != "tool_result" and not (provider == "kimi" and kind == "tool_use"):
        return text, 0, None
    raw = text.encode("utf-8", "surrogatepass")
    if len(raw) <= BLOB_CAP_BYTES:
        return text, 0, None
    sha = hashlib.sha256(raw).hexdigest()
    head = raw[:BLOB_KEEP].decode("utf-8", "ignore")
    tail = raw[-BLOB_KEEP:].decode("utf-8", "ignore")
    capped = f"{head}\n...[{len(raw)} bytes truncated, sha256={sha}]...\n{tail}"
    return capped, 1, sha


def is_distiller_transcript(path: str | Path, provider: str = "claude") -> bool:
    """True when a transcript opens with Second Mind's own distiller prompt."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(_PEEK_BYTES_BY_PROVIDER.get(provider, 8 * 1024))
    except OSError:
        return False
    return _OPENING_PROMPT.search(head) is not None


def _copy_if_newer(src: Path, dst: Path) -> bool:
    """Copy ``src`` to ``dst`` if missing or changed in size/mtime."""
    st = src.stat()
    if dst.is_file():
        dst_st = dst.stat()
        if dst_st.st_size == st.st_size and abs(dst_st.st_mtime - st.st_mtime) < 0.01:
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def snapshot_providers(
    archive_root: str | Path,
    *,
    claude_dir: str | Path | None = None,
    codex_dir: str | Path | None = None,
    kimi_dir: str | Path | None = None,
    host: str | None = None,
) -> dict:
    """Copy live transcripts from configured provider directories into the archive.

    Never mutates or deletes files in the live provider directories. Missing
    provider directories are reported as skipped.
    """
    archive = Path(archive_root)
    host_dir = archive / paths.host_label(host)
    skip_dirs = _skip_project_dirs()
    summary: dict[str, dict] = {}

    # Claude Code: ~/.claude/projects/<project_dir>/*.jsonl
    c_src = Path(claude_dir).expanduser() if claude_dir is not None else paths.claude_root()
    if c_src.is_dir():
        copied = 0
        for dirpath, _dirs, files in os.walk(c_src):
            rel_dir = Path(dirpath).relative_to(c_src)
            if rel_dir.parts and _is_distill_project_dir(rel_dir.parts[0], skip_dirs):
                continue
            for name in files:
                if not name.endswith(".jsonl") or name in _SKIP_FILES:
                    continue
                src_file = Path(dirpath) / name
                dst_file = host_dir / rel_dir / name
                if _copy_if_newer(src_file, dst_file):
                    copied += 1
        summary["claude"] = {"status": "synced", "source": str(c_src), "copied": copied}
    else:
        summary["claude"] = {"status": "skipped", "source": str(c_src), "copied": 0}

    # Codex CLI: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl + optional session_index.jsonl
    x_src = Path(codex_dir).expanduser() if codex_dir is not None else paths.codex_root()
    if x_src.is_dir():
        copied = 0
        codex_dst = host_dir / "codex"
        idx_src = x_src.parent / "session_index.jsonl"
        if idx_src.is_file() and _copy_if_newer(idx_src, codex_dst / "session_index.jsonl"):
            copied += 1
        for dirpath, _dirs, files in os.walk(x_src):
            rel_dir = Path(dirpath).relative_to(x_src)
            for name in files:
                if name.endswith(".jsonl") and name.startswith("rollout-"):
                    src_file = Path(dirpath) / name
                    dst_file = codex_dst / "sessions" / rel_dir / name
                    if _copy_if_newer(src_file, dst_file):
                        copied += 1
        summary["codex"] = {"status": "synced", "source": str(x_src), "copied": copied}
    else:
        summary["codex"] = {"status": "skipped", "source": str(x_src), "copied": 0}

    # Kimi Code CLI: ~/.kimi/sessions/wd_*/session_*/agents/*/wire.jsonl + session_index.jsonl
    k_src = Path(kimi_dir).expanduser() if kimi_dir is not None else paths.kimi_root()
    if k_src.is_dir():
        copied = 0
        kimi_dst = host_dir / "kimi"
        idx_src = k_src.parent / "session_index.jsonl"
        if idx_src.is_file() and _copy_if_newer(idx_src, kimi_dst / "session_index.jsonl"):
            copied += 1
        for dirpath, _dirs, files in os.walk(k_src):
            rel_dir = Path(dirpath).relative_to(k_src)
            for name in files:
                if name == "wire.jsonl":
                    src_file = Path(dirpath) / name
                    dst_file = kimi_dst / "sessions" / rel_dir / name
                    if _copy_if_newer(src_file, dst_file):
                        copied += 1
        summary["kimi"] = {"status": "synced", "source": str(k_src), "copied": copied}
    else:
        summary["kimi"] = {"status": "skipped", "source": str(k_src), "copied": 0}

    return summary


def assert_no_self_ingestion(cur) -> None:
    """Verify neither the distiller working dir nor distiller prompt entered the DB."""
    skip_dirs = _skip_project_dirs()
    cwd_hits: list[str] = []
    for sid, project_dir in cur.execute("SELECT id, project_dir FROM sessions"):
        if _is_distill_project_dir(project_dir, skip_dirs):
            cwd_hits.append(sid)

    anchor_hits: list[str] = []
    for marker in SELF_PROMPT_MARKERS:
        anchor_hits.extend(
            r[0]
            for r in cur.execute(
                "SELECT session_id FROM messages m "
                "WHERE m.id = (SELECT MIN(id) FROM messages WHERE session_id=m.session_id "
                "AND role='user' AND kind='message') "
                "AND SUBSTR(m.text, 1, ?) = ?",
                (len(marker), marker),
            )
        )
    if cwd_hits or anchor_hits:
        raise RuntimeError(
            "Self-ingestion invariant violated: distiller transcripts entered the database. "
            f"distill-cwd sessions: {cwd_hits or 'none'}; "
            f"prompt-anchored sessions: {anchor_hits or 'none'}."
        )


def _head_record(path: str, wanted: str, max_lines: int = 50) -> dict | None:
    try:
        with open(path, "rb") as handle:
            for i, raw in enumerate(handle):
                if i >= max_lines or not raw.endswith(b"\n"):
                    break
                try:
                    obj = json.loads(raw.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("type") == wanted:
                    return obj
    except OSError:
        return None
    return None


def _load_kimi_index(kimi_root: str) -> dict[str, str]:
    index: dict[str, str] = {}
    try:
        with open(
            os.path.join(kimi_root, "session_index.jsonl"),
            encoding="utf-8",
            errors="replace",
        ) as handle:
            for raw in handle:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(obj, dict)
                    and isinstance(obj.get("sessionId"), str)
                    and isinstance(obj.get("workDir"), str)
                ):
                    index[obj["sessionId"]] = obj["workDir"]
    except OSError:
        pass
    return index


class Transcript(tuple):
    """3-tuple ``(abs_path, project_dir, rel_path)`` carrying provider metadata."""

    def __new__(
        cls,
        abs_path,
        project_dir,
        rel_path,
        provider="claude",
        session_id=None,
        parent_session_id=None,
        cwd=None,
        started_at=None,
    ):
        t = super().__new__(cls, (abs_path, project_dir, rel_path))
        t.abs_path, t.project_dir, t.rel_path = abs_path, project_dir, rel_path
        t.provider = provider
        t.session_id = session_id or rel_path
        t.parent_session_id = parent_session_id
        t.cwd = cwd
        t.started_at = started_at
        return t


def _codex_transcript(abs_path: str, rel_path: str) -> Transcript:
    meta = _head_record(abs_path, "session_meta")
    payload = meta.get("payload") if isinstance(meta, dict) else None
    if not isinstance(payload, dict):
        payload = {}
    sid = payload.get("id") if isinstance(payload.get("id"), str) else None
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else None
    parent = None
    if payload.get("thread_source") == "subagent" and isinstance(
        payload.get("parent_thread_id"), str
    ):
        parent = payload["parent_thread_id"]
    started = payload.get("timestamp") if isinstance(payload.get("timestamp"), str) else None
    project_dir = sanitize_cwd(cwd) if cwd else "codex"
    return Transcript(abs_path, project_dir, rel_path, "codex", sid, parent, cwd, started)


def _kimi_wd_segment(rel_path: str) -> str | None:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if len(parts) == 8 and parts[3].startswith("wd_"):
        return parts[3]
    return None


def _kimi_transcript(
    abs_path: str, rel_path: str, parts: list[str], index: dict[str, str]
) -> Transcript:
    wd, session_dir, agent = parts[3], parts[4], parts[6]
    uuid = session_dir[len("session_") :]
    main_id = session_dir
    if agent == "main":
        sid, parent = main_id, None
    else:
        sid, parent = f"{uuid}--{agent}", main_id
    cwd = index.get(session_dir) or wd
    meta = _head_record(abs_path, "metadata")
    started = kimi_iso(meta.get("created_at")) if isinstance(meta, dict) else None
    return Transcript(abs_path, sanitize_cwd(cwd), rel_path, "kimi", sid, parent, cwd, started)


def iter_transcripts(root: str | Path):
    """Yield a ``Transcript`` for every supported transcript under ``root``."""
    root_str = str(root)
    if not os.path.isdir(root_str):
        return
    skip_dirs = _skip_project_dirs()
    kimi_indexes: dict[str, dict[str, str]] = {}
    for dirpath, _dirs, files in os.walk(root_str):
        dir_name = os.path.basename(dirpath)
        for name in sorted(files):
            if not name.endswith(".jsonl") or name in _SKIP_FILES:
                continue
            abs_path = os.path.join(dirpath, name)
            rel_path = os.path.relpath(abs_path, root_str).replace("\\", "/")
            provider = provider_for(rel_path)
            parts = [p for p in rel_path.split("/") if p]
            if provider == "claude":
                if _is_distill_project_dir(dir_name, skip_dirs):
                    continue
                t = Transcript(abs_path, dir_name, rel_path)
            elif provider == "codex":
                if not (len(parts) >= 4 and parts[2] == "sessions" and name.startswith("rollout-")):
                    continue
                t = _codex_transcript(abs_path, rel_path)
            else:
                if not (
                    len(parts) == 8
                    and parts[2] == "sessions"
                    and parts[3].startswith("wd_")
                    and parts[4].startswith("session_")
                    and parts[5] == "agents"
                    and name == "wire.jsonl"
                ):
                    continue
                kimi_root = os.path.join(root_str, parts[0], "kimi")
                if kimi_root not in kimi_indexes:
                    kimi_indexes[kimi_root] = _load_kimi_index(kimi_root)
                t = _kimi_transcript(abs_path, rel_path, parts, kimi_indexes[kimi_root])
            if _is_distill_project_dir(t.project_dir, skip_dirs):
                continue
            if is_distiller_transcript(abs_path, provider):
                continue
            yield t


def read_new_lines(path: str | Path, offset: int) -> tuple[list[str], int]:
    """Read complete newline-terminated lines from ``offset``; hold back partials."""
    with open(path, "rb") as handle:
        handle.seek(offset)
        chunk = handle.read()
    if not chunk:
        return [], offset
    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return [], offset
    complete = chunk[: last_nl + 1]
    new_offset = offset + len(complete)
    lines = [ln for ln in complete.decode("utf-8", "replace").split("\n") if ln.strip()]
    return lines, new_offset


def _rewritten_at_read(path: str, offset: int) -> bool:
    if offset <= 0:
        return False
    if os.path.getsize(path) < offset:
        return True
    with open(path, "rb") as handle:
        handle.seek(offset - 1)
        return handle.read(1) != b"\n"


def _remedy(cur, session_id: str, rel_path: str) -> int:
    cur.execute(
        "INSERT INTO messages_fts(messages_fts, rowid, text) "
        "SELECT 'delete', m.id, m.text FROM messages m WHERE m.session_id=? "
        "AND m.kind NOT IN ('meta','unknown')",
        (session_id,),
    )
    cur.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    cur.execute("UPDATE ingest_cursor SET byte_offset=0 WHERE path=?", (rel_path,))
    return cur.execute(
        "UPDATE sessions SET distilled_at=NULL WHERE id=? AND distilled_at IS NOT NULL",
        (session_id,),
    ).rowcount


def _count_nonempty_lines(path: str) -> int:
    count = 0
    with open(path, "rb") as handle:
        for ln in handle:
            if ln.endswith(b"\n") and ln.strip():
                count += 1
    return count


def ingest(db_path: str | Path, root: str | Path) -> dict:
    """Incrementally ingest archived transcripts under ``root`` into ``db_path``."""
    conn = schema.connect(db_path)
    schema.create_schema(conn)

    started = _now()
    cur = conn.cursor()
    cur.execute("INSERT INTO run_log(started) VALUES(?)", (started,))
    run_id = cur.lastrowid

    files_read = 0
    new_lines = 0
    requeued_sessions = 0
    errors: list[str] = []
    redaction_counts: dict[str, int] = {}
    now_ts = datetime.now(timezone.utc).timestamp()

    def _redact(text: str) -> str:
        red, rc = redact.redact(text)
        for k, v in rc.items():
            redaction_counts[k] = redaction_counts.get(k, 0) + v
        return strip_surrogates(red)

    remedied: set[str] = set()
    rewritten_files: list[str] = []

    def _repair_kimi_fallback_cwd(t: Transcript) -> None:
        if t.provider != "kimi" or not t.cwd:
            return
        wd = _kimi_wd_segment(t.rel_path)
        if wd is None or t.cwd == wd:
            return
        cur.execute(
            "UPDATE sessions SET cwd=?, project_dir=? WHERE id=? AND path=? AND cwd=?",
            (t.cwd, t.project_dir, t.session_id, t.rel_path, wd),
        )

    def _ingest_file(t: Transcript, force_remedy: bool = False) -> None:
        nonlocal files_read, new_lines, requeued_sessions
        abs_path, project_dir, rel_path = t
        session_id = t.session_id
        clash = cur.execute(
            "SELECT path FROM sessions WHERE id=? AND path<>?", (session_id, rel_path)
        ).fetchone()
        if clash:
            errors.append(
                f"{rel_path}: session id {session_id} already ingested from {clash[0]}; skipped"
            )
            return
        row = cur.execute(
            "SELECT byte_offset FROM ingest_cursor WHERE path=?", (rel_path,)
        ).fetchone()
        offset = row[0] if row else 0
        _repair_kimi_fallback_cwd(t)
        remedy_now = rel_path not in remedied and (
            force_remedy or _rewritten_at_read(abs_path, offset)
        )
        if remedy_now:
            remedied.add(rel_path)
            rewritten_files.append(rel_path)
            requeued_sessions += _remedy(cur, session_id, rel_path)
            offset = 0
        lines, new_offset = read_new_lines(abs_path, offset)
        if not lines and new_offset == offset and not remedy_now:
            return
        files_read += 1

        cur.execute(
            "INSERT INTO sessions(id, project_dir, path, provider, parent_session_id) "
            "VALUES(?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET project_dir=excluded.project_dir, "
            "path=excluded.path, provider=excluded.provider, "
            "parent_session_id=excluded.parent_session_id",
            (session_id, project_dir, rel_path, t.provider, t.parent_session_id),
        )
        if t.cwd:
            cur.execute(
                "UPDATE sessions SET cwd=COALESCE(cwd, ?) WHERE id=?",
                (t.cwd, session_id),
            )
        session_gained_real = False

        for raw in lines:
            new_lines += 1
            try:
                rec = parse_provider_line(raw, t.provider)
                text, truncated, sha = cap_blob(_redact(rec.text), rec.kind, t.provider)
                row_kind = rec.kind
                mid = cur.execute(
                    "INSERT INTO messages(session_id, uuid, ts, role, kind, text, "
                    "tool_name, truncated, blob_sha256) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        session_id,
                        rec.uuid,
                        rec.ts,
                        rec.role,
                        rec.kind,
                        text,
                        rec.tool_name,
                        truncated,
                        sha,
                    ),
                ).lastrowid
                if rec.cwd:
                    cur.execute(
                        "UPDATE sessions SET cwd=COALESCE(cwd, ?) WHERE id=?",
                        (rec.cwd, session_id),
                    )
            except UnknownShape as exc:
                errors.append(f"{rel_path}: {exc}")
                row_kind = "unknown"
                mid = cur.execute(
                    "INSERT INTO messages(session_id, uuid, ts, role, kind, text) "
                    "VALUES(?,?,?,?,?,?)",
                    (session_id, None, None, None, "unknown", _redact(raw[:2000])),
                ).lastrowid

            if row_kind not in ("meta", "unknown"):
                session_gained_real = True
                stored_text = cur.execute("SELECT text FROM messages WHERE id=?", (mid,)).fetchone()[
                    0
                ]
                cur.execute("INSERT INTO messages_fts(rowid, text) VALUES(?, ?)", (mid, stored_text))

        cur.execute(
            "INSERT INTO ingest_cursor(path, byte_offset, mtime) VALUES(?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET byte_offset=excluded.byte_offset, "
            "mtime=excluded.mtime",
            (rel_path, new_offset, str(os.path.getmtime(abs_path))),
        )
        cur.execute(
            "UPDATE sessions SET started_at=COALESCE(?, (SELECT MIN(ts) FROM messages "
            "WHERE session_id=? AND ts IS NOT NULL)), ended_at=(SELECT MAX(ts) "
            "FROM messages WHERE session_id=? AND ts IS NOT NULL) WHERE id=?",
            (t.started_at, session_id, session_id, session_id),
        )
        if session_gained_real:
            requeued_sessions += cur.execute(
                "UPDATE sessions SET distilled_at=NULL WHERE id=? AND distilled_at IS NOT NULL",
                (session_id,),
            ).rowcount

    for transcript in iter_transcripts(root):
        _ingest_file(transcript)

    reconcile_failures: list[str] = []

    def _owned_rows(t: Transcript) -> tuple[bool, int]:
        owned = (
            cur.execute(
                "SELECT 1 FROM sessions WHERE id=? AND path=?",
                (t.session_id, t.rel_path),
            ).fetchone()
            is not None
        )
        if not owned:
            return False, 0
        count = cur.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?",
            (t.session_id,),
        ).fetchone()[0]
        return True, count

    for transcript in iter_transcripts(root):
        abs_path, _project_dir, rel_path = transcript
        if now_ts - os.path.getmtime(abs_path) < COMPLETE_AFTER_SECONDS:
            continue
        src = _count_nonempty_lines(abs_path)
        owned, rows = _owned_rows(transcript)
        if src != rows and owned and rel_path not in remedied:
            _ingest_file(transcript, force_remedy=True)
            src = _count_nonempty_lines(abs_path)
            owned, rows = _owned_rows(transcript)
        if src != rows:
            reconcile_failures.append(f"{rel_path}: src={src} rows={rows}")

    all_errors = errors + [f"RECONCILE {m}" for m in reconcile_failures]
    cur.execute(
        "UPDATE run_log SET finished=?, files_read=?, lines=?, errors=? WHERE run_id=?",
        (_now(), files_read, new_lines, json.dumps(all_errors) if all_errors else None, run_id),
    )
    conn.commit()
    assert_no_self_ingestion(cur)
    conn.close()

    return {
        "run_id": run_id,
        "files_read": files_read,
        "new_lines": new_lines,
        "requeued_sessions": requeued_sessions,
        "errors": len(errors),
        "redaction": redaction_counts,
        "reconcile_ok": not reconcile_failures,
        "reconcile_failures": reconcile_failures,
        "rewritten_files": rewritten_files,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="second-mind-ingest",
        description="Archive and incrementally ingest coding assistant transcripts into SQLite.",
    )
    ap.add_argument(
        "--root",
        default=None,
        help="Archive root directory (default: $SECOND_MIND_HOME/raw-archive)",
    )
    ap.add_argument(
        "--db",
        default=None,
        help="SQLite database path (default: $SECOND_MIND_HOME/second-mind.db)",
    )
    ap.add_argument(
        "--sync",
        action="store_true",
        help="Copy live transcripts from Claude Code, Codex CLI, and Kimi Code CLI into --root before ingesting.",
    )
    ap.add_argument("--claude-root", default=None, help="Override ~/.claude/projects")
    ap.add_argument("--codex-root", default=None, help="Override ~/.codex/sessions")
    ap.add_argument("--kimi-root", default=None, help="Override ~/.kimi/sessions")
    ap.add_argument("--host", default=None, help="Host folder label inside --root")
    args = ap.parse_args(argv)

    root = paths.archive_dir(args.root)
    db = paths.db_path(args.db)

    sync_summary = None
    if args.sync:
        sync_summary = snapshot_providers(
            root,
            claude_dir=args.claude_root,
            codex_dir=args.codex_root,
            kimi_dir=args.kimi_root,
            host=args.host,
        )

    summary = ingest(db, root)
    if sync_summary is not None:
        summary["sync"] = sync_summary
    print(json.dumps(summary, indent=2))
    return 0 if summary["reconcile_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
