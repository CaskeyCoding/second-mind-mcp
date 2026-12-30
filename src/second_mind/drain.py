"""Model-free capture drain: inbox JSONL -> candidates -> resolver -> digest.

Drains notes written by ``sm-note`` into pending ``candidates`` and
``in_flight`` rows with zero LLM calls, resolves them deterministically into
``facts``/``entities``/``provenance``, tags captured provenance with
``source='capture'`` and ``observed_at``, and optionally rebuilds markdown
digests.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import digest as digest_mod
from . import paths, redact, resolver, schema
from .distill import VALID_KINDS, clean_expires_on, index_keys
from .ingest import read_new_lines, strip_surrogates
from .norm_key import norm_key
from .note import NOTE_KINDS, PROVIDERS, sanitize_session

IN_FLIGHT_TTL = timedelta(hours=24)
TS_MAX_AHEAD = timedelta(days=1)
TS_FLOOR = datetime(2025, 1, 1, tzinfo=timezone.utc)
BUSY_TIMEOUT_MS = 60_000
ERROR_DETAIL_CHARS = 200


def capture_session_id(provider: str, native: str) -> str:
    return f"capture:{provider}:{sanitize_session(native)}"


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_ts(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _clean_text(value: str) -> str:
    return strip_surrogates(redact.redact(value.strip())[0])


def parse_note(raw: str, run_dt: datetime | None = None) -> dict | None:
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(obj, dict) or obj.get("v") != 1:
        return None
    kind, text = obj.get("kind"), obj.get("text")
    provider, sid = obj.get("provider"), obj.get("session_id")
    ts = _parse_ts(obj.get("ts"))
    run_dt = run_dt or datetime.now(timezone.utc)
    if ts is not None and (ts > run_dt + TS_MAX_AHEAD or ts < TS_FLOOR):
        ts = None
    if (
        kind not in NOTE_KINDS
        or provider not in PROVIDERS
        or ts is None
        or not isinstance(text, str)
        or not text.strip()
        or not isinstance(sid, str)
        or not sanitize_session(sid)
    ):
        return None
    entities = obj.get("entities") or []
    if not isinstance(entities, list):
        return None
    cwd = obj.get("cwd")
    try:
        ts_iso, expires_iso = _iso(ts), _iso(ts + IN_FLIGHT_TTL)
    except (ValueError, OverflowError):
        return None
    return {
        "kind": kind,
        "text": _clean_text(text),
        "provider": provider,
        "session_id": capture_session_id(provider, sid),
        "ts": ts,
        "ts_iso": ts_iso,
        "expires_iso": expires_iso,
        "cwd": cwd if isinstance(cwd, str) else None,
        "entities": [_clean_text(e) for e in entities if isinstance(e, str) and e.strip()],
        "expires_on": clean_expires_on(obj.get("expires_on")),
    }


def _iter_inbox(inbox_root: Path):
    if not inbox_root.is_dir():
        return
    for provider in sorted(os.listdir(inbox_root)):
        folder = inbox_root / provider
        if not folder.is_dir():
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".jsonl"):
                yield f"{provider}/{name}", folder / name


def _apply_note(cur, note: dict, counts: dict) -> None:
    kind, ts = note["kind"], note["ts_iso"]
    if kind in VALID_KINDS:
        ents = note["entities"]
        cur.execute(
            "INSERT INTO candidates(session_id, kind, text, norm_key, index_keys, "
            "entities, extracted_at, status, anchor, spo_key, expires_on) "
            "VALUES(?,?,?,?,?,?,?, 'pending', ?,?,?)",
            (
                note["session_id"],
                kind,
                note["text"],
                norm_key(note["text"]),
                index_keys(note["text"], ents),
                json.dumps(ents, ensure_ascii=False),
                ts,
                None,
                None,
                note["expires_on"],
            ),
        )
        counts["candidates"] += 1
    elif kind == "in_flight":
        cur.execute(
            "INSERT INTO in_flight(session_id, provider, cwd, text, ts, expires_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                note["session_id"],
                note["provider"],
                note["cwd"],
                note["text"],
                ts,
                note["expires_iso"],
            ),
        )
        counts["in_flight"] += 1
    else:
        counts["closed"] += cur.execute(
            "UPDATE in_flight SET closed_at=? WHERE session_id=? "
            "AND closed_at IS NULL AND ts <= ?",
            (ts, note["session_id"], ts),
        ).rowcount
        cur.execute(
            "INSERT INTO in_flight(session_id, provider, cwd, text, ts, expires_at, closed_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                note["session_id"],
                note["provider"],
                note["cwd"],
                note["text"],
                ts,
                ts,
                ts,
            ),
        )
        counts["done"] += 1


def tag_capture_provenance(cur, session_ids=None) -> int:
    sql = (
        "UPDATE provenance SET source='capture', observed_at=("
        "  SELECT MAX(c.extracted_at) FROM candidates c JOIN facts f "
        "  ON f.id = provenance.fact_id "
        "  WHERE c.session_id = provenance.session_id AND c.kind = f.kind "
        "  AND c.norm_key = f.norm_key AND c.status IN ('inserted', 'merged')) "
        "WHERE session_id LIKE 'capture:%'"
    )
    params: list = []
    if session_ids is not None:
        ids = sorted(set(session_ids))
        marks = ",".join("?" * len(ids))
        sql += f" AND (source IS NULL OR session_id IN ({marks}))" if ids else " AND source IS NULL"
        params = ids
    return cur.execute(sql, params).rowcount


def drain(
    db_path: str | Path,
    inbox_root: str | Path,
    *,
    digest_out: str | Path | None = None,
    rebuild_digest: bool = True,
    now: str | None = None,
) -> dict:
    """Drain all new inbox notes into ``db_path`` and optionally rebuild digests."""
    started = datetime.now(timezone.utc).isoformat()
    now = now or started
    run_dt = _parse_ts(now) or datetime.now(timezone.utc)
    summary = {
        "ok": True,
        "started": started,
        "finished": None,
        "files": 0,
        "lines": 0,
        "malformed": 0,
        "candidates": 0,
        "in_flight": 0,
        "done": 0,
        "closed": 0,
        "provenance_tagged": 0,
        "loops_aged_out_after_tag": 0,
        "resolve": None,
        "digest": None,
        "errors": [],
    }
    inbox = Path(inbox_root)
    conn = schema.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)
    try:
        schema.create_schema(conn)
        cur = conn.cursor()
        touched: set[str] = set()
        cur.execute("BEGIN IMMEDIATE")
        for key, file_path in _iter_inbox(inbox):
            row = cur.execute(
                "SELECT byte_offset FROM drain_cursor WHERE path=?", (key,)
            ).fetchone()
            offset = row[0] if row else 0
            lines, new_offset = read_new_lines(file_path, offset)
            if new_offset == offset:
                continue
            summary["files"] += 1
            for raw in lines:
                summary["lines"] += 1
                try:
                    note = parse_note(raw, run_dt)
                except Exception:
                    note = None
                if note is None:
                    summary["malformed"] += 1
                    continue
                delta = dict.fromkeys(("candidates", "in_flight", "done", "closed"), 0)
                cur.execute("SAVEPOINT note")
                try:
                    _apply_note(cur, note, delta)
                except sqlite3.Error:
                    raise
                except Exception:
                    cur.execute("ROLLBACK TO note")
                    cur.execute("RELEASE note")
                    summary["malformed"] += 1
                    continue
                cur.execute("RELEASE note")
                for k, v in delta.items():
                    summary[k] += v
                touched.add(note["session_id"])
            cur.execute(
                "INSERT INTO drain_cursor(path, byte_offset, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET byte_offset=excluded.byte_offset, "
                "updated_at=excluded.updated_at",
                (key, new_offset, now),
            )
        conn.commit()

        if summary["candidates"]:
            res = resolver.resolve(conn, now=now)
            summary["resolve"] = {
                k: v for k, v in res.items() if isinstance(v, (int, str))
            }
            if res.get("queue_alert"):
                summary["errors"].append(res["queue_alert"])
        summary["provenance_tagged"] = tag_capture_provenance(cur, touched)
        summary["loops_aged_out_after_tag"] = resolver.age_out_stale_open_loops(cur, now)
        conn.commit()
    except Exception as exc:
        conn.rollback()
        summary["ok"] = False
        summary["errors"].append(f"{type(exc).__name__}: {str(exc)[:ERROR_DETAIL_CHARS]}")
    finally:
        conn.close()

    if rebuild_digest:
        try:
            dg = digest_mod.build_digest(db_path, digest_out, now=now)
            summary["digest"] = {
                "global_bytes": dg["global_bytes"],
                "project_count": dg["project_count"],
            }
        except Exception as exc:
            summary["ok"] = False
            summary["errors"].append(f"digest: {type(exc).__name__}: {str(exc)[:ERROR_DETAIL_CHARS]}")

    summary["finished"] = datetime.now(timezone.utc).isoformat()
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="second-mind-drain",
        description="Drain captured inbox notes into SQLite and rebuild digests.",
    )
    ap.add_argument("--db", default=None, help="SQLite DB path")
    ap.add_argument("--inbox", default=None, help="Inbox directory path")
    ap.add_argument("--digest-out", default=None, help="Digest output directory")
    ap.add_argument("--no-digest", action="store_true", help="Skip digest rebuild")
    args = ap.parse_args(argv)
    summary = drain(
        paths.db_path(args.db),
        paths.inbox_dir(args.inbox),
        digest_out=args.digest_out,
        rebuild_digest=not args.no_digest,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
