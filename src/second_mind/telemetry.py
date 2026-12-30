"""Prefix-cache hygiene helpers and fail-open, privacy-safe recall telemetry.

Emits compact JSONL records under schema ``sm-recall-telemetry.v1`` for both
hook injections (``hook_inject``) and MCP tool queries (``mcp_query``). Never
logs raw free-text queries, fact body text, or secrets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from . import paths

TELEMETRY_SCHEMA = "sm-recall-telemetry.v1"
TELEMETRY_DAY_ENV = "SM_TELEMETRY_DAY"

_ISO_DATETIME_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})T\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)
_AGED_IN_FLIGHT_RE = re.compile(r"(?m)^(- [^,\n]+),\s*\d+\s*[smhd]\s+ago:\s*")
_INLINE_REL_AGE_RE = re.compile(r"\b\d+\s*[smhd]\s+ago\b", re.IGNORECASE)
_AGGREGATE_BULLET_RE = re.compile(
    r"^- \d+ open loops (?:untouched >\d+d|expire within \d+d):"
)
_DATE_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def utc_day(now: datetime | float | int | None = None) -> str:
    """Return a UTC ``YYYY-MM-DD`` day bucket."""
    if now is None:
        env_day = os.environ.get(TELEMETRY_DAY_ENV, "").strip()
        if _DATE_DAY_RE.fullmatch(env_day):
            return env_day
        return datetime.now(timezone.utc).date().isoformat()
    if isinstance(now, (int, float)):
        return datetime.fromtimestamp(float(now), tz=timezone.utc).date().isoformat()
    return now.astimezone(timezone.utc).date().isoformat()


def sanitize_hook_context(text: str) -> str:
    """Scrub wall-clock time-of-day and relative-age tokens for cache stability."""
    cleaned = _ISO_DATETIME_RE.sub(r"\1", text)
    cleaned = _AGED_IN_FLIGHT_RE.sub(r"\1: ", cleaned)
    cleaned = _INLINE_REL_AGE_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned


def approx_tokens(text: str) -> int:
    nbytes = len(text.encode("utf-8"))
    return 0 if nbytes == 0 else (nbytes + 3) // 4


def payload_sha256(payload: str | bytes) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(raw).hexdigest()


def line_hash16(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]


def query_fingerprint(query: str | None) -> tuple[int, str | None]:
    if not isinstance(query, str):
        return 0, None
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
    return len(query), digest[:12]


def normalize_fact_ids(ids) -> list[int]:
    if not isinstance(ids, (list, tuple, set)):
        return []
    unique: set[int] = set()
    for fid in ids:
        if type(fid) is int and fid >= 0:
            unique.add(fid)
    return sorted(unique)


def load_digest_manifest(digest_dir: Path) -> dict:
    path = digest_dir / "manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    except Exception:
        pass
    return {}


def count_digest_bullets(text: str) -> int:
    count = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("- ") and not _AGGREGATE_BULLET_RE.match(line):
            count += 1
    return count


def digest_fact_metadata(digest_path: Path, rendered_text: str) -> tuple[int, list[int]]:
    manifest = load_digest_manifest(digest_path.parent)
    entry = (manifest.get("files") or {}).get(digest_path.name)
    if isinstance(entry, dict):
        raw_ids = entry.get("fact_ids") or []
        fact_ids = sorted({int(x) for x in raw_ids if type(x) is int})
        in_flight_ids = entry.get("in_flight_ids") or []
        if fact_ids:
            return len(fact_ids), fact_ids
        if isinstance(in_flight_ids, list) and in_flight_ids:
            return len(in_flight_ids), []
    return count_digest_bullets(rendered_text), []


def refresh_fact_ids(digest_path: Path | None, emitted: list[tuple[str, str]]) -> list[int]:
    if digest_path is None or not emitted:
        return []
    manifest = load_digest_manifest(digest_path.parent)
    entry = (manifest.get("files") or {}).get(digest_path.name)
    if not isinstance(entry, dict):
        return []
    hash_map = entry.get("captured_line_hashes")
    if not isinstance(hash_map, dict):
        return []
    ids: set[int] = set()
    for section_key, line in emitted:
        if section_key != "captured":
            continue
        fid = hash_map.get(line_hash16(line))
        if type(fid) is int:
            ids.add(fid)
    return sorted(ids)


def _append_record(record: dict, log_path: str | Path | None = None) -> bool:
    try:
        target = paths.telemetry_log_path(log_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode("utf-8")
        with open(target, "ab") as handle:
            handle.write(line)
        return True
    except Exception:
        return False


def append_hook_inject_telemetry(
    *,
    provider: str,
    session_id: str,
    hook_event: str,
    injected_count: int,
    injected_fact_ids: list[int],
    payload_text: str,
    ts_day: str | None = None,
    log_path: str | Path | None = None,
) -> bool:
    """Append one privacy-safe ``hook_inject`` JSONL record (fail-open)."""
    record = {
        "approx_tokens": approx_tokens(payload_text),
        "event_type": "hook_inject",
        "hook_event": str(hook_event),
        "injected_count": max(0, int(injected_count)),
        "injected_fact_ids": normalize_fact_ids(injected_fact_ids),
        "payload_sha256": payload_sha256(payload_text),
        "provider": str(provider),
        "schema": TELEMETRY_SCHEMA,
        "session_id": str(session_id),
        "ts_day": ts_day or utc_day(),
    }
    return _append_record(record, log_path)


def append_mcp_telemetry(
    *,
    tool: str,
    ts_day: str | None = None,
    kind: str | None = None,
    project: str | None = None,
    result_count: int = 0,
    returned_fact_ids: list[int] | None = None,
    collapsed_count: int = 0,
    duration_ms: float = 0.0,
    query: str | None = None,
    log_path: str | Path | None = None,
) -> bool:
    """Append one privacy-safe ``mcp_query`` JSONL record (fail-open)."""
    qlen, qsha = query_fingerprint(query)
    record = {
        "collapsed_count": max(0, int(collapsed_count)),
        "duration_ms": max(0.0, round(float(duration_ms), 2)),
        "event_type": "mcp_query",
        "kind": kind,
        "project": project,
        "query_len": qlen,
        "query_sha256_12": qsha,
        "result_count": max(0, int(result_count)),
        "returned_fact_ids": normalize_fact_ids(returned_fact_ids or []),
        "schema": TELEMETRY_SCHEMA,
        "tool": str(tool),
        "ts_day": ts_day or utc_day(),
    }
    return _append_record(record, log_path)
