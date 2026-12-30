"""Prefix-cache-deterministic, byte-budgeted markdown digest generator.

Builds ``global.md``, per-project ``<project>.md`` digests, and ``manifest.json``
under ``<digest_dir>`` from the SQLite database (read-only). Every file obeys a
strict 4096-byte UTF-8 budget, uses day-bucketed ``YYYY-MM-DD`` timestamps so
same-day builds stay byte-identical (preventing LLM prompt-prefix cache
invalidation), and prioritizes decisions, open loops, facts, and preferences
with exponential decay and near-duplicate cluster collapsing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import paths, resolver, schema

SIZE_CAP = 4096
KIND_PRIORITY = {"decision": 1.0, "open_loop": 0.9, "fact": 0.8, "preference": 0.7}
HALF_LIFE_DAYS = {"decision": None, "open_loop": 30.0, "fact": 45.0, "preference": 180.0}
DECAY_FLOOR = 0.3

STALE_OPEN_DAYS = 30
STALE_OPEN_LISTED = 6
STALE_OPEN_WORDS = 5
RESERVED_OPEN_LOOPS = 5
EXPIRING_WITHIN_DAYS = 7
EXPIRING_LISTED = 5

SECTION_ORDER = ("open_loop", "decision", "fact", "preference")
SECTION_HEADERS = {
    "open_loop": "## Open loops",
    "decision": "## Decisions",
    "fact": "## Facts",
    "preference": "## Preferences",
}
_KIND_RANK = {k: i for i, k in enumerate(("decision", "open_loop", "fact", "preference"))}

IN_FLIGHT_HEADER = "## In flight"
CAPTURED_HEADER = "## Captured recently"
IN_FLIGHT_MAX_LINES = 8
IN_FLIGHT_MAX_BYTES = 700
CAPTURED_MAX_BYTES = 900
CAPTURED_WINDOW_DAYS = 7
LIVE_ITEM_MAX_BYTES = 200

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "sm-digest-manifest.v1"

_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_SAFE_PROJECT = re.compile(r"[^a-z0-9_-]+")
_EPOCH = datetime.min.replace(tzinfo=timezone.utc)


def _tokens(text: str | None) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split((text or "").lower()) if t]


def _is_sublist(pat: tuple[str, ...], toks: list[str]) -> bool:
    n, m = len(pat), len(toks)
    if n == 0 or n > m:
        return False
    first = pat[0]
    for i in range(m - n + 1):
        if toks[i] == first and tuple(toks[i : i + n]) == pat:
            return True
    return False


def load_project_patterns(config_path: str | Path | None = None) -> list[tuple[str, tuple[str, ...]]]:
    """Load optional ``projects.json`` mapping ``{project_name: [path_tokens]}``."""
    candidate = Path(config_path) if config_path else (paths.home_dir() / "projects.json")
    if not candidate.is_file():
        return []
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    patterns: list[tuple[str, tuple[str, ...]]] = []
    for name, toks in data.items():
        if isinstance(name, str) and isinstance(toks, list) and all(isinstance(t, str) for t in toks):
            clean_name = _SAFE_PROJECT.sub("-", name.strip().lower()).strip("-")
            clean_toks = tuple(t.strip().lower() for t in toks if t.strip())
            if clean_name and clean_toks:
                patterns.append((clean_name, clean_toks))
    return patterns


def project_name_for(
    project_dir: str | None,
    patterns: list[tuple[str, tuple[str, ...]]] | None = None,
) -> str | None:
    """Resolve a ``project_dir`` or ``cwd`` into a safe digest filename stem."""
    if not project_dir:
        return None
    toks = _tokens(project_dir)
    if not toks:
        return None
    for name, pat in patterns or []:
        if _is_sublist(pat, toks):
            return name
    # Default: use the normalized leaf directory name when it looks like a
    # filesystem path, otherwise use the sanitized slug directly.
    raw = project_dir.replace("\\", "/").rstrip("/")
    leaf = raw.rsplit("/", 1)[-1] if "/" in raw else raw
    clean = _SAFE_PROJECT.sub("-", leaf.strip().lower()).strip("-")
    if not clean or clean in ("global", "codex", "kimi", "claude", "system32", "tmp"):
        return None
    return clean[:64]


def _secs(dt: datetime) -> float:
    return (dt - _EPOCH).total_seconds()


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _day_anchor(dt: datetime) -> datetime:
    utc = dt.astimezone(timezone.utc)
    return datetime(utc.year, utc.month, utc.day, tzinfo=timezone.utc)


def _decay(kind: str, age_days: float) -> float:
    half_life = HALF_LIFE_DAYS[kind]
    if half_life is None:
        return 1.0
    return max(DECAY_FLOOR, 0.5 ** (age_days / half_life))


def _score(kind: str, age_days: float) -> float:
    return KIND_PRIORITY[kind] * _decay(kind, age_days)


def _has_column(conn, table: str, column: str) -> bool:
    return any(r[1] == column for r in conn.execute(f"PRAGMA table_info({table})"))


def _has_table(conn, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _load_items(
    db_path: str | Path, patterns: list[tuple[str, tuple[str, ...]]]
) -> list[dict]:
    conn = schema.connect_readonly(db_path)
    try:
        has_obs = _has_column(conn, "provenance", "observed_at")
        ts_expr = (
            "MAX(COALESCE(p.observed_at, s.ended_at, s.started_at, f.created_at))"
            if has_obs
            else "MAX(COALESCE(s.ended_at, s.started_at, f.created_at))"
        )
        rows = conn.execute(
            f"""
            SELECT f.id, f.kind, f.text, f.created_at, f.block_key,
                   {ts_expr} AS sess_ts,
                   GROUP_CONCAT(DISTINCT COALESCE(s.cwd, s.project_dir)) AS pdirs
            FROM facts f
            LEFT JOIN provenance p ON p.fact_id = f.id
            LEFT JOIN sessions s ON s.id = p.session_id
            WHERE f.expired_at IS NULL
              AND f.kind IN ('open_loop', 'decision', 'fact', 'preference')
              AND (f.tier IS NULL OR f.tier != 'weak')
            GROUP BY f.id
            ORDER BY f.id ASC
            """
        ).fetchall()
        loop_ends = {
            r["id"]: resolver.parse_iso(resolver.fact_newest_session_end(conn, r["id"]))
            for r in rows
            if r["kind"] == "open_loop"
        }
    finally:
        conn.close()

    items: list[dict] = []
    for row in rows:
        dt = resolver.parse_iso(row["sess_ts"]) or resolver.parse_iso(row["created_at"]) or _EPOCH
        projects: set[str] = set()
        if row["pdirs"]:
            for pd in sorted(row["pdirs"].split(",")):
                name = project_name_for(pd, patterns)
                if name:
                    projects.add(name)
        items.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "text": _clean(row["text"]),
                "block_key": row["block_key"] or "",
                "dt": dt,
                "date": dt.date().isoformat(),
                "projects": sorted(projects),
                "loop_end": loop_ends.get(row["id"]),
            }
        )
    return items


def _load_in_flight(
    db_path: str | Path, now_dt: datetime, patterns: list[tuple[str, tuple[str, ...]]]
) -> list[dict]:
    conn = schema.connect_readonly(db_path)
    try:
        if not _has_table(conn, "in_flight"):
            return []
        rows = conn.execute(
            "SELECT id, provider, cwd, text, ts, expires_at FROM in_flight WHERE closed_at IS NULL"
        ).fetchall()
    finally:
        conn.close()
    out: list[dict] = []
    for row in rows:
        ts_dt = resolver.parse_iso(row["ts"])
        exp_dt = resolver.parse_iso(row["expires_at"])
        if ts_dt is None or exp_dt is None or exp_dt <= now_dt:
            continue
        out.append(
            {
                "id": row["id"],
                "provider": row["provider"],
                "cwd": row["cwd"],
                "text": _clean(row["text"]),
                "dt": ts_dt,
                "project": project_name_for(row["cwd"], patterns),
            }
        )
    return sorted(out, key=lambda r: (-_secs(r["dt"]), -r["id"], r["provider"], r["text"]))


def _load_captured(db_path: str | Path, day_anchor: datetime) -> list[dict]:
    conn = schema.connect_readonly(db_path)
    try:
        if not _has_column(conn, "provenance", "source"):
            return []
        rows = conn.execute(
            "SELECT f.id, f.kind, f.text, MAX(p.observed_at) AS obs FROM facts f "
            "JOIN provenance p ON p.fact_id = f.id "
            "WHERE p.source = 'capture' AND p.observed_at IS NOT NULL "
            "AND f.expired_at IS NULL GROUP BY f.id ORDER BY f.id ASC"
        ).fetchall()
    finally:
        conn.close()
    cutoff = day_anchor - timedelta(days=CAPTURED_WINDOW_DAYS)
    out: list[dict] = []
    for row in rows:
        dt = resolver.parse_iso(row["obs"])
        if dt is None or dt < cutoff:
            continue
        out.append({"id": row["id"], "kind": row["kind"], "text": _clean(row["text"]), "dt": dt})
    return sorted(out, key=lambda r: (-_secs(r["dt"]), -r["id"], r["kind"], r["text"]))


def _fit_bytes(text: str, limit: int) -> str:
    if len(text.encode("utf-8")) <= limit:
        return text
    marker = "\u2026"
    keep = limit - len(marker.encode("utf-8"))
    return text.encode("utf-8")[:keep].decode("utf-8", errors="ignore") + marker


def _line_hash16(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()[:16]


def _bounded_section(
    header: str, lines: list[str], max_bytes: int, max_lines: int | None = None
) -> tuple[list[str], list[int]]:
    used = len(header.encode("utf-8")) + 2
    kept: list[str] = []
    idx: list[int] = []
    for i, ln in enumerate(lines):
        if max_lines is not None and len(kept) >= max_lines:
            break
        cost = len(ln.encode("utf-8")) + 1
        if used + cost - 1 > max_bytes:
            break
        used += cost
        kept.append(ln)
        idx.append(i)
    if not kept:
        return [], []
    return ["", header, ""] + kept, idx


def _live_lines(
    in_flight: list[dict], captured: list[dict]
) -> tuple[list[str], set[int], dict]:
    # Day-bucketed YYYY-MM-DD dates (never volatile relative ages like "5m ago")
    # keep same-day digests byte-identical for prompt-prefix cache stability.
    fl = [
        _fit_bytes(
            f"- {r['provider']}, {r['dt'].date().isoformat()}: {r['text']}", LIVE_ITEM_MAX_BYTES
        )
        for r in in_flight
    ]
    cl = [
        _fit_bytes(
            f"- {r['dt'].date().isoformat()}  {r['kind']}: {r['text']}", LIVE_ITEM_MAX_BYTES
        )
        for r in captured
    ]
    fl_sec, fl_shown = _bounded_section(
        IN_FLIGHT_HEADER, fl, IN_FLIGHT_MAX_BYTES, IN_FLIGHT_MAX_LINES
    )
    cl_sec, cl_shown = _bounded_section(CAPTURED_HEADER, cl, CAPTURED_MAX_BYTES)
    captured_ids = sorted({int(captured[i]["id"]) for i in cl_shown})
    in_flight_ids = sorted({int(in_flight[i]["id"]) for i in fl_shown})
    captured_line_hashes = {_line_hash16(cl[i]): int(captured[i]["id"]) for i in cl_shown}
    meta = {
        "captured_fact_ids": captured_ids,
        "in_flight_ids": in_flight_ids,
        "captured_line_hashes": dict(sorted(captured_line_hashes.items())),
    }
    return fl_sec + cl_sec, set(captured_ids), meta


def _collapse_clusters(items: list[dict]) -> list[dict]:
    singles, clusters = [], {}
    for it in items:
        if it["block_key"]:
            clusters.setdefault((it["kind"], it["block_key"]), []).append(it)
        else:
            singles.append(it)
    out = [dict(it, similar=0) for it in singles]
    for _key, group in sorted(clusters.items()):
        newest = max(group, key=lambda it: (_secs(it["dt"]), it["id"], it["text"]))
        out.append(dict(newest, similar=len(group) - 1))
    return out


def _line(c: dict) -> str:
    s = f"- {c['date']}  {c['text']}"
    if c["similar"] >= 1:
        s += f" (+{c['similar']} similar)"
    return s


def _prepare(items: list[dict], day_anchor: datetime) -> list[dict]:
    cands = _collapse_clusters(items)
    for c in cands:
        age = max(0.0, (day_anchor - c["dt"]).total_seconds() / 86400.0)
        c["age_days"] = age
        c["score"] = _score(c["kind"], age)
        c["line"] = _line(c)
    return cands


def _is_stale_open(c: dict) -> bool:
    return c["kind"] == "open_loop" and c["age_days"] > STALE_OPEN_DAYS


def _summary_name(item: dict, byte_limit: int | None = None) -> str:
    if byte_limit == 0:
        return ""
    words = item["text"].split()[:STALE_OPEN_WORDS]
    text = " ".join(words)
    if byte_limit is None or len(text.encode("utf-8")) <= byte_limit:
        return text
    while words and len(" ".join(words).encode("utf-8")) > byte_limit:
        words.pop()
    if words:
        return " ".join(words)
    marker = "\u2026"
    prefix_bytes = max(0, byte_limit - len(marker.encode("utf-8")))
    return text.encode("utf-8")[:prefix_bytes].decode("utf-8", errors="ignore") + marker


def _stale_line(stale: list[dict], summary_bytes: int | None = None) -> str:
    shown = sorted(stale, key=lambda c: (-_secs(c["dt"]), c["id"], c["text"]))
    names = ", ".join(_summary_name(c, summary_bytes) for c in shown[:STALE_OPEN_LISTED])
    return f"- {len(stale)} open loops untouched >30d: {names}, ... (see DB)"


def _expiring(items: list[dict], day_anchor: datetime) -> list[dict]:
    edge = day_anchor - timedelta(
        days=resolver.OPEN_LOOP_MAX_INACTIVE_DAYS - EXPIRING_WITHIN_DAYS
    )
    hit = [
        it
        for it in items
        if it["kind"] == "open_loop"
        and it.get("loop_end") is not None
        and it["loop_end"] < edge
    ]
    return sorted(hit, key=lambda it: (_secs(it["loop_end"]), it["id"], it["text"]))


def _expiring_line(expiring: list[dict], summary_bytes: int | None = None) -> str:
    names = ", ".join(_summary_name(it, summary_bytes) for it in expiring[:EXPIRING_LISTED])
    return f"- {len(expiring)} open loops expire within {EXPIRING_WITHIN_DAYS}d: {names} (see DB)"


def _tie_key(c: dict) -> tuple:
    return (-c["score"], -_secs(c["dt"]), _KIND_RANK[c["kind"]], c["id"], c.get("text", ""))


def _line_cost(c: dict) -> int:
    return len(c["line"].encode("utf-8")) + 1


def _section_cost(kind: str) -> int:
    return len(SECTION_HEADERS[kind].encode("utf-8")) + 3


def _select_budgeted(
    cands: list[dict], base_bytes: int, present0: frozenset = frozenset()
) -> list[dict]:
    order = sorted(
        cands,
        key=lambda c: (
            -(c["score"] / _line_cost(c)),
            -c["score"],
            -_secs(c["dt"]),
            _KIND_RANK[c["kind"]],
            c["id"],
            c.get("text", ""),
        ),
    )
    picked: list[dict] = []
    present = set(present0)
    used = base_bytes
    for c in order:
        extra = _line_cost(c) + (_section_cost(c["kind"]) if c["kind"] not in present else 0)
        if used + extra <= SIZE_CAP:
            used += extra
            present.add(c["kind"])
            picked.append(c)

    if cands:
        total = sum(c["score"] for c in picked)
        best = max(
            cands,
            key=lambda c: (
                c["score"],
                _secs(c["dt"]),
                -_KIND_RANK[c["kind"]],
                -c["id"],
                c.get("text", ""),
            ),
        )
        solo = (
            base_bytes
            + _line_cost(best)
            + (_section_cost(best["kind"]) if best["kind"] not in present0 else 0)
        )
        if best["score"] > total and solo <= SIZE_CAP:
            picked = [best]
    return picked


def _assemble(
    title: str,
    generated_at: str,
    by_kind: dict,
    stale_ln: str | None,
    expiring_ln: str | None = None,
    live: list[str] | tuple = (),
) -> str:
    lines = [
        f"# Second Mind digest: {title}",
        "",
        f"_Recalled memory generated {generated_at}. Read-only; each date is "
        "when that item was last active._",
    ]
    lines.extend(live)
    for kind in SECTION_ORDER:
        rows = sorted(by_kind.get(kind) or [], key=_tie_key)
        tail = [ln for ln in (stale_ln, expiring_ln) if ln] if kind == "open_loop" else []
        if not rows and not tail:
            continue
        lines.extend(["", SECTION_HEADERS[kind], ""])
        lines.extend(c["line"] for c in rows)
        lines.extend(tail)
    return "\n".join(lines) + "\n"


def _render_file(
    title: str,
    scoped: list[dict],
    day_anchor: datetime,
    generated_at: str,
    live: list[str] | tuple = (),
) -> tuple[str | None, list[int]]:
    cands = _prepare(scoped, day_anchor)
    stale = [c for c in cands if _is_stale_open(c)]
    normal = [c for c in cands if not _is_stale_open(c)]
    stale_ln = _stale_line(stale) if stale else None
    expiring = _expiring(scoped, day_anchor)
    expiring_ln = _expiring_line(expiring) if expiring else None

    base = sum(
        len(line.encode("utf-8")) + 1
        for line in (
            f"# Second Mind digest: {title}",
            "",
            f"_Recalled memory generated {generated_at}. Read-only; each date is "
            "when that item was last active._",
        )
    )
    base += sum(len(line.encode("utf-8")) + 1 for line in live)

    tails = [ln for ln in (stale_ln, expiring_ln) if ln]
    available = SIZE_CAP - base - _section_cost("open_loop")
    if sum(len(ln.encode("utf-8")) + 1 for ln in tails) > available:
        empty = [_stale_line(stale, 0)] if stale else []
        if expiring:
            empty.append(_expiring_line(expiring, 0))
        overhead = sum(len(ln.encode("utf-8")) + 1 for ln in empty)
        shown = min(len(stale), STALE_OPEN_LISTED) + min(len(expiring), EXPIRING_LISTED)
        summary_bytes = max(0, (available - overhead) // shown) if shown else 0
        stale_ln = _stale_line(stale, summary_bytes) if stale else None
        expiring_ln = _expiring_line(expiring, summary_bytes) if expiring else None

    present0: set[str] = set()
    for ln in (stale_ln, expiring_ln):
        if ln:
            base += len(ln.encode("utf-8")) + 1 + (
                0 if "open_loop" in present0 else _section_cost("open_loop")
            )
            present0.add("open_loop")

    reserved: list[dict] = []
    for c in sorted((c for c in normal if c["kind"] == "open_loop"), key=_tie_key)[
        :RESERVED_OPEN_LOOPS
    ]:
        extra = _line_cost(c) + (0 if "open_loop" in present0 else _section_cost("open_loop"))
        if base + extra > SIZE_CAP:
            continue
        base += extra
        present0.add("open_loop")
        reserved.append(c)

    reserved_ids = {c["id"] for c in reserved}
    rest = [c for c in normal if c["id"] not in reserved_ids]
    picked = reserved + _select_budgeted(rest, base, frozenset(present0))
    if not picked and not stale_ln and not expiring_ln and not live:
        return None, []

    by_kind: dict[str, list[dict]] = {}
    for c in picked:
        by_kind.setdefault(c["kind"], []).append(c)
    text = _assemble(title, generated_at, by_kind, stale_ln, expiring_ln, live)
    while len(text.encode("utf-8")) > SIZE_CAP and picked:
        drop = picked.pop()
        by_kind[drop["kind"]].remove(drop)
        text = _assemble(title, generated_at, by_kind, stale_ln, expiring_ln, live)
    return text, sorted({int(c["id"]) for c in picked})


def _write(out_dir: Path, name: str, content: str) -> int:
    path = out_dir / name
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return len(content.encode("utf-8"))


def build_digest(
    db_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    now: str | None = None,
    projects_config: str | Path | None = None,
) -> dict:
    """Build ``global.md``, per-project digests, and ``manifest.json``."""
    now_dt = resolver.parse_iso(now) or datetime.now(timezone.utc)
    day_anchor = _day_anchor(now_dt)
    generated_at = day_anchor.date().isoformat()
    out = Path(out_dir) if out_dir is not None else (Path(db_path).resolve().parent / "digest")
    out.mkdir(parents=True, exist_ok=True)

    patterns = load_project_patterns(projects_config)
    items = _load_items(db_path, patterns)
    in_flight = _load_in_flight(db_path, now_dt, patterns)
    captured = _load_captured(db_path, day_anchor)

    manifest_files: dict[str, dict] = {}
    g_live, g_shown, g_meta = _live_lines(in_flight, captured)
    g_items = [it for it in items if it["id"] not in g_shown]
    g_rendered, g_picked_ids = _render_file("global", g_items, day_anchor, generated_at, g_live)
    g_content = g_rendered or _assemble("global", generated_at, {}, None, None, g_live)
    g_bytes = _write(out, "global.md", g_content)
    manifest_files["global.md"] = {
        "captured_fact_ids": g_meta["captured_fact_ids"],
        "captured_line_hashes": g_meta["captured_line_hashes"],
        "fact_ids": sorted(set(g_picked_ids) | set(g_meta["captured_fact_ids"])),
        "in_flight_ids": g_meta["in_flight_ids"],
    }

    project_bytes: dict[str, int] = {}
    projects = {p for it in items for p in it["projects"]} | {
        r["project"] for r in in_flight if r["project"]
    }
    for proj in sorted(projects):
        live, shown, p_meta = _live_lines([r for r in in_flight if r["project"] == proj], captured)
        sub = [it for it in items if proj in it["projects"] and it["id"] not in shown]
        content, picked_ids = _render_file(proj, sub, day_anchor, generated_at, live)
        if content is None:
            continue
        fname = f"{proj}.md"
        project_bytes[proj] = _write(out, fname, content)
        manifest_files[fname] = {
            "captured_fact_ids": p_meta["captured_fact_ids"],
            "captured_line_hashes": p_meta["captured_line_hashes"],
            "fact_ids": sorted(set(picked_ids) | set(p_meta["captured_fact_ids"])),
            "in_flight_ids": p_meta["in_flight_ids"],
        }

    manifest = {
        "files": dict(sorted(manifest_files.items())),
        "schema": MANIFEST_SCHEMA,
        "ts_day": generated_at,
    }
    _write(
        out,
        MANIFEST_NAME,
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
    )
    return {
        "out_dir": str(out),
        "global_bytes": g_bytes,
        "project_count": len(project_bytes),
        "projects": project_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="second-mind-digest",
        description="Build prefix-cache-deterministic markdown recall digests.",
    )
    ap.add_argument("--db", default=None, help="SQLite DB path")
    ap.add_argument("--out", default=None, help="Output directory for markdown digests")
    ap.add_argument("--projects-config", default=None, help="Optional projects.json path")
    ap.add_argument("--now", default=None, help="ISO-8601 timestamp override for testing")
    args = ap.parse_args(argv)
    summary = build_digest(
        paths.db_path(args.db),
        args.out,
        now=args.now,
        projects_config=args.projects_config,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
