"""Deterministic conflict resolver and lifecycle manager.

The LLM distiller only extracts candidate statements. This module (pure SQL and
Python, zero LLM calls) owns every write to ``facts``, ``facts_fts``,
``provenance``, ``entities``, ``mentions``, and ``contradictions``:

- Deduplicate by ``(kind, norm_key)`` using source-session chronology.
- Merge identical provenance, supersede older active facts, mark older
  candidates stale.
- Close matching active ``open_loop`` rows when a newer ``fact`` or
  ``decision`` shares the same ``norm_key``.
- Expire inactive open loops after ``OPEN_LOOP_MAX_INACTIVE_DAYS`` (45d) and
  time-bounded facts after ``expires_on``.
- Detect single-slot value contradictions deterministically (shadow by default,
  with a rollback tripwire ceiling and reversible audit ledger).
"""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone

from .norm_key import block_key
from .stopwords import STOPWORDS

OPEN_LOOP_MAX_INACTIVE_DAYS = 45
POISON_RUNS_SEEN = 3
CAPTURE_PREFIX = "capture:"

NEWER = "NEWER"
OLDER = "OLDER"
UNDETERMINED = "UNDETERMINED"
MAX_INVALIDATIONS_PER_RUN = 25
MAX_PROPOSALS_PER_RUN = 200

_FTS_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_NEGATIONS = frozenset({"no", "not", "never", "none", "cannot"})
_DIFF_TOKEN = re.compile(r"[a-z0-9]+(?:[._/:\\-]+[a-z0-9]+)*")
_NUMERAL = re.compile(r"^[0-9]+$")
_VERSION = re.compile(r"^v?[0-9]+(?:\.[0-9]+)+$")
_QUOTE_CHARS = "\"'`\u201c\u201d\u2018\u2019"
_QUOTED = re.compile(f"[{_QUOTE_CHARS}]([^{_QUOTE_CHARS}]+)[{_QUOTE_CHARS}]")


class ResolverTripwire(RuntimeError):
    """Raised when committed contradiction invalidations exceed the safety cap."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def _norm_text(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def _is_capture(sid) -> bool:
    return isinstance(sid, str) and sid.startswith(CAPTURE_PREFIX)


def _insert_fact(
    cur,
    kind,
    text,
    nk,
    idx,
    extracted_at,
    anchor=None,
    spo_key=None,
    expires_on=None,
) -> int:
    tier = (
        "weak"
        if kind == "fact" and anchor is None and spo_key is None and expires_on is None
        else "established"
    )
    fid = cur.execute(
        "INSERT INTO facts(kind, text, norm_key, index_keys, valid_from, "
        "valid_to, created_at, expired_at, status, block_key, "
        "anchor, spo_key, expires_on, tier) "
        "VALUES(?,?,?,?,?,?,?,?, 'active', ?, ?,?,?,?)",
        (
            kind,
            text,
            nk,
            idx,
            None,
            None,
            extracted_at,
            None,
            block_key(text),
            anchor,
            spo_key,
            expires_on,
            tier,
        ),
    ).lastrowid
    cur.execute(
        "INSERT INTO facts_fts(rowid, text, index_keys) VALUES(?,?,?)",
        (fid, text, idx or ""),
    )
    return fid


def _add_provenance(cur, fid, sid) -> None:
    cur.execute(
        "INSERT OR IGNORE INTO provenance(fact_id, session_id, message_uuid) VALUES(?,?,?)",
        (fid, sid, None),
    )


def _link_entities(cur, fid, ents_json) -> None:
    if not ents_json:
        return
    try:
        ents = json.loads(ents_json)
    except (ValueError, TypeError):
        return
    for name in ents or []:
        if not name:
            continue
        cur.execute("INSERT OR IGNORE INTO entities(name) VALUES(?)", (name,))
        row = cur.execute("SELECT id FROM entities WHERE name=?", (name,)).fetchone()
        if row:
            cur.execute(
                "INSERT OR IGNORE INTO mentions(entity_id, fact_id) VALUES(?,?)",
                (row[0], fid),
            )


def _session_end(cur, sid, note_ts=None) -> str | None:
    row = cur.execute("SELECT ended_at FROM sessions WHERE id=?", (sid,)).fetchone()
    if row is None and _is_capture(sid):
        return note_ts
    return row[0] if row else None


def _session_time(cur, sid, note_ts=None) -> str | None:
    row = cur.execute(
        "SELECT COALESCE(started_at, ended_at) FROM sessions WHERE id=?", (sid,)
    ).fetchone()
    if row is None and _is_capture(sid):
        return note_ts
    return row[0] if row else None


def _fact_session_time(cur, fid) -> str | None:
    try:
        row = cur.execute(
            "SELECT MAX(COALESCE(p.observed_at, s.started_at, s.ended_at)) "
            "FROM provenance p LEFT JOIN sessions s ON s.id = p.session_id "
            "WHERE p.fact_id=?",
            (fid,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = cur.execute(
            "SELECT MAX(COALESCE(s.started_at, s.ended_at)) FROM provenance p "
            "JOIN sessions s ON s.id = p.session_id WHERE p.fact_id=?",
            (fid,),
        ).fetchone()
    return row[0] if row else None


def fact_newest_session_end(cur, fid) -> str | None:
    """Newest provenance session end (or capture ``observed_at``) for a fact."""
    try:
        row = cur.execute(
            "SELECT MAX(COALESCE(p.observed_at, s.ended_at)) FROM provenance p "
            "LEFT JOIN sessions s ON s.id = p.session_id WHERE p.fact_id=?",
            (fid,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = cur.execute(
            "SELECT MAX(s.ended_at) FROM provenance p "
            "JOIN sessions s ON s.id = p.session_id "
            "WHERE p.fact_id=? AND s.ended_at IS NOT NULL",
            (fid,),
        ).fetchone()
    return row[0] if row else None


def _candidate_is_newer(cand_stime, cand_extracted, fact_stime, fact_created) -> bool:
    if cand_stime is not None and fact_stime is not None and cand_stime != fact_stime:
        return str(cand_stime) > str(fact_stime)
    return str(cand_extracted) > str(fact_created)


def _close_matching_open_loop(cur, kind, nk, sid, extracted_at, now) -> bool:
    if kind not in ("fact", "decision"):
        return False
    loop = cur.execute(
        "SELECT id, created_at FROM facts WHERE kind='open_loop' AND norm_key=? "
        "AND expired_at IS NULL",
        (nk,),
    ).fetchone()
    if loop is None:
        return False
    loop_fid, loop_created = loop
    if not _candidate_is_newer(
        _session_time(cur, sid, extracted_at),
        extracted_at,
        _fact_session_time(cur, loop_fid),
        loop_created,
    ):
        return False
    cur.execute(
        "UPDATE facts SET expired_at=?, valid_to=? WHERE id=?",
        (now, _session_end(cur, sid, extracted_at), loop_fid),
    )
    return True


def age_out_stale_open_loops(cur, now: str) -> int:
    """Expire active open loops whose newest provenance ended > 45 days ago."""
    now_dt = parse_iso(now)
    if now_dt is None:
        return 0
    cutoff = now_dt - timedelta(days=OPEN_LOOP_MAX_INACTIVE_DAYS)
    aged = 0
    active = cur.execute(
        "SELECT id FROM facts WHERE kind='open_loop' AND expired_at IS NULL"
    ).fetchall()
    for (fid,) in active:
        newest_end = fact_newest_session_end(cur, fid)
        end_dt = parse_iso(newest_end)
        if end_dt is None or end_dt >= cutoff:
            continue
        cur.execute(
            "UPDATE facts SET expired_at=?, valid_to=? WHERE id=?",
            (now, newest_end, fid),
        )
        aged += 1
    return aged


def _expire_past_due_facts(cur, now: str) -> int:
    now_dt = parse_iso(now)
    if now_dt is None:
        return 0
    today = now_dt.date().isoformat()
    return cur.execute(
        "UPDATE facts SET expired_at=?, valid_to=COALESCE(valid_to, expires_on) "
        "WHERE expires_on IS NOT NULL AND expires_on < ? AND expired_at IS NULL",
        (now, today),
    ).rowcount


def _load_pending(cur):
    return cur.execute(
        "SELECT id, session_id, kind, text, norm_key, index_keys, entities, "
        "extracted_at, anchor, spo_key, expires_on FROM candidates "
        "WHERE status='pending' ORDER BY extracted_at, id"
    ).fetchall()


def resolve(conn: sqlite3.Connection, now: str | None = None) -> dict:
    """Resolve all pending candidates and run lifecycle expiry sweeps."""
    now = now or _now_iso()
    counts = {
        "inserted": 0,
        "superseded": 0,
        "merged": 0,
        "stale": 0,
        "loops_closed": 0,
        "loops_aged_out": 0,
        "facts_expired": 0,
        "proposed": 0,
        "parked": 0,
        "committed": 0,
        "skipped_older": 0,
        "pending_before": 0,
        "pending_after": 0,
        "poison_candidates": [],
    }
    cur = conn.cursor()
    touched: list[int] = []
    counts["pending_before"] = cur.execute(
        "SELECT COUNT(*) FROM candidates WHERE status='pending'"
    ).fetchone()[0]

    for (
        cid,
        sid,
        kind,
        text,
        nk,
        idx,
        ents,
        extracted_at,
        anchor,
        spo_key,
        expires_on,
    ) in _load_pending(cur):
        if not nk:
            cur.execute("UPDATE candidates SET status='stale' WHERE id=?", (cid,))
            counts["stale"] += 1
            continue

        if _close_matching_open_loop(cur, kind, nk, sid, extracted_at, now):
            counts["loops_closed"] += 1

        active = cur.execute(
            "SELECT id, text, created_at FROM facts WHERE kind=? AND norm_key=? "
            "AND expired_at IS NULL",
            (kind, nk),
        ).fetchone()

        if active is None:
            fid = _insert_fact(
                cur, kind, text, nk, idx, extracted_at, anchor, spo_key, expires_on
            )
            _add_provenance(cur, fid, sid)
            _link_entities(cur, fid, ents)
            cur.execute("UPDATE candidates SET status='inserted' WHERE id=?", (cid,))
            counts["inserted"] += 1
            touched.append(fid)
            continue

        fid, ftext, fcreated = active
        if _norm_text(ftext) == _norm_text(text):
            _add_provenance(cur, fid, sid)
            cur.execute("UPDATE candidates SET status='merged' WHERE id=?", (cid,))
            counts["merged"] += 1
            touched.append(fid)
        elif _candidate_is_newer(
            _session_time(cur, sid, extracted_at),
            extracted_at,
            _fact_session_time(cur, fid),
            fcreated,
        ):
            valid_to = _session_end(cur, sid, extracted_at)
            cur.execute(
                "UPDATE facts SET expired_at=?, valid_to=? WHERE id=?",
                (now, valid_to, fid),
            )
            nfid = _insert_fact(
                cur, kind, text, nk, idx, extracted_at, anchor, spo_key, expires_on
            )
            _add_provenance(cur, nfid, sid)
            _link_entities(cur, nfid, ents)
            cur.execute("UPDATE candidates SET status='inserted' WHERE id=?", (cid,))
            counts["superseded"] += 1
            touched.append(nfid)
        else:
            cur.execute("UPDATE candidates SET status='stale' WHERE id=?", (cid,))
            counts["stale"] += 1

    counts["loops_aged_out"] = age_out_stale_open_loops(cur, now)
    counts["facts_expired"] = _expire_past_due_facts(cur, now)

    pending_ids = [
        r[0] for r in cur.execute("SELECT id FROM candidates WHERE status='pending'").fetchall()
    ]
    counts["pending_after"] = len(pending_ids)
    for cid in pending_ids:
        cur.execute(
            "INSERT INTO candidate_watch(candidate_id, first_seen_run, runs_seen) "
            "VALUES(?,?,1) ON CONFLICT(candidate_id) DO UPDATE SET runs_seen = runs_seen + 1",
            (cid, now),
        )
    cur.execute(
        "DELETE FROM candidate_watch WHERE candidate_id NOT IN "
        "(SELECT id FROM candidates WHERE status='pending')"
    )
    poison = [
        r[0]
        for r in cur.execute(
            "SELECT candidate_id FROM candidate_watch WHERE runs_seen >= ? ORDER BY candidate_id",
            (POISON_RUNS_SEEN,),
        ).fetchall()
    ]
    counts["poison_candidates"] = poison
    alerts = []
    if poison:
        alerts.append(
            f"poison candidates pending {POISON_RUNS_SEEN}+ runs: "
            + ", ".join(str(c) for c in poison)
        )
    if counts["pending_after"] > counts["pending_before"]:
        alerts.append(
            f"pending queue grew: {counts['pending_before']} -> {counts['pending_after']}"
        )
    if alerts:
        counts["queue_alert"] = "queue_alert: " + "; ".join(alerts)

    conn.commit()

    detected = detect_contradictions(conn, now, shadow=True, fact_ids=touched)
    for key in ("proposed", "parked", "committed", "skipped_older"):
        counts[key] = detected[key]
    return counts


# -------------------------------------------- deterministic contradictions ----


def _fts_query(text: str | None) -> str | None:
    terms: list[str] = []
    for t in _FTS_NON_ALNUM.split((text or "").lower()):
        if len(t) >= 3 and t not in terms:
            terms.append(t)
            if len(terms) == 8:
                break
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


def contradiction_candidates(conn: sqlite3.Connection, fact_id: int, limit: int = 10) -> list:
    """Candidate contradiction pairs via block_key, shared entity, and FTS5."""
    row = conn.execute("SELECT kind, text, block_key FROM facts WHERE id=?", (fact_id,)).fetchone()
    if row is None:
        return []
    kind, text, bk = row
    found: dict[int, list] = {}

    if bk:
        for (cid,) in conn.execute(
            "SELECT id FROM facts WHERE kind=? AND expired_at IS NULL "
            "AND id != ? AND block_key IS NOT NULL AND block_key != '' "
            "AND block_key = ? LIMIT ?",
            (kind, fact_id, bk, limit),
        ):
            found.setdefault(cid, ["block", None])

    for (cid,) in conn.execute(
        "SELECT DISTINCT m2.fact_id FROM mentions m1 "
        "JOIN mentions m2 ON m1.entity_id = m2.entity_id "
        "JOIN facts f ON f.id = m2.fact_id "
        "WHERE m1.fact_id = ? AND m2.fact_id != ? "
        "AND f.kind = ? AND f.expired_at IS NULL LIMIT ?",
        (fact_id, fact_id, kind, limit),
    ):
        found.setdefault(cid, ["entity", None])

    query = _fts_query(text)
    if query:
        for cid, score in conn.execute(
            "SELECT f.id, bm25(facts_fts) FROM facts_fts "
            "JOIN facts f ON f.id = facts_fts.rowid "
            "WHERE facts_fts MATCH ? AND f.kind = ? "
            "AND f.expired_at IS NULL AND f.id != ? "
            "ORDER BY bm25(facts_fts) LIMIT ?",
            (query, kind, fact_id, limit),
        ):
            found.setdefault(cid, ["fts", score])

    return [(cid, gen, score) for cid, (gen, score) in found.items()]


def _diff_tokens(text: str | None) -> list[str]:
    t = unicodedata.normalize("NFKC", text or "").lower()
    return [w for w in _DIFF_TOKEN.findall(t) if w not in STOPWORDS or w in _NEGATIONS]


def _quoted_values(text: str | None) -> set[str]:
    return {m.group(1).strip().lower() for m in _QUOTED.finditer(text or "")}


def _slot_detail(text_a: str, text_b: str) -> tuple[str, str, str] | None:
    a, b = _diff_tokens(text_a), _diff_tokens(text_b)
    if not a or not b or a == b:
        return None

    core_a = [t for t in a if t not in _NEGATIONS]
    core_b = [t for t in b if t not in _NEGATIONS]
    neg_a = sorted(t for t in a if t in _NEGATIONS)
    neg_b = sorted(t for t in b if t in _NEGATIONS)
    if core_a and core_a == core_b and neg_a != neg_b:
        return ("polarity-flip", " ".join(neg_a) or "(none)", " ".join(neg_b) or "(none)")

    if len(a) != len(b) or len(a) < 2:
        return None
    diffs = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diffs) != 1:
        return None

    va, vb = a[diffs[0]], b[diffs[0]]
    if va in _quoted_values(text_a) and vb in _quoted_values(text_b):
        return ("quoted-identifier", va, vb)
    if ("/" in va or "\\" in va) and ("/" in vb or "\\" in vb):
        return ("path", va, vb)
    if _VERSION.match(va) and _VERSION.match(vb):
        return ("version", va, vb)
    if _NUMERAL.match(va) and _NUMERAL.match(vb):
        return ("numeral", va, vb)
    return None


def _contradiction_order(cand_stime, fact_stime) -> str:
    if cand_stime is None or fact_stime is None:
        return UNDETERMINED
    if str(cand_stime) == str(fact_stime):
        return UNDETERMINED
    return NEWER if str(cand_stime) > str(fact_stime) else OLDER


def _existing_contradiction(cur, fid_a: int, fid_b: int) -> int | None:
    row = cur.execute(
        "SELECT id FROM contradictions "
        "WHERE (winner_fact_id=? AND loser_fact_id=?) "
        "   OR (winner_fact_id=? AND loser_fact_id=?) LIMIT 1",
        (fid_a, fid_b, fid_b, fid_a),
    ).fetchone()
    return row[0] if row else None


def _invalidation_ceiling(cur) -> int:
    active = cur.execute(
        "SELECT COUNT(*) FROM facts WHERE kind='fact' AND expired_at IS NULL"
    ).fetchone()[0]
    return min(MAX_INVALIDATIONS_PER_RUN, active // 100)


def _active_fact(cur, fid: int) -> str | None:
    row = cur.execute(
        "SELECT text FROM facts WHERE id=? AND kind='fact' AND expired_at IS NULL",
        (fid,),
    ).fetchone()
    return row[0] if row else None


def detect_contradictions(
    conn: sqlite3.Connection,
    now: str | None = None,
    shadow: bool = True,
    ceiling: int | None = None,
    fact_ids=None,
    limit: int = 10,
) -> dict:
    """Detect single-slot value contradictions across active ``fact`` rows."""
    now = now or _now_iso()
    counts = {
        "proposed": 0,
        "parked": 0,
        "committed": 0,
        "skipped_older": 0,
        "scanned": 0,
        "proposal_cap_hit": False,
    }
    cur = conn.cursor()
    if fact_ids is None:
        subjects = [
            r[0]
            for r in cur.execute(
                "SELECT id FROM facts WHERE kind='fact' AND expired_at IS NULL ORDER BY id"
            )
        ]
    else:
        subjects = sorted(set(fact_ids))
    if ceiling is None:
        ceiling = _invalidation_ceiling(cur)

    invalidated = 0
    seen: set[tuple[int, int]] = set()
    try:
        for fid in subjects:
            text = _active_fact(cur, fid)
            if text is None:
                continue
            counts["scanned"] += 1
            stime = _fact_session_time(cur, fid)

            for nid, generator, _score in contradiction_candidates(conn, fid, limit):
                pair = (min(fid, nid), max(fid, nid))
                if pair in seen:
                    continue
                ntext = _active_fact(cur, nid)
                if ntext is None:
                    continue
                detail = _slot_detail(text, ntext)
                if detail is None:
                    continue
                rule, va, vb = detail

                order = _contradiction_order(stime, _fact_session_time(cur, nid))
                if order == OLDER:
                    counts["skipped_older"] += 1
                    continue
                if _existing_contradiction(cur, fid, nid) is not None:
                    seen.add(pair)
                    continue
                if counts["proposed"] + counts["parked"] >= MAX_PROPOSALS_PER_RUN:
                    counts["proposal_cap_hit"] = True
                    break

                evidence = json.dumps(
                    {
                        "rule": rule,
                        "generator": generator,
                        "winner_value": va,
                        "loser_value": vb,
                        "order": order,
                        "shadow": bool(shadow),
                    }
                )
                if order == UNDETERMINED:
                    cur.execute(
                        "INSERT INTO contradictions(winner_fact_id, loser_fact_id, "
                        "rule, evidence, decided_at, state) VALUES(?,?,?,?,?, 'proposed')",
                        (fid, nid, "parked-undetermined", evidence, now),
                    )
                    counts["parked"] += 1
                else:
                    state = "proposed" if shadow else "committed"
                    cur.execute(
                        "INSERT INTO contradictions(winner_fact_id, loser_fact_id, "
                        "rule, evidence, decided_at, state) VALUES(?,?,?,?,?,?)",
                        (fid, nid, rule, evidence, now, state),
                    )
                    counts["proposed"] += 1
                    if not shadow:
                        done = cur.execute(
                            "UPDATE facts SET expired_at=?, valid_to=? "
                            "WHERE id=? AND expired_at IS NULL",
                            (now, fact_newest_session_end(cur, fid), nid),
                        ).rowcount
                        invalidated += done
                        counts["committed"] += done
                seen.add(pair)
            if counts["proposal_cap_hit"]:
                break

        if invalidated > ceiling:
            conn.rollback()
            raise ResolverTripwire(
                f"{invalidated} contradiction invalidations exceeds ceiling {ceiling}; rolled back"
            )
        conn.commit()
    except ResolverTripwire:
        raise
    except Exception:
        conn.rollback()
        raise
    return counts
