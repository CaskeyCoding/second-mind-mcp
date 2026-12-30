"""Read-only query layer over Second Mind SQLite + FTS5.

Pure SQL + Python, zero LLM calls. Exposes the five recall queries served by
the MCP server (``sm_search``, ``sm_recent``, ``sm_session``, ``sm_entity``,
``sm_open_loops``) with greedy maximal-marginal-relevance (MMR) result
diversification, a 50 KB response ceiling, and fail-open privacy-safe recall
telemetry.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from functools import cmp_to_key
from pathlib import Path

from . import schema, telemetry
from .norm_key import jaccard, token_set

POOL_FACTOR = 5
POOL_MAX = 100
COLLAPSE_AT = 0.8
MAX_SERIALIZED_BYTES = 50 * 1024

_REL = re.compile(r"^(\d+)\s*([dwmy])$", re.IGNORECASE)
_DAYS = {"d": 1, "w": 7, "m": 30, "y": 365}

_QUERY_STOP = frozenset(
    (
        "a an the and or but of to in on at for with by from as is are was "
        "were be been it its this that these those i you he she we they how what when where why "
        "do does did not no can could should would will"
    ).split()
)


def query_terms(raw: str | None) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(raw or "").lower())
    seen: dict[str, None] = {}
    for term in cleaned.split():
        if len(term) >= 2 and term not in _QUERY_STOP:
            seen.setdefault(term, None)
    return list(seen)


def fts_query(raw: str | None) -> str | None:
    terms = query_terms(raw)
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


def parse_when(value: str | None, now: datetime | None = None) -> str | None:
    if not value:
        return None
    ref = now or datetime.now(timezone.utc)
    m = _REL.match(str(value).strip())
    if m:
        delta = timedelta(days=int(m.group(1)) * _DAYS[m.group(2).lower()])
        return (ref - delta).astimezone(timezone.utc).isoformat()
    return str(value)


def bounded_body(container: dict, key: str, max_bytes: int = MAX_SERIALIZED_BYTES) -> dict:
    """Shed trailing items from ``container[key]`` if serialized JSON > ``max_bytes``."""
    body = dict(container)
    items = body.get(key)
    if isinstance(items, list):
        body[key] = list(items)
        while body[key] and len(json.dumps(body, ensure_ascii=False).encode("utf-8")) > max_bytes:
            body[key].pop()
            body["truncated"] = True
    return body


def _cmp_base(a: dict, b: dict) -> int:
    if a["type"] != b["type"]:
        return -1 if a["type"] == "fact" else 1
    if a["score"] != b["score"]:
        return -1 if a["score"] < b["score"] else 1
    ats = str(a.get("ts") or "")
    bts = str(b.get("ts") or "")
    if bts != ats:
        return -1 if bts < ats else 1
    return (a.get("_id") or 0) - (b.get("_id") or 0)


def _better_candidate(c: dict, best: dict) -> bool:
    if c["gain"] != best["gain"]:
        return c["gain"] > best["gain"]
    if c["rel"] != best["rel"]:
        return c["rel"] > best["rel"]
    ct = 0 if c["row"]["type"] == "fact" else 1
    bt = 0 if best["row"]["type"] == "fact" else 1
    if ct != bt:
        return ct < bt
    cts = str(c["row"].get("ts") or "")
    bts = str(best["row"].get("ts") or "")
    if cts != bts:
        return cts > bts
    return (c["row"].get("_id") or 0) < (best["row"].get("_id") or 0)


def diversify_selection(
    pool: list[dict], limit: int, *, collapse_at: float = COLLAPSE_AT
) -> tuple[list[dict], int]:
    """Greedy MMR selection over BM25 candidates; collapses Jaccard >= ``collapse_at``."""
    cands = [
        {"row": row, "rel": max(0.0, -float(row["score"])), "tok": token_set(row["text"]), "gain": 0.0}
        for row in pool
    ]
    selected: list[dict] = []
    selected_toks: list[frozenset[str]] = []
    collapsed = 0
    remaining = cands

    while len(selected) < limit and remaining:
        survivors: list[dict] = []
        best: dict | None = None
        for cand in remaining:
            max_j = 0.0
            for prev_tok in selected_toks:
                j = jaccard(cand["tok"], prev_tok)
                if j > max_j:
                    max_j = j
                if max_j >= collapse_at:
                    break
            if max_j >= collapse_at:
                collapsed += 1
                continue
            cand["gain"] = cand["rel"] * (1.0 - max_j)
            survivors.append(cand)
            if best is None or _better_candidate(cand, best):
                best = cand
        if best is None:
            break
        selected.append(best["row"])
        selected_toks.append(best["tok"])
        remaining = [c for c in survivors if c is not best]

    return selected, collapsed


def _strip_internal(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "_id"}


class SecondMindDB:
    """Read-only recall query interface over a Second Mind SQLite database."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        now: datetime | None = None,
        log: bool = True,
        telemetry_log: str | Path | None = None,
    ):
        self.path = Path(db_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Second Mind database not found: {self.path}")
        if log:
            self.conn = sqlite3.connect(str(self.path))
            self.conn.execute("PRAGMA busy_timeout=4000")
            self.conn.row_factory = sqlite3.Row
        else:
            self.conn = schema.connect_readonly(self.path)
        self._fixed_now = now
        self._log = log
        self._telemetry_log = telemetry_log

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> SecondMindDB:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _now(self) -> datetime:
        return self._fixed_now or datetime.now(timezone.utc)

    def _log_query(self, tool: str, args: dict, result_count: int) -> None:
        if not self._log:
            return
        try:
            self.conn.execute(
                "INSERT INTO query_log(ts, tool, args, result_count) VALUES(?,?,?,?)",
                (self._now().isoformat(), tool, json.dumps(args, sort_keys=True), result_count),
            )
            self.conn.commit()
        except sqlite3.Error:
            pass

    def _log_telemetry(self, **kwargs) -> None:
        if not self._log:
            return
        telemetry.append_mcp_telemetry(
            ts_day=self._now().date().isoformat(),
            log_path=self._telemetry_log,
            **kwargs,
        )

    def _provenance(self, fact_id: int) -> list[str]:
        return [
            r[0]
            for r in self.conn.execute(
                "SELECT DISTINCT session_id FROM provenance WHERE fact_id=? ORDER BY session_id ASC",
                (fact_id,),
            ).fetchall()
        ]

    def _prov_in_project(self, prov: list[str], project: str) -> bool:
        if not prov:
            return False
        marks = ",".join("?" * len(prov))
        row = self.conn.execute(
            f"SELECT 1 FROM sessions WHERE id IN ({marks}) AND project_dir=? LIMIT 1",
            (*prov, project),
        ).fetchone()
        return row is not None

    def search(
        self,
        *,
        query: str,
        kind: str | None = None,
        project: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 20,
        diversify: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        lim = max(1, min(20, int(limit or 20)))
        div = bool(diversify)
        log_args = {
            "query": query,
            "kind": kind,
            "project": project,
            "since": since,
            "until": until,
            "limit": lim,
            "diversify": div,
        }
        since_iso = parse_when(since, self._now())
        until_iso = parse_when(until, self._now())
        fq = fts_query(query)
        if not fq:
            self._log_query("sm_search", log_args, 0)
            self._log_telemetry(
                tool="sm_search",
                kind=kind,
                project=project,
                result_count=0,
                returned_fact_ids=[],
                collapsed_count=0,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                query=query if isinstance(query, str) else "",
            )
            return {"results": [], "collapsed_count": 0, "diversified": div}

        rows: list[dict] = []

        f_sql = [
            "SELECT f.id, f.text, f.kind, f.created_at AS ts, bm25(facts_fts) AS score",
            "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid",
            "WHERE facts_fts MATCH :query AND f.expired_at IS NULL",
        ]
        if kind:
            f_sql.append("AND f.kind = :kind")
        if since_iso:
            f_sql.append("AND f.created_at >= :since_iso")
        if until_iso:
            f_sql.append("AND f.created_at <= :until_iso")
        try:
            facts = self.conn.execute(
                " ".join(f_sql),
                {"query": fq, "kind": kind, "since_iso": since_iso, "until_iso": until_iso},
            ).fetchall()
        except sqlite3.OperationalError:
            facts = []

        for r in facts:
            prov = self._provenance(r["id"])
            if project and not self._prov_in_project(prov, project):
                continue
            rows.append(
                {
                    "type": "fact",
                    "text": r["text"],
                    "score": r["score"],
                    "kind": r["kind"],
                    "session_id": prov[0] if prov else None,
                    "ts": r["ts"],
                    "provenance": prov,
                    "_id": r["id"],
                }
            )

        if not kind:
            m_sql = [
                "SELECT m.id, m.text, m.session_id, m.ts, bm25(messages_fts) AS score, s.project_dir",
                "FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid",
                "LEFT JOIN sessions s ON s.id = m.session_id",
                "WHERE messages_fts MATCH :query",
            ]
            if project:
                m_sql.append("AND s.project_dir = :project")
            if since_iso:
                m_sql.append("AND m.ts >= :since_iso")
            if until_iso:
                m_sql.append("AND m.ts <= :until_iso")
            try:
                msgs = self.conn.execute(
                    " ".join(m_sql),
                    {"query": fq, "project": project, "since_iso": since_iso, "until_iso": until_iso},
                ).fetchall()
            except sqlite3.OperationalError:
                msgs = []
            for r in msgs:
                rows.append(
                    {
                        "type": "message",
                        "text": r["text"],
                        "score": r["score"],
                        "session_id": r["session_id"],
                        "ts": r["ts"],
                        "provenance": [r["session_id"]],
                        "_id": r["id"],
                    }
                )

        rows.sort(key=cmp_to_key(_cmp_base))
        if div:
            pool = rows[: min(POOL_FACTOR * lim, POOL_MAX)]
            picked, collapsed = diversify_selection(pool, lim)
            picked.sort(key=cmp_to_key(_cmp_base))
        else:
            picked = rows[:lim]
            collapsed = 0

        returned_fact_ids = [r["_id"] for r in picked if r["type"] == "fact"]
        out_rows = [_strip_internal(r) for r in picked]
        self._log_query("sm_search", log_args, len(out_rows))
        self._log_telemetry(
            tool="sm_search",
            kind=kind,
            project=project,
            result_count=len(out_rows),
            returned_fact_ids=returned_fact_ids,
            collapsed_count=collapsed,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            query=query if isinstance(query, str) else "",
        )
        return bounded_body(
            {"results": out_rows, "collapsed_count": collapsed, "diversified": div},
            "results",
        )

    def recent(self, *, days: int = 7, kind: str | None = None, limit: int = 20) -> dict:
        t0 = time.perf_counter()
        days_val = max(1, int(days or 7))
        lim = max(1, min(50, int(limit or 20)))
        since_iso = (self._now() - timedelta(days=days_val)).astimezone(timezone.utc).isoformat()
        sql = [
            "SELECT id, kind, text, created_at AS ts FROM facts",
            "WHERE expired_at IS NULL AND created_at >= :since_iso",
        ]
        if kind:
            sql.append("AND kind = :kind")
        sql.append("ORDER BY created_at DESC, id ASC")
        facts = self.conn.execute(" ".join(sql), {"since_iso": since_iso, "kind": kind}).fetchall()
        total = len(facts)
        sliced = facts[:lim]
        out_rows = [
            {"kind": f["kind"], "text": f["text"], "ts": f["ts"], "provenance": self._provenance(f["id"])}
            for f in sliced
        ]
        body: dict = {"results": out_rows}
        if total > lim:
            body["total_count"] = total
        self._log_query("sm_recent", {"days": days_val, "kind": kind, "limit": lim}, len(out_rows))
        self._log_telemetry(
            tool="sm_recent",
            kind=kind,
            result_count=len(out_rows),
            returned_fact_ids=[f["id"] for f in sliced],
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return bounded_body(body, "results")

    def session(self, *, id: str, full: bool = False, offset: int = 0) -> dict | None:
        t0 = time.perf_counter()
        s = self.conn.execute(
            "SELECT id, project_dir, summary, started_at, ended_at FROM sessions WHERE id=?",
            (id,),
        ).fetchone()
        if s is None:
            self._log_query("sm_session", {"id": id, "full": full}, 0)
            self._log_telemetry(
                tool="sm_session",
                result_count=0,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return None
        if full:
            rows = self.conn.execute(
                "SELECT role, kind, ts, text FROM messages WHERE session_id=? ORDER BY id LIMIT 200 OFFSET ?",
                (id, max(0, int(offset or 0))),
            ).fetchall()
            messages = [dict(r) for r in rows]
        else:
            first = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT role, kind, ts, text FROM messages WHERE session_id=? ORDER BY id LIMIT 10",
                    (id,),
                ).fetchall()
            ]
            last = [
                dict(r)
                for r in reversed(
                    self.conn.execute(
                        "SELECT role, kind, ts, text FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 10",
                        (id,),
                    ).fetchall()
                )
            ]
            messages = {"first": first, "last": last}
        out = {
            "id": s["id"],
            "project": s["project_dir"],
            "summary": s["summary"],
            "started_at": s["started_at"],
            "ended_at": s["ended_at"],
            "messages": messages,
        }
        self._log_query("sm_session", {"id": id, "full": full, "offset": offset}, 1)
        self._log_telemetry(
            tool="sm_session",
            project=s["project_dir"],
            result_count=1,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return out

    def entity(self, *, name: str) -> dict | None:
        t0 = time.perf_counter()
        ent = self.conn.execute(
            "SELECT id, name, type FROM entities WHERE name=? COLLATE NOCASE", (name,)
        ).fetchone()
        if ent is None:
            self._log_query("sm_entity", {"name": name}, 0)
            self._log_telemetry(
                tool="sm_entity",
                result_count=0,
                query=name if isinstance(name, str) else None,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return None
        facts = self.conn.execute(
            "SELECT f.id, f.kind, f.text, f.created_at AS ts FROM facts f "
            "JOIN mentions mn ON mn.fact_id = f.id "
            "WHERE mn.entity_id=? AND f.expired_at IS NULL "
            "ORDER BY f.created_at DESC, f.id ASC",
            (ent["id"],),
        ).fetchall()
        total = len(facts)
        capped = facts[:20]
        sessions: set[str] = set()
        fact_out = []
        for f in capped:
            prov = self._provenance(f["id"])
            sessions.update(prov)
            fact_out.append(
                {"kind": f["kind"], "text": f["text"], "ts": f["ts"], "provenance": prov}
            )
        out: dict = {
            "entity": {"name": ent["name"], "type": ent["type"]},
            "facts": fact_out,
            "sessions": sorted(sessions),
        }
        if total > 20:
            out["total_count"] = total
        self._log_query("sm_entity", {"name": name}, len(fact_out))
        self._log_telemetry(
            tool="sm_entity",
            result_count=len(fact_out),
            returned_fact_ids=[f["id"] for f in capped],
            query=name if isinstance(name, str) else None,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return bounded_body(out, "facts")

    def open_loops(self, *, project: str | None = None, limit: int = 20) -> dict:
        t0 = time.perf_counter()
        lim = max(1, min(50, int(limit or 20)))
        facts = self.conn.execute(
            "SELECT id, text, created_at AS ts FROM facts "
            "WHERE kind='open_loop' AND expired_at IS NULL ORDER BY created_at DESC, id ASC"
        ).fetchall()
        rows = []
        for f in facts:
            prov = self._provenance(f["id"])
            if project and not self._prov_in_project(prov, project):
                continue
            rows.append({"_id": f["id"], "text": f["text"], "ts": f["ts"], "provenance": prov})
        total = len(rows)
        sliced = rows[:lim]
        out_rows = [_strip_internal(r) for r in sliced]
        body: dict = {"results": out_rows}
        if total > lim:
            body["total_count"] = total
        self._log_query("sm_open_loops", {"project": project, "limit": lim}, len(out_rows))
        self._log_telemetry(
            tool="sm_open_loops",
            kind="open_loop",
            project=project,
            result_count=len(out_rows),
            returned_fact_ids=[r["_id"] for r in sliced],
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return bounded_body(body, "results")
