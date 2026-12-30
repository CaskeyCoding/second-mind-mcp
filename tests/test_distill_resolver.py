"""Tests for chunking, low-info filtering, distiller orchestration, and deterministic resolver."""
from __future__ import annotations

import json
import sqlite3

import pytest

from second_mind import chunker, distill, ingest, norm_key, resolver, schema


def test_norm_key_block_key_and_jaccard():
    a = "Chose SQLite over a graph database for the local memory store"
    b = "Decided on SQLite instead of a graph database for the store"
    assert norm_key.block_key(a) == "chose sqlite graph database"
    j = norm_key.jaccard(norm_key.token_set(a), norm_key.token_set(b))
    assert 0.4 < j < 0.7
    assert norm_key.jaccard(frozenset(), norm_key.token_set(a)) == 0.0


def test_chunker_truncation_and_low_info_filter():
    big = {"role": "user", "kind": "message", "text": "x" * 500}
    trunc = chunker.truncate_message(big, max_chars=100)
    assert "truncated by chunker" in trunc["text"]
    assert len(trunc["text"]) < 200

    tool_only = [{"role": "tool", "kind": "tool_result", "text": "ok " * 50}]
    assert chunker.low_info_reason(tool_only) == "tool_result_dominant"

    repetitive = [{"role": "user", "kind": "message", "text": "heartbeat tick " * 100}]
    assert chunker.low_info_reason(repetitive) == "low_token_diversity"

    meaningful = [
        {
            "role": "user",
            "kind": "message",
            "text": "Decided to deploy acme-api with SQLite WAL mode and strict schema checks.",
        }
    ]
    assert chunker.low_info_reason(meaningful) is None


def test_distill_and_resolver_lifecycle(tmp_path, fixtures_archive):
    db = tmp_path / "sm.db"
    ingest.ingest(db, fixtures_archive)

    def fake_runner(_prompt, chunk_text, _model):
        if "SQLite WAL" in chunk_text:
            return json.dumps(
                {
                    "facts": [
                        {
                            "kind": "decision",
                            "text": "Use SQLite WAL mode for acme-api local caching.",
                            "entities": ["acme-api", "SQLite"],
                        },
                        {
                            "kind": "open_loop",
                            "text": "Add connection pooling tests for acme-api.",
                            "entities": ["acme-api"],
                        },
                    ],
                    "summary_note": "Configured WAL mode.",
                }
            )
        return json.dumps({"facts": [], "summary_note": "Routine session."})

    res = distill.run(
        db,
        runner=fake_runner,
        now="2026-10-27T12:00:00Z",
        low_info_compression_floor=0,
    )
    assert res["sessions"] == 5
    assert res["failures"] == []
    assert res["resolve"]["inserted"] == 2

    conn = sqlite3.connect(db)
    # Cross-kind open-loop closure: a newer fact sharing norm_key closes the open_loop
    loop_nk = norm_key.norm_key("Add connection pooling tests for acme-api.")
    conn.execute(
        "INSERT INTO candidates(session_id, kind, text, norm_key, index_keys, entities, extracted_at, status) "
        "VALUES('s-later', 'fact', 'Add connection pooling tests for acme-api.', ?, 'acme-api', '[]', '2026-10-28T10:00:00Z', 'pending')",
        (loop_nk,),
    )
    conn.execute(
        "INSERT INTO sessions(id, project_dir, path, started_at, ended_at) "
        "VALUES('s-later', 'acme-api', 'p/later.jsonl', '2026-10-28T09:00:00Z', '2026-10-28T10:00:00Z')"
    )
    conn.commit()
    res2 = resolver.resolve(conn, now="2026-10-28T12:00:00Z")
    assert res2["loops_closed"] == 1

    # Calendar expiry via expires_on
    conn.execute(
        "INSERT INTO candidates(session_id, kind, text, norm_key, index_keys, entities, extracted_at, status, expires_on) "
        "VALUES('s-later', 'fact', 'Temporary freeze on schema edits until Halloween.', 'temporary freeze schema edits', '', '[]', '2026-10-28T10:00:00Z', 'pending', '2026-10-31')"
    )
    conn.commit()
    resolver.resolve(conn, now="2026-10-29T12:00:00Z")
    res_exp = resolver.resolve(conn, now="2026-11-01T12:00:00Z")
    assert res_exp["facts_expired"] == 1
    conn.close()


def test_deterministic_contradiction_detection_and_tripwire(tmp_path):
    db = tmp_path / "contra.db"
    conn = schema.connect(db)
    schema.create_schema(conn)
    conn.execute(
        "INSERT INTO sessions(id, project_dir, path, started_at, ended_at) "
        "VALUES('s1', 'acme-api', 'a', '2026-10-01T00:00:00Z', '2026-10-01T01:00:00Z'), "
        "('s2', 'acme-api', 'b', '2026-10-10T00:00:00Z', '2026-10-10T01:00:00Z')"
    )
    conn.execute(
        "INSERT INTO candidates(session_id, kind, text, norm_key, index_keys, entities, extracted_at, status) "
        "VALUES('s1', 'fact', 'acme-api retry cap is 3 attempts', 'acme api retry cap 3', '', '[]', '2026-10-01T01:00:00Z', 'pending'), "
        "('s2', 'fact', 'acme-api retry cap is 5 attempts', 'acme api retry cap 5', '', '[]', '2026-10-10T01:00:00Z', 'pending')"
    )
    conn.commit()
    res = resolver.resolve(conn, now="2026-10-11T00:00:00Z")
    assert res["proposed"] == 1

    # Committed mode with ceiling=0 triggers rollback tripwire
    conn.execute("DELETE FROM contradictions")
    conn.commit()
    with pytest.raises(resolver.ResolverTripwire):
        resolver.detect_contradictions(conn, now="2026-10-11T00:00:00Z", shadow=False, ceiling=0)
    active_count = conn.execute(
        "SELECT COUNT(*) FROM facts WHERE kind='fact' AND expired_at IS NULL"
    ).fetchone()[0]
    assert active_count == 2
    conn.close()
