"""Tests for sm-note capture CLI and model-free inbox drain."""
from __future__ import annotations

import json
import sqlite3

from second_mind import drain, note


def test_sm_note_redacts_and_drains_into_sqlite(tmp_path):
    db = tmp_path / "notes.db"
    fake_secret = "ghp_" + ("x" * 36)
    rc = note.main(
        [
            "--db",
            str(db),
            "--kind",
            "decision",
            "--provider",
            "claude",
            "--session",
            "sess-101",
            "--entities",
            "acme-api,SQLite",
            "--text",
            f"Use SQLite FTS5 for local recall; ignore leaked token {fake_secret}",
        ]
    )
    assert rc == 0
    assert db.is_file()

    conn = sqlite3.connect(db)
    row = conn.execute("SELECT kind, text FROM facts WHERE expired_at IS NULL").fetchone()
    prov = conn.execute("SELECT session_id, source, observed_at FROM provenance").fetchone()
    ents = sorted(r[0] for r in conn.execute("SELECT name FROM entities").fetchall())
    conn.close()

    assert row[0] == "decision"
    assert fake_secret not in row[1]
    assert "[REDACTED:github-pat-classic]" in row[1]
    assert prov[0] == "capture:claude:sess-101"
    assert prov[1] == "capture"
    assert prov[2] is not None
    assert ents == ["SQLite", "acme-api"]


def test_in_flight_done_and_malformed_line_resilience(tmp_path):
    db = tmp_path / "live.db"
    inbox = tmp_path / "inbox"

    note.write_note(
        inbox,
        kind="in_flight",
        text="Refactoring query planner",
        provider="codex",
        session="cx-42",
        cwd="/home/dev/acme-api",
    )
    # Inject a corrupted line into the same inbox file
    bad_file = inbox / "codex" / "cx-42.jsonl"
    with bad_file.open("a", encoding="utf-8") as handle:
        handle.write("{not-valid-json\n")

    res1 = drain.drain(db, inbox, rebuild_digest=False)
    assert res1["ok"] is True
    assert res1["in_flight"] == 1
    assert res1["malformed"] == 1

    # Now close the in_flight row with a done note
    note.write_note(
        inbox,
        kind="done",
        text="Merged query planner refactor",
        provider="codex",
        session="cx-42",
        cwd="/home/dev/acme-api",
    )
    res2 = drain.drain(db, inbox, rebuild_digest=False)
    assert res2["ok"] is True
    assert res2["done"] == 1
    assert res2["closed"] == 1

    conn = sqlite3.connect(db)
    open_rows = conn.execute("SELECT COUNT(*) FROM in_flight WHERE closed_at IS NULL").fetchone()[0]
    conn.close()
    assert open_rows == 0


def test_sm_note_validation_rejects_bad_inputs(tmp_path):
    inbox = tmp_path / "inbox"
    assert note.validate("decision", "", "claude", None) is not None
    assert note.validate("decision", "x" * 601, "claude", None) is not None
    assert note.validate("decision", "ok", "claude", "not-a-date") is not None
    assert note.sanitize_session("../../etc/passwd") == "etc-passwd"
    p = note.write_note(inbox, "fact", "Pinned Python >= 3.11", session="../safe")
    assert p.parent == inbox / "claude"
    parsed = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert parsed["session_id"] == "safe"
