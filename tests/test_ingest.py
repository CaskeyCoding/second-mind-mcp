"""Multi-provider ingestion, rewrite safety, redaction, and snapshot tests."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3

from second_mind import ingest, schema


def test_multi_provider_ingest_and_idempotency(tmp_path, fixtures_archive):
    db = tmp_path / "second-mind.db"
    summary1 = ingest.ingest(db, fixtures_archive)
    assert summary1["reconcile_ok"] is True
    assert summary1["files_read"] == 5
    assert summary1["errors"] == 0

    # Second run reads zero new lines
    summary2 = ingest.ingest(db, fixtures_archive)
    assert summary2["files_read"] == 0
    assert summary2["new_lines"] == 0

    conn = sqlite3.connect(db)
    providers = dict(
        conn.execute("SELECT provider, COUNT(*) FROM sessions GROUP BY provider").fetchall()
    )
    assert providers == {"claude": 2, "codex": 2, "kimi": 1}

    child = conn.execute(
        "SELECT parent_session_id FROM sessions WHERE id='codex-child-01'"
    ).fetchone()
    assert child == ("codex-parent-01",)

    # Codex injected AGENTS.md context must be stored as meta (excluded from FTS)
    meta_rows = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id='codex-parent-01' AND kind='meta'"
    ).fetchone()[0]
    assert meta_rows >= 2

    # Kimi session_index workDir resolves cwd
    kimi_cwd = conn.execute(
        "SELECT cwd FROM sessions WHERE id='session_1111aaaa'"
    ).fetchone()[0]
    assert kimi_cwd == "/home/dev/acme-api"
    conn.close()


def test_ingest_redacts_secrets_and_caps_large_tool_results(tmp_path):
    archive = tmp_path / "archive" / "host-a" / "acme-api"
    archive.mkdir(parents=True)
    secret_tok = "sk-ant-" + ("z" * 28)
    big_blob = ("line-data " * 1400) + secret_tok
    line = json.dumps(
        {
            "type": "user",
            "uuid": "u-big",
            "timestamp": "2026-10-27T10:00:00Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": big_blob}],
            },
        }
    )
    (archive / "s-big.jsonl").write_text(line + "\n", encoding="utf-8")

    db = tmp_path / "test.db"
    summary = ingest.ingest(db, tmp_path / "archive")
    assert summary["redaction"].get("anthropic-key") == 1

    conn = sqlite3.connect(db)
    row = conn.execute("SELECT text, truncated, blob_sha256 FROM messages").fetchone()
    conn.close()
    assert row[1] == 1
    assert row[2] and len(row[2]) == 64
    assert secret_tok not in row[0]
    assert "[REDACTED:anthropic-key]" in row[0]


def test_rewrite_in_place_remedy_and_self_ingestion_guard(tmp_path):
    archive = tmp_path / "archive" / "host-a" / "acme-api"
    archive.mkdir(parents=True)
    fpath = archive / "s-rewrite.jsonl"
    rec1 = json.dumps(
        {
            "type": "user",
            "uuid": "u1",
            "timestamp": "2026-10-27T10:00:00Z",
            "message": {"role": "user", "content": "Initial draft line one"},
        }
    )
    rec2 = json.dumps(
        {
            "type": "assistant",
            "uuid": "a1",
            "timestamp": "2026-10-27T10:01:00Z",
            "message": {"role": "assistant", "content": "Second line appended"},
        }
    )
    fpath.write_text(rec1 + "\n" + rec2 + "\n", encoding="utf-8")

    # Add a distiller-prompt transcript that must be skipped by the guard
    distill_rec = json.dumps(
        {
            "type": "user",
            "uuid": "d1",
            "timestamp": "2026-10-27T10:02:00Z",
            "message": {
                "role": "user",
                "content": ingest.DISTILLER_PROMPT_MARKER + " Input: ...",
            },
        }
    )
    (archive / "s-distiller.jsonl").write_text(distill_rec + "\n", encoding="utf-8")

    db = tmp_path / "test.db"
    ingest.ingest(db, tmp_path / "archive")

    conn = sqlite3.connect(db)
    sids = [r[0] for r in conn.execute("SELECT id FROM sessions").fetchall()]
    assert len(sids) == 1  # distiller transcript was excluded
    conn.execute("UPDATE sessions SET distilled_at='2026-10-27T11:00:00Z'")
    conn.commit()
    conn.close()

    # Rewrite file shorter in place
    fpath.write_text(rec1 + "\n", encoding="utf-8")
    summary = ingest.ingest(db, tmp_path / "archive")
    assert summary["rewritten_files"] == ["host-a/acme-api/s-rewrite.jsonl"]
    assert summary["requeued_sessions"] == 1

    conn = sqlite3.connect(db)
    msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    distilled_at = conn.execute("SELECT distilled_at FROM sessions").fetchone()[0]
    conn.close()
    assert msg_count == 1
    assert distilled_at is None


def test_snapshot_providers_copies_live_roots(tmp_path):
    claude_live = tmp_path / "live-claude" / "acme-api"
    codex_live = tmp_path / "live-codex" / "sessions" / "2026" / "10" / "27"
    kimi_live = tmp_path / "live-kimi" / "sessions" / "wd_acme_1234" / "session_aaaa" / "agents" / "main"
    claude_live.mkdir(parents=True)
    codex_live.mkdir(parents=True)
    kimi_live.mkdir(parents=True)

    (claude_live / "c1.jsonl").write_text('{"type":"user","content":"hi"}\n', encoding="utf-8")
    (codex_live / "rollout-1.jsonl").write_text(
        '{"timestamp":"2026-10-27T00:00:00Z","type":"session_meta","payload":{"id":"x1"}}\n',
        encoding="utf-8",
    )
    (kimi_live / "wire.jsonl").write_text('{"type":"metadata","created_at":1793016000000}\n', encoding="utf-8")

    archive = tmp_path / "raw-archive"
    sync = ingest.snapshot_providers(
        archive,
        claude_dir=tmp_path / "live-claude",
        codex_dir=tmp_path / "live-codex" / "sessions",
        kimi_dir=tmp_path / "live-kimi" / "sessions",
        host="devbox",
    )
    assert sync["claude"]["copied"] == 1
    assert sync["codex"]["copied"] == 1
    assert sync["kimi"]["copied"] == 1
    assert (archive / "devbox" / "acme-api" / "c1.jsonl").is_file()
    assert (archive / "devbox" / "codex" / "sessions" / "2026" / "10" / "27" / "rollout-1.jsonl").is_file()
    assert (
        archive / "devbox" / "kimi" / "sessions" / "wd_acme_1234" / "session_aaaa" / "agents" / "main" / "wire.jsonl"
    ).is_file()
