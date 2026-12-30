"""Tests for prefix-cache-deterministic digests, hook sanitization, and recall ROI."""
from __future__ import annotations

import json
import re
from datetime import date

from second_mind import digest, hooks, note, query, roi, telemetry


def test_digest_is_byte_identical_same_day_and_under_cap(tmp_path):
    db = tmp_path / "sm.db"
    assert (
        note.main(
            [
                "--db",
                str(db),
                "--kind",
                "decision",
                "--session",
                "s1",
                "--cwd",
                "/home/dev/acme-api",
                "--text",
                "Pin SQLite WAL mode across all workers.",
                "--no-digest",
            ]
        )
        == 0
    )
    assert (
        note.main(
            [
                "--db",
                str(db),
                "--kind",
                "in_flight",
                "--session",
                "s1",
                "--cwd",
                "/home/dev/acme-api",
                "--text",
                "Implementing retry jitter in acme-api",
                "--no-digest",
            ]
        )
        == 0
    )

    out1 = tmp_path / "d1"
    out2 = tmp_path / "d2"
    digest.build_digest(db, out1, now="2026-10-27T08:15:22Z")
    digest.build_digest(db, out2, now="2026-10-27T19:44:59Z")

    g1 = (out1 / "global.md").read_text(encoding="utf-8")
    g2 = (out2 / "global.md").read_text(encoding="utf-8")
    assert g1 == g2
    assert len(g1.encode("utf-8")) <= digest.SIZE_CAP
    # No wall-clock HH:MM or relative age tokens
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", g1)
    assert not re.search(r"\b\d+[smhd]\s+ago\b", g1)

    manifest = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == digest.MANIFEST_SCHEMA
    assert "global.md" in manifest["files"]


def test_hook_prefix_determinism_and_roi_overlap(tmp_path, monkeypatch):
    db = tmp_path / "sm.db"
    tlog = tmp_path / "recall-telemetry.jsonl"
    ddir = tmp_path / "digest"

    monkeypatch.setenv("SECOND_MIND_DIGEST_DIR", str(ddir))
    monkeypatch.setenv("SM_TELEMETRY_LOG", str(tlog))
    monkeypatch.setenv("SM_TELEMETRY_DAY", "2026-10-27")

    assert (
        note.main(
            [
                "--db",
                str(db),
                "--kind",
                "decision",
                "--session",
                "s-roi",
                "--text",
                "Cache-stable digests use UTC day buckets.",
                "--no-digest",
            ]
        )
        == 0
    )
    digest.build_digest(db, ddir, now="2026-10-27T09:00:00Z")

    # Invoke SessionStart twice on the same session & day -> byte-identical payload
    payload = {"hook_event_name": "SessionStart", "session_id": "s-roi", "cwd": "/home/dev/acme-api"}
    r1 = hooks.dispatch(payload)
    r2 = hooks.dispatch(payload)
    assert r1 is not None and r1 == r2
    ctx = r1["hookSpecificOutput"]["additionalContext"]
    assert ctx.startswith("# Second Mind recall\n\n")
    assert ctx.rstrip().endswith('sm-note --session s-roi --kind in_flight --text "..."')

    # Query the same fact over the query layer -> privacy-safe MCP telemetry logged
    with query.SecondMindDB(db, telemetry_log=tlog) as smdb:
        res = smdb.search(query="UTC day buckets")
        assert len(res["results"]) == 1

    # Ensure raw query text never leaked into telemetry JSONL
    raw_log = tlog.read_text(encoding="utf-8")
    assert "UTC day buckets" not in raw_log

    # Override ts_day on MCP record or verify ROI computation
    report = roi.compute_roi(tlog, since="30d", today=date(2026, 10, 27))
    assert report["status"] == "ok"
    assert report["hook_injections_total"] == 2
    assert report["prefix_determinism_rate"] == 1.0
    assert report["mcp_queries_total"] == 1
    assert report["injected_to_queried_overlap_count"] == 1


def test_sanitize_hook_context_scrubs_volatile_tokens():
    dirty = (
        "Generated 2026-10-27T14:22:09Z\n"
        "- claude, 5m ago: working on migration (updated 2h ago)\n"
    )
    clean = telemetry.sanitize_hook_context(dirty)
    assert "T14:22:09Z" not in clean
    assert "5m ago" not in clean
    assert "2h ago" not in clean
    assert "2026-10-27" in clean
