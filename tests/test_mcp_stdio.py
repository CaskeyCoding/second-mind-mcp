"""End-to-end stdio MCP protocol tests for second-mind-mcp."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from second_mind import ingest, note, query, schema


def _rpc(proc: subprocess.Popen, payload: dict) -> dict:
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "MCP server closed stdout unexpectedly"
    return json.loads(line)


def test_mcp_stdio_all_five_tools_and_note_roundtrip(tmp_path, fixtures_archive):
    db = tmp_path / "mcp-test.db"
    tlog = tmp_path / "telemetry.jsonl"
    ingest.ingest(db, fixtures_archive)

    # Capture a decision and an open loop via sm-note
    assert (
        note.main(
            [
                "--db",
                str(db),
                "--kind",
                "decision",
                "--session",
                "s-mcp",
                "--entities",
                "AuroraDB,SQLite",
                "--text",
                "Use SQLite FTS5 instead of AuroraDB for zero-dependency local recall.",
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
                "open_loop",
                "--session",
                "s-mcp",
                "--text",
                "Benchmark FTS5 recall latency at 100k facts.",
                "--no-digest",
            ]
        )
        == 0
    )

    env = dict(os.environ)
    env["SECOND_MIND_DB"] = str(db)
    env["SM_TELEMETRY_LOG"] = str(tlog)

    proc = subprocess.Popen(
        [sys.executable, "-m", "second_mind.mcp_server", "--db", str(db), "--telemetry-log", str(tlog)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        init = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
        )
        assert init["result"]["serverInfo"]["name"] == "second-mind-mcp"

        # Notification must not emit a response
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        tools_resp = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = sorted(t["name"] for t in tools_resp["result"]["tools"])
        assert tool_names == ["sm_entity", "sm_open_loops", "sm_recent", "sm_search", "sm_session"]

        # sm_search
        s_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "sm_search", "arguments": {"query": "AuroraDB SQLite"}},
            },
        )
        s_data = json.loads(s_resp["result"]["content"][0]["text"])
        assert s_data["diversified"] is True
        assert s_data["results"][0]["type"] == "fact"
        assert "AuroraDB" in s_data["results"][0]["text"]

        # sm_recent
        r_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "sm_recent", "arguments": {"days": 7}},
            },
        )
        r_data = json.loads(r_resp["result"]["content"][0]["text"])
        assert len(r_data["results"]) == 2

        # sm_open_loops
        l_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "sm_open_loops", "arguments": {}},
            },
        )
        l_data = json.loads(l_resp["result"]["content"][0]["text"])
        assert len(l_data["results"]) == 1
        assert "Benchmark FTS5" in l_data["results"][0]["text"]

        # sm_entity
        e_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "sm_entity", "arguments": {"name": "auroradb"}},
            },
        )
        e_data = json.loads(e_resp["result"]["content"][0]["text"])
        assert e_data["entity"]["name"] == "AuroraDB"
        assert len(e_data["facts"]) == 1

        # sm_session
        sess_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "sm_session", "arguments": {"id": "codex-parent-01"}},
            },
        )
        sess_data = json.loads(sess_resp["result"]["content"][0]["text"])
        assert sess_data["id"] == "codex-parent-01"
        assert "first" in sess_data["messages"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
        stderr_out = proc.stderr.read()
        assert stderr_out == ""


def test_mmr_diversification_collapses_near_duplicates():
    pool = [
        {"type": "fact", "text": "Primary workstation uses SQLite WAL mode", "score": -10.0, "ts": "2026-10-27", "_id": 1},
        {"type": "fact", "text": "Primary workstation uses SQLite WAL mode!", "score": -9.9, "ts": "2026-10-26", "_id": 2},
        {"type": "fact", "text": "Staging server runs Postgres 16 with read replicas", "score": -5.0, "ts": "2026-10-25", "_id": 3},
    ]
    picked, collapsed = query.diversify_selection(pool, limit=5)
    assert collapsed == 1
    assert len(picked) == 2
    assert {r["_id"] for r in picked} == {1, 3}


def test_bounded_body_enforces_byte_cap():
    items = [{"text": "x" * 200} for _ in range(20)]
    out = query.bounded_body({"results": items}, "results", max_bytes=1024)
    assert out["truncated"] is True
    assert len(json.dumps(out).encode("utf-8")) <= 1024
