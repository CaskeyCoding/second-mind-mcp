# second-mind-mcp

[![CI](https://github.com/CaskeyCoding/second-mind-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/CaskeyCoding/second-mind-mcp/actions/workflows/ci.yml)
[![Release: v0.1.0](https://img.shields.io/github/v/release/CaskeyCoding/second-mind-mcp)](https://github.com/CaskeyCoding/second-mind-mcp/releases/tag/v0.1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Glama MCP](https://glama.ai/mcp/servers/CaskeyCoding/second-mind-mcp/badges/score.svg)](https://glama.ai/mcp/servers/CaskeyCoding/second-mind-mcp)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-caskeycoding-second-mind-mcp-95e4e97f/badge.svg)](https://www.tensorblock.co/mcp/servers/github-caskeycoding-second-mind-mcp-95e4e97f)

**Local-first persistent memory for coding agent transcripts, before 30-day cleanup deletes them.**

Claude Code deletes local session transcripts after 30 days by default (`cleanupPeriodDays`). Codex CLI and Kimi Code CLI scatter session logs across separate directories. When those transcripts disappear, every architecture decision, open loop, constraint, and hard-won debugging fix disappears with them.

**`second-mind-mcp`** archives transcripts locally across **Claude Code**, **Codex CLI**, and **Kimi Code CLI**, scrubs secrets and PII *before* anything hits SQLite, distills conversations into structured facts/decisions/open loops/entities with deterministic conflict resolution, generates prefix-cache-safe recall digests, and exposes a **read-only stdio MCP server** with zero external runtime dependencies.

- **MCP overview:** [caskeycoding.com/mcp](https://caskeycoding.com/mcp)
- **Solo-fleet engineering guide:** [caskeycoding.com/guides/solo-fleet](https://caskeycoding.com/guides/solo-fleet)

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Local Agent Transcripts"]
        CC["Claude Code (~/.claude/projects)"]
        CX["Codex CLI (~/.codex/sessions)"]
        KM["Kimi Code CLI (~/.kimi/sessions)"]
        NOTE["sm-note (In-Session Capture)"]
    end

    subgraph Pipeline["Local Pipeline (~/.second-mind)"]
        ING["second-mind-ingest\nSnapshot + Byte Cursor + Redact"]
        DB[("SQLite + FTS5\nsecond-mind.db")]
        DIST["second-mind-distill\nChunk + Low-Info Filter + Resolve"]
        DIG["second-mind-digest\n4 KB Cache-Safe Digests"]
    end

    subgraph Recall["Read-Only Recall & Telemetry"]
        MCP["second-mind-mcp (stdio)\nsm_search · sm_recent · sm_open_loops\nsm_entity · sm_session"]
        ROI["second-mind-roi\nCache Determinism & Recall ROI"]
    end

    CC --> ING
    CX --> ING
    KM --> ING
    ING --> DB
    NOTE --> DB
    DB --> DIST --> DB
    DB --> DIG
    DB --> MCP
    DIG --> ROI
    MCP --> ROI
```

---

## 30-Second Quickstart

### 1. Archive & index your existing transcripts (or capture a note right now)

```bash
# Snapshot Claude Code, Codex CLI, and Kimi Code CLI transcripts and index into ~/.second-mind/second-mind.db
uvx second-mind-mcp --help
uvx --from second-mind-mcp second-mind-ingest --sync

# Or capture an architecture decision immediately (zero LLM calls, instant FTS5 recall)
uvx --from second-mind-mcp sm-note \
  --kind decision \
  --entities "SQLite,FTS5" \
  --text "Use local SQLite WAL + FTS5 for cross-agent memory with zero cloud services."
```

### 2. Connect the read-only MCP server

#### Claude Code (`~/.claude.json` or `.mcp.json`)

```json
{
  "mcpServers": {
    "second-mind": {
      "command": "uvx",
      "args": ["second-mind-mcp"]
    }
  }
}
```

#### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.second-mind]
command = "uvx"
args = ["second-mind-mcp"]
```

#### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "second-mind": {
      "command": "uvx",
      "args": ["second-mind-mcp"]
    }
  }
}
```

> **Installing from GitHub before PyPI publication:** replace `"args": ["second-mind-mcp"]` with `"args": ["--from", "git+https://github.com/CaskeyCoding/second-mind-mcp", "second-mind-mcp"]`, or install locally with `pip install .`.

If this server is useful in your agent workflow, star [CaskeyCoding/second-mind-mcp](https://github.com/CaskeyCoding/second-mind-mcp) on GitHub to bookmark updates.

---

## MCP Tools (Read-Only)

All five tools are read-only (`readOnlyHint: true`, zero LLM calls at query time) and enforce a 50 KB response cap:

| Tool | Purpose |
| :--- | :--- |
| `sm_search` | Full-text BM25 search over distilled facts and raw messages (facts rank above messages), with relative time filters (`7d`, `3w`, `2m`) and greedy MMR diversification (`diversify=true`) so near-duplicate restatements do not crowd out distinct results. |
| `sm_recent` | Active facts recorded in the last `days` (default `7`), newest first, with optional `kind` filter (`fact`, `decision`, `open_loop`, `preference`). |
| `sm_open_loops` | Active open-loop items (pending work, unanswered questions, open gates), optionally filtered by `project`. |
| `sm_entity` | Case-insensitive entity lookup returning the most recent active facts mentioning that entity plus provenance session IDs. |
| `sm_session` | Session summary, timestamps, project, and first/last 10 messages (or paginated full history with `full=true`, `offset=...`). |

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `second-mind-mcp` | Run the read-only stdio MCP server (`--db`, `--readonly`, `--telemetry-log`). |
| `second-mind-ingest` | Copy live transcripts (`--sync`) and incrementally ingest into SQLite with redaction and reconciliation. |
| `second-mind-distill` | Chunk undistilled sessions, skip low-information tool noise, extract candidates, and run deterministic resolution. |
| `sm-note` | Capture a redacted `decision`, `open_loop`, `fact`, `preference`, `in_flight`, or `done` note directly into SQLite (or `--inbox-only`). |
| `second-mind-digest` | Build 4 KB byte-budgeted, prefix-cache-deterministic markdown digests (`global.md` + per-project digests + `manifest.json`). |
| `second-mind-drain` | Drain queued `inbox/` JSONL notes into SQLite and rebuild digests with zero LLM calls. |
| `second-mind-roi` | Summarize recall ROI, injected token volume, injected-to-queried fact overlap, and prefix-cache determinism rate. |

---

## Cross-Platform Configuration

All paths default to standard user-home directories on **macOS**, **Linux**, and **Windows** and can be overridden with environment variables:

| Environment Variable | Default |
| :--- | :--- |
| `SECOND_MIND_HOME` | `~/.second-mind` |
| `SECOND_MIND_DB` | `$SECOND_MIND_HOME/second-mind.db` |
| `SECOND_MIND_ARCHIVE` | `$SECOND_MIND_HOME/raw-archive` |
| `SECOND_MIND_INBOX` | `$SECOND_MIND_HOME/inbox` |
| `SECOND_MIND_DIGEST_DIR` | `$SECOND_MIND_HOME/digest` |
| `SM_TELEMETRY_LOG` | `$SECOND_MIND_HOME/logs/recall-telemetry.jsonl` |
| `SECOND_MIND_CLAUDE_ROOT` | `~/.claude/projects` |
| `SECOND_MIND_CODEX_ROOT` | `~/.codex/sessions` |
| `SECOND_MIND_KIMI_ROOT` | `~/.kimi/sessions` |

---

## Prefix-Cache Determinism & Recall ROI

Injecting timestamps like `2026-10-27T14:22:09Z` or relative ages like `5m ago` into session-start prompts busts LLM prompt-prefix caches on every turn.

`second-mind-mcp` enforces cache stability by design:
- Digests (`second-mind-digest`) use **day-bucketed `YYYY-MM-DD` dates** and deterministic tie-breakers so same-day builds are **byte-identical**.
- Hook injectors (`second_mind.hooks`) scrub wall-clock times and relative ages and place per-session reminders strictly at the **tail** of injected context.
- Privacy-safe, fail-open telemetry (`sm-recall-telemetry.v1`) records payload SHA-256 hashes, approximate token counts, fact IDs, and 12-char query SHA-256 fingerprints, **never** raw query text, fact content, or secrets, so `second-mind-roi` can measure prefix determinism rate and recall overlap locally.

---

## Local-First Privacy & Redaction Guarantees

- **Zero external runtime dependencies**: Pure Python 3.11+ standard library (`sqlite3` + FTS5). No vector DB server, no Docker container, no telemetry phone-home.
- **Redact before storage**: Every transcript line and `sm-note` capture passes through 21 ordered secret & PII redaction rules (PEM/PGP private keys, Anthropic/OpenAI/AWS/GitHub/Slack/Google keys, JWTs, Bearer headers, connection-string passwords, generic secret assignments, emails, US phones, US street addresses) *before* blob capping or SQLite insertion.
- **Self-ingestion protection**: Distiller subprocesses run in an isolated `.distill-cwd` directory and are double-guarded by directory + opening-prompt checks so distillation transcripts never feed back into memory.
- **Deterministic resolution**: LLMs only propose candidate extractions. Deduplication, supersession, open-loop closure, expiry, and contradiction auditing are 100% deterministic SQL/Python.

---

## Directory Listings

- **Glama:** [glama.ai/mcp/servers/CaskeyCoding/second-mind-mcp](https://glama.ai/mcp/servers/CaskeyCoding/second-mind-mcp) - browse the five read-only tool schemas, check the server quality score, or test tool introspection online with [MCP Inspector](https://glama.ai/mcp/inspector).
- **TensorBlock MCP Index:** [tensorblock.co/mcp/servers/github-caskeycoding-second-mind-mcp-95e4e97f](https://www.tensorblock.co/mcp/servers/github-caskeycoding-second-mind-mcp-95e4e97f) - indexed package metadata and install reference.
- **Documentation & Guide:** [caskeycoding.com/mcp](https://caskeycoding.com/mcp) and [caskeycoding.com/guides/solo-fleet](https://caskeycoding.com/guides/solo-fleet).

---

## Development

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## License

MIT License - Copyright (c) 2026 Eric Caskey. See [LICENSE](LICENSE).
