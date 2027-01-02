"""Zero-dependency, read-only stdio MCP server for Second Mind.

Implements Model Context Protocol JSON-RPC 2.0 over newline-delimited stdio
with five read-only tools: ``sm_search``, ``sm_recent``, ``sm_open_loops``,
``sm_entity``, and ``sm_session``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TextIO

from . import __version__, paths
from .query import SecondMindDB

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

_KIND_SCHEMA = {"type": "string", "enum": ["fact", "decision", "open_loop", "preference"]}
_READONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOLS: list[dict] = [
    {
        "name": "sm_search",
        "description": (
            "Full-text search over distilled facts and raw messages. Facts rank above messages. "
            "since/until accept ISO dates or relative forms like 7d, 3w, 2m. "
            "Results are diversified over the BM25 candidate pool so near-duplicate restatements "
            "cannot fill the response; pass diversify=false for raw BM25 order."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "kind": _KIND_SCHEMA,
                "project": {"type": "string"},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "diversify": {"type": "boolean"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sm_recent",
        "description": (
            "Active facts recorded in the last N days (default 7), newest first. "
            "Capped at limit (default 20, max 50); includes total_count when capped."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1},
                "kind": _KIND_SCHEMA,
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "sm_open_loops",
        "description": (
            "Active open-loop facts: pending work, unanswered questions, open gates. "
            "Optional project filter. Capped at limit (default 20, max 50)."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "sm_entity",
        "description": (
            "Active facts mentioning a named entity (most recent 20), plus the sessions "
            "they came from. Includes total_count when more than 20 facts exist."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sm_session",
        "description": (
            "Summary, span, project, and first/last 10 messages of a session. "
            "Set full=true to page complete message text 200 at a time (use offset)."
        ),
        "annotations": _READONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "full": {"type": "boolean"},
                "offset": {"type": "integer", "minimum": 0},
            },
            "required": ["id"],
            "additionalProperties": False,
        },
    },
]


def _json_result(data) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(data, indent=2, ensure_ascii=False)}], "isError": False}


def _error_result(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "isError": True}


class MCPServer:
    """Stateful JSON-RPC 2.0 handler for the Second Mind read-only MCP server."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        log: bool = True,
        telemetry_log: str | Path | None = None,
    ):
        self.db_path = Path(db_path).expanduser()
        self.log = log
        self.telemetry_log = telemetry_log
        self._db: SecondMindDB | None = None

    def _get_db(self) -> SecondMindDB:
        if self._db is None:
            self._db = SecondMindDB(
                self.db_path, log=self.log, telemetry_log=self.telemetry_log
            )
        return self._db

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def _call_tool(self, name: str, args: dict) -> dict:
        if not isinstance(args, dict):
            return _error_result("tool arguments must be an object")
        try:
            db = self._get_db()
        except FileNotFoundError:
            return _error_result(
                f"Second Mind database not found at {self.db_path}. "
                "Run `second-mind-ingest --sync` or `sm-note` to initialize it first."
            )

        if name == "sm_search":
            if not isinstance(args.get("query"), str):
                return _error_result("sm_search requires a string 'query'")
            return _json_result(
                db.search(
                    query=args["query"],
                    kind=args.get("kind"),
                    project=args.get("project"),
                    since=args.get("since"),
                    until=args.get("until"),
                    limit=args.get("limit", 20),
                    diversify=args.get("diversify", True),
                )
            )
        if name == "sm_recent":
            return _json_result(
                db.recent(
                    days=args.get("days", 7),
                    kind=args.get("kind"),
                    limit=args.get("limit", 20),
                )
            )
        if name == "sm_open_loops":
            return _json_result(
                db.open_loops(
                    project=args.get("project"),
                    limit=args.get("limit", 20),
                )
            )
        if name == "sm_entity":
            if not isinstance(args.get("name"), str):
                return _error_result("sm_entity requires a string 'name'")
            return _json_result(db.entity(name=args["name"]))
        if name == "sm_session":
            if not isinstance(args.get("id"), str):
                return _error_result("sm_session requires a string 'id'")
            return _json_result(
                db.session(
                    id=args["id"],
                    full=bool(args.get("full", False)),
                    offset=int(args.get("offset", 0) or 0),
                )
            )
        return _error_result(f"unknown tool: {name}")

    def handle_request(self, message: dict) -> dict | None:
        if not isinstance(message, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        # Notifications carry no id and expect no response.
        if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion") if isinstance(params, dict) else None
            version = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "second-mind-mcp", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: missing tool name"},
                }
            result = self._call_tool(params["name"], params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        try:
            for raw_line in inp:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                else:
                    resp = self.handle_request(msg)
                if resp is not None:
                    out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    out.flush()
        finally:
            self.close()
        return 0


HELP_EPILOG = (
    "Docs and updates: https://github.com/CaskeyCoding/second-mind-mcp "
    "(star on GitHub to bookmark releases)"
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="second-mind-mcp",
        description="Read-only stdio MCP server for Second Mind local memory.",
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--db",
        default=None,
        help="SQLite database path (default: $SECOND_MIND_DB or $SECOND_MIND_HOME/second-mind.db)",
    )
    ap.add_argument(
        "--telemetry-log",
        default=None,
        help="Recall telemetry JSONL path (default: $SM_TELEMETRY_LOG or $SECOND_MIND_HOME/logs/recall-telemetry.jsonl)",
    )
    ap.add_argument(
        "--readonly",
        "--no-log",
        action="store_true",
        dest="readonly",
        help="Open SQLite strictly read-only (disable query_log and telemetry writes)",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = MCPServer(
        paths.db_path(args.db),
        log=not args.readonly,
        telemetry_log=args.telemetry_log,
    )
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
