"""Multi-provider JSONL transcript parser (Claude Code, Codex CLI, Kimi Code CLI).

Every transcript line maps to exactly one ``ParsedRecord`` so per-file line
reconciliation (``lines == rows``) stays exact. Unrecognized or malformed
conversation records raise ``UnknownShape`` so callers log them explicitly
rather than dropping data silently.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

PROVIDERS = ("claude", "codex", "kimi")
_KNOWN_TOP_TYPES = {"user", "assistant", "system", "summary"}

CODEX_CONTEXT_PREFIXES = (
    "# AGENTS.md instructions for",
    "<skills_instructions>",
    "<environment_context>",
    "<permissions instructions>",
)


class UnknownShape(Exception):
    """Raised for a JSON record whose shape no known branch handles."""


@dataclass
class ParsedRecord:
    uuid: str | None
    ts: str | None
    role: str | None
    kind: str
    text: str
    tool_name: str | None
    cwd: str | None
    session_id_hint: str | None


def provider_for(rel_path: str) -> str:
    """Derive provider from archive-relative path ``<host>/<segment>/...``."""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if len(parts) >= 3 and parts[1] in ("codex", "kimi"):
        return parts[1]
    return "claude"


def _meta(obj: dict, ts: str | None, uuid: str | None = None) -> ParsedRecord:
    return ParsedRecord(uuid, ts, None, "meta", json.dumps(obj)[:500], None, None, None)


def parse_line(raw: str) -> ParsedRecord:
    """Parse one Claude Code JSONL line. Raises ``UnknownShape`` on bad JSON."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UnknownShape(f"invalid json: {exc}") from exc
    if not isinstance(obj, dict):
        raise UnknownShape(f"top-level record is {type(obj).__name__}, not object")
    return parse_claude_record(obj)


def parse_provider_line(raw: str, provider: str) -> ParsedRecord:
    """Parse one JSONL line for any supported provider."""
    if provider == "claude":
        return parse_line(raw)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UnknownShape(f"invalid json: {exc}") from exc
    if not isinstance(obj, dict):
        raise UnknownShape(f"top-level record is {type(obj).__name__}, not object")
    if provider == "codex":
        return parse_codex_record(obj)
    if provider == "kimi":
        return parse_kimi_record(obj)
    raise UnknownShape(f"unknown provider {provider!r}")


# --------------------------------------------------------------- claude ----


def parse_claude_record(obj: dict) -> ParsedRecord:
    rtype = obj.get("type")
    uuid = obj.get("uuid") or obj.get("leafUuid")
    ts = obj.get("timestamp")
    cwd = obj.get("cwd")
    sid = obj.get("sessionId")

    if rtype == "summary":
        summary = obj.get("summary")
        if not isinstance(summary, str):
            raise UnknownShape("summary record without a string 'summary'")
        return ParsedRecord(uuid, ts, None, "summary", summary, None, cwd, sid)

    message = obj.get("message")
    if isinstance(message, dict) and "content" in message:
        role = message.get("role") or (rtype if rtype in _KNOWN_TOP_TYPES else None)
        text, kind, tool_name, is_tool = _render_claude_content(message["content"])
        if is_tool:
            role = "tool"
        return ParsedRecord(uuid, ts, role, kind, text, tool_name, cwd, sid)

    if rtype in _KNOWN_TOP_TYPES and isinstance(obj.get("content"), str):
        return ParsedRecord(uuid, ts, rtype, "message", obj["content"], None, cwd, sid)

    return ParsedRecord(uuid, ts, None, "meta", json.dumps(obj)[:500], None, cwd, sid)


def _render_claude_content(content) -> tuple[str, str, str | None, bool]:
    if isinstance(content, str):
        return content, "message", None, False
    if not isinstance(content, list):
        raise UnknownShape(f"message content is {type(content).__name__}")

    parts: list[str] = []
    tool_name: str | None = None
    has_tool_use = False
    has_tool_result = False
    has_text = False

    for block in content:
        if not isinstance(block, dict):
            if isinstance(block, str):
                parts.append(block)
                has_text = True
                continue
            raise UnknownShape("content block is not an object")
        btype = block.get("type")
        if btype == "text":
            parts.append(block.get("text", ""))
            has_text = True
        elif btype == "thinking":
            parts.append(block.get("thinking", ""))
        elif btype in ("tool_use", "server_tool_use"):
            has_tool_use = True
            tool_name = tool_name or block.get("name")
            parts.append(f"[{btype}:{block.get('name')}] {json.dumps(block.get('input', {}))}")
        elif btype in ("tool_result", "advisor_tool_result"):
            has_tool_result = True
            parts.append(_extract_tool_result(block.get("content")))
        elif btype == "image":
            parts.append("[image]")
        elif btype == "document":
            parts.append("[document]")
            has_text = True
        else:
            parts.append(f"[{btype}]")
            has_text = True

    text = "\n".join(p for p in parts if p)
    if has_tool_result:
        kind = "tool_result"
    elif has_tool_use:
        kind = "tool_use"
    elif has_text:
        kind = "message"
    else:
        kind = "thinking"
    return text, kind, tool_name, has_tool_result


def _extract_tool_result(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                out.append(block.get("text", ""))
            elif isinstance(block, str):
                out.append(block)
            else:
                out.append(json.dumps(block))
        return "\n".join(out)
    return json.dumps(content)


# ---------------------------------------------------------------- codex ----

_CODEX_ROLES = {"user": "user", "assistant": "assistant", "developer": "system"}
_CODEX_TEXT_BLOCKS = {"input_text", "output_text", "input_image"}


def _codex_blocks(content, allowed: set[str]) -> str:
    if not isinstance(content, list):
        raise UnknownShape(f"codex content is {type(content).__name__}, not list")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise UnknownShape("codex content block is not an object")
        btype = block.get("type")
        if not isinstance(btype, str) or btype not in allowed:
            raise UnknownShape(f"codex content block type {btype!r}")
        if btype in ("input_text", "output_text"):
            text = block.get("text")
            if not isinstance(text, str):
                raise UnknownShape(f"codex {btype} block without a string 'text'")
            parts.append(text)
        elif btype == "input_image":
            parts.append("[image]")
    return "\n".join(p for p in parts if p)


def parse_codex_record(obj: dict) -> ParsedRecord:
    """Map one Codex rollout line (``{timestamp, type, payload}``)."""
    rtype = obj.get("type")
    ts = obj.get("timestamp")
    if rtype != "response_item":
        return _meta(obj, ts)

    payload = obj.get("payload")
    if not isinstance(payload, dict):
        raise UnknownShape("codex response_item without an object payload")
    ptype = payload.get("type")
    pid = payload.get("id") if isinstance(payload.get("id"), str) else None

    if ptype == "message":
        role = _CODEX_ROLES.get(payload.get("role"))
        if role is None:
            raise UnknownShape(f"codex message role {payload.get('role')!r}")
        text = _codex_blocks(payload.get("content"), _CODEX_TEXT_BLOCKS)
        if role == "user" and text.lstrip().startswith(CODEX_CONTEXT_PREFIXES):
            return _meta(obj, ts, pid)
        return ParsedRecord(pid, ts, role, "message", text, None, None, None)

    if ptype in ("function_call", "custom_tool_call"):
        body = payload.get("arguments" if ptype == "function_call" else "input")
        if body is None:
            body = ""
        elif not isinstance(body, str):
            body = json.dumps(body)
        name = payload.get("name")
        if not isinstance(name, str):
            raise UnknownShape(f"codex {ptype} without a string 'name'")
        return ParsedRecord(pid, ts, "assistant", "tool_use", body, name, None, None)

    if ptype in ("function_call_output", "custom_tool_call_output"):
        out = payload.get("output")
        if isinstance(out, str):
            text = out
        elif isinstance(out, list):
            text = _codex_blocks(out, _CODEX_TEXT_BLOCKS)
        else:
            raise UnknownShape(f"codex {ptype} output is {type(out).__name__}")
        return ParsedRecord(pid, ts, "tool", "tool_result", text, None, None, None)

    if ptype == "agent_message":
        text = _codex_blocks(payload.get("content"), {"input_text", "encrypted_content"})
        author = payload.get("author")
        return ParsedRecord(
            pid,
            ts,
            "assistant",
            "message",
            text,
            author if isinstance(author, str) else None,
            None,
            None,
        )

    if ptype == "reasoning":
        summary = payload.get("summary") or []
        if not isinstance(summary, list):
            raise UnknownShape("codex reasoning summary is not a list")
        texts = [
            b["text"]
            for b in summary
            if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"]
        ]
        if texts:
            return ParsedRecord(pid, ts, "assistant", "thinking", "\n".join(texts), None, None, None)
        return _meta(obj, ts, pid)

    if ptype == "additional_tools":
        return _meta(obj, ts, pid)

    raise UnknownShape(f"codex response_item payload type {ptype!r}")


# ----------------------------------------------------------------- kimi ----


def kimi_iso(ms) -> str | None:
    """Convert Kimi epoch milliseconds to ISO-8601 UTC with millisecond precision."""
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return None
    dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


_KIMI_BLOCKS = {"text", "think", "image_url"}


def parse_kimi_record(obj: dict) -> ParsedRecord:
    """Map one Kimi ``wire.jsonl`` line."""
    rtype = obj.get("type")
    if rtype == "metadata":
        return _meta(obj, kimi_iso(obj.get("created_at")))
    ts = kimi_iso(obj.get("time"))
    if rtype != "agent.message.appended":
        return _meta(obj, ts)

    outer = obj.get("message")
    msg = outer.get("message") if isinstance(outer, dict) else None
    if not isinstance(msg, dict):
        raise UnknownShape("kimi agent.message.appended without message.message")
    role = msg.get("role")
    if role == "system":
        return _meta(obj, ts)
    if role not in ("user", "assistant", "tool"):
        raise UnknownShape(f"kimi message role {role!r}")
    if msg.get("partial") is True:
        return _meta(obj, ts)

    content = msg.get("content")
    if not isinstance(content, list):
        raise UnknownShape(f"kimi message content is {type(content).__name__}")
    texts: list[str] = []
    thinks: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            raise UnknownShape("kimi content block is not an object")
        btype = block.get("type")
        if not isinstance(btype, str) or btype not in _KIMI_BLOCKS:
            raise UnknownShape(f"kimi content block type {btype!r}")
        if btype == "text":
            t = block.get("text")
            if not isinstance(t, str):
                raise UnknownShape("kimi text block without a string 'text'")
            texts.append(t)
        elif btype == "think":
            t = block.get("think")
            if isinstance(t, str) and t:
                thinks.append(t)
        else:
            texts.append("[image]")
    text = "\n".join(p for p in texts if p)

    if role == "user":
        return ParsedRecord(None, ts, "user", "message", text, None, None, None)
    if role == "tool":
        tcid = msg.get("toolCallId")
        return ParsedRecord(
            tcid if isinstance(tcid, str) else None, ts, "tool", "tool_result", text, None, None, None
        )

    calls = msg.get("toolCalls") or []
    if not isinstance(calls, list):
        raise UnknownShape("kimi toolCalls is not a list")
    if calls:
        first = calls[0]
        name = first.get("name") if isinstance(first, dict) else None
        body = "\n".join(p for p in (text, json.dumps(calls)) if p)
        return ParsedRecord(
            None, ts, "assistant", "tool_use", body, name if isinstance(name, str) else None, None, None
        )
    if texts:
        return ParsedRecord(None, ts, "assistant", "message", text, None, None, None)
    if thinks:
        return ParsedRecord(None, ts, "assistant", "thinking", "\n".join(thinks), None, None, None)
    return _meta(obj, ts)
