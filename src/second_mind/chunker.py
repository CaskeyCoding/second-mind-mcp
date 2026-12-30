"""Session message chunking and low-information pre-filtering for distillation.

Splits a session's conversation messages at message boundaries within a
character budget, truncates single oversized messages to head+tail, and skips
low-information chunks before spending LLM calls.
"""
from __future__ import annotations

import json
import re
import zlib

from .stopwords import STOPWORDS

CHARS_PER_TOKEN = 4
MAX_TOKENS = 25_000
MAX_CHARS = MAX_TOKENS * CHARS_PER_TOKEN

TOOL_RESULT_CHAR_FLOOR = 0.90
UNIQUE_TOKEN_RATIO_FLOOR = 0.15
COMPRESSION_RATIO_FLOOR_DEFAULT = 0.30

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def truncate_message(message: dict, max_chars: int = MAX_CHARS) -> dict:
    """Cap a single oversized message to head+tail+marker, leaving input untouched."""
    text = message.get("text") or ""
    if len(text) <= max_chars:
        return message
    keep = max_chars // 2
    dropped = len(text) - 2 * keep
    capped = (
        f"{text[:keep]}\n"
        f"...[{dropped} chars truncated by chunker]...\n"
        f"{text[-keep:]}"
    )
    return {**message, "text": capped}


def chunk_messages(messages: list[dict], max_chars: int = MAX_CHARS) -> list[list[dict]]:
    """Group messages into chunks each <= ``max_chars``."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0
    for msg in messages:
        msg = truncate_message(msg, max_chars)
        mlen = len(msg.get("text") or "")
        if cur and cur_chars + mlen > max_chars:
            chunks.append(cur)
            cur, cur_chars = [], 0
        cur.append(msg)
        cur_chars += mlen
    if cur:
        chunks.append(cur)
    return chunks


def render_chunk(chunk: list[dict]) -> str:
    """Serialize a chunk to compact JSON for the distiller prompt."""
    return json.dumps(
        [
            {
                "role": m.get("role"),
                "kind": m.get("kind"),
                "ts": m.get("ts"),
                "text": m.get("text"),
            }
            for m in chunk
        ],
        ensure_ascii=False,
    )


def _chunk_text(chunk: list[dict]) -> str:
    return "\n".join(m.get("text") or "" for m in chunk)


def tool_result_char_fraction(chunk: list[dict]) -> float:
    total = 0
    tool = 0
    for m in chunk:
        n = len(m.get("text") or "")
        total += n
        if m.get("kind") == "tool_result":
            tool += n
    return (tool / total) if total else 0.0


def has_user_turn(chunk: list[dict]) -> bool:
    return any(m.get("role") == "user" for m in chunk)


def unique_nonstopword_token_ratio(chunk: list[dict]) -> float:
    tokens = _TOKEN_RE.findall(_chunk_text(chunk).lower())
    if not tokens:
        return 0.0
    unique_nonstop = {t for t in tokens if t not in STOPWORDS}
    return len(unique_nonstop) / len(tokens)


def all_messages_duplicate_blob(chunk: list[dict], distilled_blob_shas) -> bool:
    if not chunk or not distilled_blob_shas:
        return False
    for m in chunk:
        sha = m.get("blob_sha256")
        if not sha or sha not in distilled_blob_shas:
            return False
    return True


def compression_ratio(chunk: list[dict]) -> float:
    raw = _chunk_text(chunk).encode("utf-8")
    if not raw:
        return 1.0
    return len(zlib.compress(raw, 9)) / len(raw)


def low_info_reason(
    chunk: list[dict],
    distilled_blob_shas=None,
    compression_floor: float | None = COMPRESSION_RATIO_FLOOR_DEFAULT,
) -> str | None:
    """Return a skip reason if ``chunk`` is low-information, else ``None``."""
    if not chunk:
        return "empty_chunk"
    if tool_result_char_fraction(chunk) >= TOOL_RESULT_CHAR_FLOOR and not has_user_turn(chunk):
        return "tool_result_dominant"
    if unique_nonstopword_token_ratio(chunk) < UNIQUE_TOKEN_RATIO_FLOOR:
        return "low_token_diversity"
    if all_messages_duplicate_blob(chunk, distilled_blob_shas):
        return "duplicate_blob_sha256"
    if compression_floor and compression_ratio(chunk) < compression_floor:
        return "high_compression_ratio"
    return None
