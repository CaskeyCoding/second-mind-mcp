"""Secret and PII redaction applied before any text enters SQLite or inbox.

Every match is replaced with ``[REDACTED:<rule-id>]`` and per-rule hit counts
are returned so callers can audit redaction activity without logging sensitive
values. Rules are ordered most-specific first (for example ``anthropic-key``
before ``openai-key``, and all secret rules before PII rules).
"""
from __future__ import annotations

import re

# Values exempted from the generic keyed-assignment rule so placeholders,
# already-redacted tokens, and shell interpolations are not over-redacted.
_GENERIC_EXEMPT = (
    r"(?![\"']?(?:"
    r"\[REDACTED:"
    r"|<"
    r"|\$\{|\$[A-Za-z_]"
    r"|%[sdrif](?![A-Za-z0-9])|%\("
    r"|\*{3,}|[xX]{6,}"
    r"|(?i:REDACTED|example|dummy|test|sample|fake|placeholder|changeme|your[-_]|none\b|null\b)"
    r"))"
)

_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "pgp-private-key-block",
        re.compile(
            r"-{5}BEGIN PGP PRIVATE KEY BLOCK-{5}[\s\S]*?"
            r"-{5}END PGP PRIVATE KEY BLOCK-{5}"
        ),
    ),
    (
        "private-key-block",
        re.compile(r"-{5}BEGIN[^-]*PRIVATE KEY-{5}[\s\S]*?-{5}END[^-]*PRIVATE KEY-{5}"),
    ),
    ("anthropic-key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    (
        "aws-access-key-id",
        re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA)[A-Z0-9]{16}\b"),
    ),
    (
        "aws-secret-access-key",
        re.compile(r"(?i)aws_?secret_?(?:access_?)?key[\"'\s:=]{1,10}[A-Za-z0-9/+]{40}"),
    ),
    (
        "aws-session-token",
        re.compile(
            r"(?i:(?:aws[_-]?)?session[_-]?token)[\"'\s:=]{1,10}[A-Za-z0-9/+=]{100,}"
            r"|(?:FwoG|IQoJ)[A-Za-z0-9/+=]{100,}"
        ),
    ),
    ("github-pat-fine", re.compile(r"github_pat_[A-Za-z0-9_]{22,}")),
    ("github-pat-classic", re.compile(r"ghp_[A-Za-z0-9]{36}")),
    ("github-oauth", re.compile(r"gho_[A-Za-z0-9]{36}")),
    ("github-app-token", re.compile(r"gh[usr]_[A-Za-z0-9]{36}")),
    ("slack-token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google-api-key", re.compile(r"AIza[A-Za-z0-9_\-]{35}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}")),
    (
        "bearer-token",
        re.compile(r"(?i)authorization[\"'\s:]{0,5}bearer\s+[A-Za-z0-9._\-~+/]+=*"),
    ),
    ("ntfy-topic-url", re.compile(r"https?://ntfy\.sh/[A-Za-z0-9_\-]+")),
    (
        "conn-string-credentials",
        re.compile(r"\b[A-Za-z][A-Za-z0-9+.\-]{1,20}://[^\s:/@]{1,64}:[^\s:/@]{1,128}(?=@[^\s/]+)"),
    ),
    (
        "generic-secret-assignment",
        re.compile(
            r"(?i)\b(?:api_?key|token|secret|password|passwd|credential)s?[\"']?\s*[=:]\s*"
            + _GENERIC_EXEMPT
            + r"(?:\"[^\"\s]{16,}\"|'[^'\s]{16,}'|[^\s\"',;]{16,})"
        ),
    ),
    # PII rules run strictly after secret rules so a partial PII match cannot
    # break a credential pattern.
    (
        "us-street-address",
        re.compile(
            r"(?<!\d)\d{1,5}[ \t]+"
            r"(?:(?:[A-Z][A-Za-z.'\-]*|\d+(?:st|nd|rd|th))[ \t]+){1,4}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|"
            r"Court|Ct|Circle|Cir|Place|Pl|Terrace|Ter|Way|Parkway|Pkwy|Highway|"
            r"Hwy|Square|Sq|Trail|Trl)\b\.?"
            r"(?:[ \t]+(?:Apt|Apartment|Suite|Ste|Unit|#)[ \t]*[A-Za-z0-9\-]+)?"
        ),
    ),
    (
        "email-address",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "us-phone",
        re.compile(
            r"(?<![\w.\-])(?:"
            r"\+1[ .\-]?\(?[2-9]\d{2}\)?[ .\-]?[2-9]\d{2}[ .\-]?\d{4}"
            r"|\([2-9]\d{2}\)[ .\-]?[2-9]\d{2}[ .\-]?\d{4}"
            r"|[2-9]\d{2}[.\-][2-9]\d{2}[.\-]\d{4}"
            r")(?![\d\-])"
        ),
    ),
]

RULE_IDS = tuple(rid for rid, _ in _RULES)


def iter_rules() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Read-only view of all redaction rules in evaluation order."""
    return tuple(_RULES)


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return ``(redacted_text, {rule_id: count})``. Empty dict if clean."""
    if not text:
        return text, {}
    counts: dict[str, int] = {}
    for rule_id, pat in _RULES:

        def _sub(_m, _rid=rule_id):
            counts[_rid] = counts.get(_rid, 0) + 1
            return f"[REDACTED:{_rid}]"

        text = pat.sub(_sub, text)
    return text, counts
