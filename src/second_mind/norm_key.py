"""Deterministic normalization keys and Jaccard token-set similarity.

Single source of truth for tokenization used by:
- ``norm_key`` (16-token dedup identity for active facts)
- ``block_key`` (4-token blocking bucket for contradictions and digest clusters)
- ``jaccard`` (MMR result diversification in ``sm_search``)
"""
from __future__ import annotations

import re
import unicodedata

from .stopwords import STOPWORDS

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def tokens(text: str | None) -> list[str]:
    """NFKC normalize, lowercase, split on non-alphanumerics, drop stopwords."""
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = _NON_ALNUM.sub(" ", normalized)
    return [w for w in cleaned.split() if w and w not in STOPWORDS]


def token_set(text: str | None) -> frozenset[str]:
    """Distinct normalized non-stopword tokens for ``text``."""
    return frozenset(tokens(text))


def norm_key(text: str) -> str:
    """First 16 tokens of the normalized stream, space-joined."""
    return " ".join(tokens(text)[:16])


def block_key(text: str) -> str:
    """First 4 tokens of the normalized stream, space-joined."""
    return " ".join(tokens(text)[:4])


def jaccard(a: frozenset[str] | set[str], b: frozenset[str] | set[str]) -> float:
    """Jaccard similarity |A n B| / |A u B|; returns 0.0 when either set is empty."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    inter = sum(1 for t in small if t in large)
    union = len(a) + len(b) - inter
    return (inter / union) if union else 0.0
