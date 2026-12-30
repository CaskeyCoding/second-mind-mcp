"""Frozen stopword list for deterministic normalization and similarity."""
from __future__ import annotations

STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but of to in on at for with by from as is are was were be
    been being it its this that these those i you he she we they them his her
    our your their my me not no do does did have has had will would can could
    should may might must if then than so such about into over under out up
    down
    """.split()
)
