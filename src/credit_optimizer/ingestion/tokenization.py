"""
Token-based length measurement for chunk sizing.

The chunker historically measured chunk sizes in *characters* despite a
docstring claiming tokens, so 512/64 "token" thresholds were really character
counts. This module provides a real tokenizer-backed length function so chunk
sizes are measured in tokens.

``tiktoken`` (the ``cl100k_base`` encoding) is used when available. If it cannot
be imported or its vocabulary cannot be loaded (e.g. fully offline ingestion),
we fall back to a cheap character-based estimate (~4 chars/token) so ingestion
never hard-fails on tokenizer availability. The module is stdlib-only at import
time so it can be unit tested without the heavy ingestion dependencies.
"""

from __future__ import annotations

import functools

# Rough bytes-per-token ratio for the heuristic fallback. English prose under
# BPE encodings averages ~4 characters per token; this is only used when the
# real tokenizer is unavailable.
_FALLBACK_CHARS_PER_TOKEN = 4


@functools.lru_cache(maxsize=1)
def _encoding():
    """Lazily load and cache the tiktoken encoding, or None if unavailable."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """
    Return the number of tokens in ``text``.

    Uses the real tokenizer when available, otherwise a character-based
    estimate. Never raises on tokenizer problems.
    """
    if not text:
        return 0
    enc = _encoding()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // _FALLBACK_CHARS_PER_TOKEN)


def token_length(text: str) -> int:
    """Length function suitable for ``RecursiveCharacterTextSplitter``."""
    return count_tokens(text)
