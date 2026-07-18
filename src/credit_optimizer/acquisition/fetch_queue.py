"""Compatibility wrapper for the ingestion fetch queue."""

from __future__ import annotations

from credit_optimizer.ingestion.fetch_queue import FetchQueue as _FetchQueue
from credit_optimizer.ingestion.fetch_queue import FetchResult


class FetchQueue(_FetchQueue):
    def enqueue(self, url: str, card_id: str, priority: int = 1) -> None:
        """Retained for older tests; current queue derives tasks from registry."""
        return None


__all__ = ["FetchQueue", "FetchResult"]
