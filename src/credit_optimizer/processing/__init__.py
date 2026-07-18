"""Compatibility processing API for older tests and examples."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

from credit_optimizer.registry.authority_tiers import AuthorityTier


@dataclass
class DocumentChunk:
    chunk_id: str
    card_id: str
    source_url: str
    authority_tier: AuthorityTier
    content: str
    section_title: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any] = field(default_factory=dict)


class ProcessingPipeline:
    def __init__(self, registry_store=None):
        self.registry_store = registry_store

    def process(self, source, fetch_result) -> list[DocumentChunk]:
        text = fetch_result.content or ""
        if "<" in text and ">" in text:
            text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return [
            DocumentChunk(
                chunk_id=f"{source.source_url}::0::0::{content_hash}",
                card_id=source.card_id,
                source_url=source.source_url,
                authority_tier=source.authority_tier,
                content=text,
                section_title="Document",
                chunk_index=0,
                total_chunks=1,
                metadata={"collection": "card_facts"},
            )
        ]
