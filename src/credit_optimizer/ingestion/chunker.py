"""
Semantic Chunker.

Splits document text into chunks that preserve semantic units.
Each chunk gets rich metadata for targeted retrieval.

Chunking strategy for credit card documents:
- Chunk at section headers (## headings)
- Each chunk = one card fact unit (earn rate, milestone, exclusion, etc.)
- Overlap: 50 tokens between chunks to preserve context

Metadata on every chunk:
- card_id, document_type, effective_date, update_type, source
- chunk_index, total_chunks
- These enable metadata-filtered retrieval: "give me only atlas chunks from 2025"
"""

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from dataclasses import dataclass


@dataclass
class DocumentChunk:
    text: str
    metadata: dict        # card_id, effective_date, document_type, etc.
    chunk_id: str         # Unique: {source_path}::{chunk_index}


class SemanticChunker:

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("##", "section"), ("###", "subsection")]
        )
        self._char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )

    def chunk(self, text: str, doc_metadata: dict) -> list[DocumentChunk]:
        """
        Split text into semantic chunks. Each chunk inherits doc_metadata
        plus its own position index.

        Strategy: First split by markdown headers (preserves topic units),
        then sub-split long sections by character count.
        """
        # Split by headers
        header_chunks = self._header_splitter.split_text(text)

        chunks = []
        source_id = doc_metadata.get("source_path", doc_metadata.get("source_url", "unknown"))

        chunk_index = 0
        for header_chunk in header_chunks:
            chunk_text = header_chunk.page_content.strip()
            if len(chunk_text) < 50:  # Skip trivially short sections
                continue

            # Sub-split long sections
            if len(chunk_text) > 600:
                sub_chunks = self._char_splitter.split_text(chunk_text)
            else:
                sub_chunks = [chunk_text]

            for sub in sub_chunks:
                if len(sub.strip()) < 30:
                    continue

                # Merge header metadata + doc metadata
                chunk_meta = {
                    **doc_metadata,
                    **header_chunk.metadata,  # section/subsection labels
                    "chunk_index": chunk_index,
                }

                chunk_id = f"{source_id}::{chunk_index}"
                chunks.append(DocumentChunk(
                    text=sub.strip(),
                    metadata=self._sanitize_metadata(chunk_meta),
                    chunk_id=chunk_id,
                ))
                chunk_index += 1

        return chunks

    def _sanitize_metadata(self, meta: dict) -> dict:
        """ChromaDB requires metadata values to be str, int, float, or bool."""
        return {
            k: str(v) if not isinstance(v, (str, int, float, bool)) else v
            for k, v in meta.items()
            if v is not None
        }

# Made with Bob
