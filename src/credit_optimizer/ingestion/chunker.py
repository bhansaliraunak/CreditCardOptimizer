"""
Semantic Chunker.

Splits document text into chunks that preserve semantic units.
Each chunk gets rich metadata for targeted retrieval.

Chunking strategy for credit card documents:
- Primary split at Markdown section headers (##/###) — preserves topic units.
- Secondary split within a section using a *real token-based* length function
  (see ``tokenization.count_tokens``), with per-content-type target sizes tuned
  from the Phase-1 ``section_type`` / ``content_layer`` metadata:
    * Fact/spec sections (fees, rewards, lounge, ...): 150-350 tokens, ~0-10%
      overlap — sized to keep one logical fact together.
    * Narrative/analyst sections (optimization guidance, etc.): 400-600 tokens,
      ~10-20% overlap — continuous argument shouldn't be severed mid-thought.
- Markdown tables are detected and emitted one chunk per row, with the table's
  column headers preserved in each row so the row is independently retrievable.

The section heading itself is prepended to the *embedded* text downstream (see
``contextual.contextualize_chunk_text``) so heading context reaches the
embedding model; it is stored in metadata here as ``section``/``subsection``.
"""

from dataclasses import dataclass

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

try:  # normal package import
    from .section_tagger import infer_section_type
    from .tokenization import count_tokens, token_length
except ImportError:  # loaded standalone by file path (test harness)
    import importlib.util
    import pathlib

    _HERE = pathlib.Path(__file__).resolve().parent

    def _load_sibling(name):
        spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    infer_section_type = _load_sibling("section_tagger").infer_section_type
    _tok = _load_sibling("tokenization")
    count_tokens = _tok.count_tokens
    token_length = _tok.token_length


@dataclass
class DocumentChunk:
    text: str
    metadata: dict        # card_id, effective_date, document_type, etc.
    chunk_id: str         # Unique: {source_path}::{chunk_index}


# Section types that carry discrete facts/specs — sized small so one fee rule /
# benefit line / eligibility criterion tends to land in its own chunk.
_FACT_SECTION_TYPES = {
    "fees",
    "rewards",
    "lounge",
    "travel",
    "milestone",
    "eligibility",
    "insurance",
    "pros",
    "cons",
    "competitors",
}

# ``content_layer`` values (Phase-1 concept) that force a classification
# regardless of section heading or document type.
_FACT_CONTENT_LAYERS = {"card_fact", "card_facts", "fact", "spec"}
_NARRATIVE_CONTENT_LAYERS = {"narrative", "analyst", "guidance", "analysis"}

# Whole-document types whose sections are continuous prose rather than specs.
_NARRATIVE_DOC_TYPES = {"optimization", "narrative", "guidance", "analysis"}


class SemanticChunker:
    """Header-first, token-sized chunker with table row-splitting."""

    # Per-content-type token targets. Values sit inside the ranges the Phase-2
    # spec calls for so the secondary split lands within them.
    FACT_CHUNK_TOKENS = 300        # target 150-350
    FACT_OVERLAP_TOKENS = 20       # ~7% (0-10%)
    NARRATIVE_CHUNK_TOKENS = 500   # target 400-600
    NARRATIVE_OVERLAP_TOKENS = 75  # 15% (10-20%)

    _SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(
        self,
        fact_chunk_tokens: int | None = None,
        fact_overlap_tokens: int | None = None,
        narrative_chunk_tokens: int | None = None,
        narrative_overlap_tokens: int | None = None,
    ):
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("##", "section"), ("###", "subsection")]
        )
        self._fact_size = fact_chunk_tokens or self.FACT_CHUNK_TOKENS
        self._narrative_size = narrative_chunk_tokens or self.NARRATIVE_CHUNK_TOKENS
        fact_overlap = fact_overlap_tokens if fact_overlap_tokens is not None else self.FACT_OVERLAP_TOKENS
        narrative_overlap = (
            narrative_overlap_tokens if narrative_overlap_tokens is not None else self.NARRATIVE_OVERLAP_TOKENS
        )
        self._fact_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._fact_size,
            chunk_overlap=fact_overlap,
            separators=self._SEPARATORS,
            length_function=token_length,
        )
        self._narrative_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._narrative_size,
            chunk_overlap=narrative_overlap,
            separators=self._SEPARATORS,
            length_function=token_length,
        )

    def chunk(self, text: str, doc_metadata: dict) -> list[DocumentChunk]:
        """
        Split text into semantic chunks. Each chunk inherits doc_metadata
        plus its own position index.

        Strategy: header split (primary) -> table rows + token-sized prose
        (secondary), with sizing chosen from the section's content type.
        """
        header_chunks = self._header_splitter.split_text(text)

        chunks = []
        source_id = doc_metadata.get("source_path", doc_metadata.get("source_url", "unknown"))
        chunk_index = 0

        for header_chunk in header_chunks:
            section_text = header_chunk.page_content.strip()
            if count_tokens(section_text) < 8:  # skip trivially short sections
                continue

            heading = header_chunk.metadata.get("subsection") or header_chunk.metadata.get("section") or ""
            section_type = infer_section_type(str(heading))
            content_class = self._classify(section_type, doc_metadata)

            for piece, is_table_row in self._split_section(section_text, content_class):
                if count_tokens(piece) < 4:
                    continue
                chunk_meta = {
                    **doc_metadata,
                    **header_chunk.metadata,
                    "chunk_index": chunk_index,
                    "content_class": content_class,
                }
                if is_table_row:
                    chunk_meta["is_table_row"] = True
                chunks.append(DocumentChunk(
                    text=piece.strip(),
                    metadata=self._sanitize_metadata(chunk_meta),
                    chunk_id=f"{source_id}::{chunk_index}",
                ))
                chunk_index += 1

        return chunks

    # ------------------------------------------------------------------ #
    # Content-type classification
    # ------------------------------------------------------------------ #
    def _classify(self, section_type: str | None, doc_metadata: dict) -> str:
        """Return 'fact' or 'narrative' for sizing purposes."""
        content_layer = str(doc_metadata.get("content_layer", "")).strip().lower()
        if content_layer in _FACT_CONTENT_LAYERS:
            return "fact"
        if section_type in _FACT_SECTION_TYPES:
            return "fact"
        if content_layer in _NARRATIVE_CONTENT_LAYERS:
            return "narrative"
        doc_type = str(doc_metadata.get("document_type", "")).strip().lower()
        if doc_type in _NARRATIVE_DOC_TYPES:
            return "narrative"
        # Default: profiles / references are fact-dense.
        return "fact"

    # ------------------------------------------------------------------ #
    # Secondary splitting
    # ------------------------------------------------------------------ #
    def _split_section(self, section_text: str, content_class: str):
        """
        Yield ``(piece_text, is_table_row)`` for a section.

        Prose segments are token-sized by the per-class recursive splitter;
        Markdown table segments are emitted one self-describing chunk per row.
        """
        if content_class == "narrative":
            splitter, target = self._narrative_splitter, self._narrative_size
        else:
            splitter, target = self._fact_splitter, self._fact_size
        for kind, block in _iter_segments(section_text):
            if kind == "table":
                for row in _table_row_chunks(block):
                    yield row, True
            else:
                if count_tokens(block) <= target:
                    yield block, False
                else:
                    for sub in splitter.split_text(block):
                        yield sub, False

    def _sanitize_metadata(self, meta: dict) -> dict:
        """ChromaDB requires metadata values to be str, int, float, or bool."""
        return {
            k: str(v) if not isinstance(v, (str, int, float, bool)) else v
            for k, v in meta.items()
            if v is not None
        }


# ====================================================================== #
# Markdown table handling
# ====================================================================== #
def _is_table_row_line(line: str) -> bool:
    return line.strip().startswith("|")


def _is_delimiter_line(line: str) -> bool:
    """A Markdown table delimiter row, e.g. ``|---|:--:|---|``."""
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    body = stripped.strip("|")
    return all(c in " -:|" for c in body) and "-" in body


def _iter_segments(text: str):
    """
    Partition section text into ordered ``(kind, block)`` segments where kind
    is ``"table"`` or ``"prose"``. A table is a header row immediately followed
    by a delimiter row, plus the contiguous ``|`` data rows after it.
    """
    lines = text.splitlines()
    i = 0
    n = len(lines)
    prose_buf: list[str] = []

    def flush_prose():
        block = "\n".join(prose_buf).strip()
        prose_buf.clear()
        return [("prose", block)] if block else []

    segments = []
    while i < n:
        is_header = _is_table_row_line(lines[i])
        has_delim = i + 1 < n and _is_delimiter_line(lines[i + 1])
        if is_header and has_delim:
            segments.extend(flush_prose())
            table_lines = [lines[i], lines[i + 1]]
            j = i + 2
            while j < n and _is_table_row_line(lines[j]):
                table_lines.append(lines[j])
                j += 1
            segments.append(("table", "\n".join(table_lines)))
            i = j
        else:
            prose_buf.append(lines[i])
            i += 1
    segments.extend(flush_prose())
    return segments


def _split_row(line: str) -> list[str]:
    """Split a ``| a | b |`` row into trimmed cell strings."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table_row_chunks(table_block: str) -> list[str]:
    """
    Turn a Markdown table into one self-describing chunk per data row.

    Each row-chunk pairs every column header with its cell value so the row is
    retrievable and readable in isolation, e.g.
    ``"Spend tier: INR0-50,000/month | Earn rate: 4 RP per INR100"``.
    """
    lines = [ln for ln in table_block.splitlines() if ln.strip()]
    if len(lines) < 3:  # header + delimiter + at least one data row
        return [table_block.strip()]

    headers = _split_row(lines[0])
    row_chunks = []
    for line in lines[2:]:  # skip header + delimiter
        cells = _split_row(line)
        if not any(cells):
            continue
        pairs = []
        for idx, cell in enumerate(cells):
            if not cell:
                continue
            header = headers[idx] if idx < len(headers) and headers[idx] else f"col{idx + 1}"
            pairs.append(f"{header}: {cell}")
        if pairs:
            row_chunks.append(" | ".join(pairs))
    return row_chunks or [table_block.strip()]

# Made with Bob
