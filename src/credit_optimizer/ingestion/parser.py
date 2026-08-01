"""
Document Parser.

Converts raw source files to clean text for chunking.
Supported formats: Markdown (.md), PDF (.pdf), plain text (.txt), URL (http/https).

Output is always clean unicode text.
"""

from pathlib import Path
import yaml
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
import pypdf


class DocumentParser:

    def parse(self, source: str | Path) -> tuple[str, dict]:
        """
        Parse a document from a file path or URL.

        Returns:
            (text, metadata) where metadata contains source, format, inferred_date.
        """
        source_str = str(source)

        if source_str.startswith("http"):
            return self._parse_url(source_str)

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {source}")

        if path.suffix == ".pdf":
            return self._parse_pdf(path)
        elif path.suffix in (".md", ".txt"):
            return self._parse_markdown(path)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

    def _parse_markdown(self, path: Path) -> tuple[str, dict]:
        content = path.read_text(encoding="utf-8")
        metadata = self._extract_frontmatter(content)
        # Strip YAML frontmatter from text
        if content.startswith("---"):
            end = content.find("---", 3)
            content = content[end + 3:].strip()
        metadata["source_path"] = str(path)
        metadata["file_name"] = path.name
        return content, metadata

    def _parse_pdf(self, path: Path) -> tuple[str, dict]:
        reader = pypdf.PdfReader(str(path))
        text = "\n\n".join(
            page.extract_text() for page in reader.pages if page.extract_text()
        )
        metadata = {
            "source_path": str(path),
            "file_name": path.name,
            "page_count": len(reader.pages),
        }
        return text, metadata

    def _parse_url(self, url: str) -> tuple[str, dict]:
        response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        # Remove nav, header, footer, scripts
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body
        text = markdownify(str(main), heading_style="ATX") if main else ""
        return text, {"source_url": url}

    def _extract_frontmatter(self, content: str) -> dict:
        """Extract YAML frontmatter block using yaml.safe_load.

        Replaces the hand-rolled key:value parser that silently truncated
        any value containing a second colon (e.g. source_url: https://...).
        """
        if not content.startswith("---"):
            return {}
        end = content.find("---", 3)
        if end == -1:
            return {}
        frontmatter_text = content[3:end].strip()
        try:
            parsed = yaml.safe_load(frontmatter_text)
            if isinstance(parsed, dict):
                # Flatten: convert any non-scalar values to strings so
                # ChromaDB metadata remains str/int/float/bool only.
                result = {}
                for k, v in parsed.items():
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        result[k] = v
                    else:
                        result[k] = str(v)
                return result
        except yaml.YAMLError:
            pass
        return {}

# Made with Bob
