"""
PDF Fetcher

Fetches and extracts text from PDF documents.
Handles:
- Direct PDF URLs
- PDF links found in web pages
- Text extraction with pypdf
- Binary storage alongside extracted text
"""

import io
import time
from typing import Optional, Dict, Any, List
from urllib.parse import urljoin, urlparse
import requests
from pypdf import PdfReader
from bs4 import BeautifulSoup
import structlog

logger = structlog.get_logger(__name__)


class PDFFetcher:
    """Fetches and extracts text from PDF documents."""
    
    def __init__(
        self,
        user_agent: str = "CreditCardOptimizer/1.0",
        timeout: int = 60,  # PDFs can be large
    ):
        """
        Initialize PDF fetcher.
        
        Args:
            user_agent: User agent string for requests
            timeout: Request timeout in seconds
        """
        self.user_agent = user_agent
        self.timeout = timeout
        
        logger.info(
            "pdf_fetcher_initialized",
            user_agent=user_agent,
            timeout=timeout,
        )
    
    def _is_pdf_url(self, url: str) -> bool:
        """
        Check if URL points to a PDF.
        
        Args:
            url: URL to check
            
        Returns:
            True if URL appears to be a PDF
        """
        parsed = urlparse(url)
        path = parsed.path.lower()
        return path.endswith(".pdf")
    
    def _extract_text_from_pdf(self, pdf_bytes: bytes, url: str) -> str:
        """
        Extract text from PDF bytes.
        
        Args:
            pdf_bytes: PDF file content as bytes
            url: Source URL (for logging)
            
        Returns:
            Extracted text content
        """
        try:
            pdf_file = io.BytesIO(pdf_bytes)
            reader = PdfReader(pdf_file)
            
            text_parts = []
            for page_num, page in enumerate(reader.pages, 1):
                try:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
                except Exception as e:
                    logger.warning(
                        "pdf_page_extraction_failed",
                        url=url,
                        page_num=page_num,
                        error=str(e),
                    )
            
            full_text = "\n\n".join(text_parts)
            
            logger.info(
                "pdf_text_extracted",
                url=url,
                num_pages=len(reader.pages),
                text_length=len(full_text),
            )
            
            return full_text
            
        except Exception as e:
            logger.error("pdf_extraction_failed", url=url, error=str(e))
            return ""
    
    def fetch(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Fetch PDF and extract text.
        
        Args:
            url: URL to PDF document
            
        Returns:
            Dict with keys:
                - url: Original URL
                - content: Extracted text content
                - binary: PDF file as bytes
                - status_code: HTTP status code
                - content_type: Content type header
                - fetch_time: Timestamp of fetch
                - num_pages: Number of pages in PDF
            Returns None if fetch fails
        """
        logger.info("fetching_pdf", url=url)
        
        try:
            # Make request
            headers = {"User-Agent": self.user_agent}
            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            
            # Get content type
            content_type = response.headers.get("Content-Type", "").lower()
            
            # Verify it's a PDF
            if "application/pdf" not in content_type and not self._is_pdf_url(url):
                logger.warning(
                    "non_pdf_content",
                    url=url,
                    content_type=content_type,
                )
                return None
            
            # Get PDF bytes
            pdf_bytes = response.content
            
            # Extract text
            text = self._extract_text_from_pdf(pdf_bytes, url)
            
            if not text:
                logger.warning("pdf_no_text_extracted", url=url)
                return None
            
            # Count pages
            try:
                pdf_file = io.BytesIO(pdf_bytes)
                reader = PdfReader(pdf_file)
                num_pages = len(reader.pages)
            except Exception:
                num_pages = 0
            
            result = {
                "url": url,
                "content": text,
                "binary": pdf_bytes,
                "status_code": response.status_code,
                "content_type": content_type,
                "fetch_time": time.time(),
                "num_pages": num_pages,
            }
            
            logger.info(
                "pdf_fetch_successful",
                url=url,
                status_code=response.status_code,
                num_pages=num_pages,
                text_length=len(text),
                binary_size=len(pdf_bytes),
            )
            
            return result
            
        except requests.exceptions.Timeout:
            logger.error("pdf_fetch_timeout", url=url, timeout=self.timeout)
            return None
        except requests.exceptions.RequestException as e:
            logger.error("pdf_fetch_failed", url=url, error=str(e))
            return None
        except Exception as e:
            logger.error("pdf_fetch_unexpected_error", url=url, error=str(e))
            return None
    
    def find_pdf_links(self, html: str, base_url: str) -> List[str]:
        """
        Find PDF links in HTML content.
        
        Args:
            html: HTML content to search
            base_url: Base URL for resolving relative links
            
        Returns:
            List of absolute PDF URLs found
        """
        soup = BeautifulSoup(html, "html.parser")
        pdf_links = []
        
        # Find all links
        for link in soup.find_all("a", href=True):
            href = link["href"]
            
            # Resolve relative URLs
            absolute_url = urljoin(base_url, href)
            
            # Check if it's a PDF
            if self._is_pdf_url(absolute_url):
                pdf_links.append(absolute_url)
                logger.debug("pdf_link_found", url=absolute_url, base_url=base_url)
        
        logger.info(
            "pdf_links_found",
            base_url=base_url,
            num_links=len(pdf_links),
        )
        
        return pdf_links
    
    def fetch_from_page(self, page_url: str) -> List[Dict[str, Any]]:
        """
        Fetch all PDFs linked from a web page.
        
        Args:
            page_url: URL of web page containing PDF links
            
        Returns:
            List of fetch results (same format as fetch())
        """
        logger.info("fetching_pdfs_from_page", page_url=page_url)
        
        try:
            # Fetch the page
            headers = {"User-Agent": self.user_agent}
            response = requests.get(page_url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            
            # Find PDF links
            pdf_links = self.find_pdf_links(response.text, page_url)
            
            if not pdf_links:
                logger.info("no_pdf_links_found", page_url=page_url)
                return []
            
            # Fetch each PDF
            results = []
            for pdf_url in pdf_links:
                result = self.fetch(pdf_url)
                if result:
                    results.append(result)
                # Add small delay between fetches
                time.sleep(1)
            
            logger.info(
                "pdfs_fetched_from_page",
                page_url=page_url,
                num_found=len(pdf_links),
                num_fetched=len(results),
            )
            
            return results
            
        except Exception as e:
            logger.error("fetch_from_page_failed", page_url=page_url, error=str(e))
            return []

# Made with Bob
