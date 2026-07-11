"""
Web Page Fetcher

Fetches HTML content from web pages with support for:
- Basic HTTP requests
- Optional JavaScript rendering (Selenium/Playwright)
- robots.txt compliance
- Domain-level rate limiting
- Content cleaning (strip dynamic elements)
"""

import re
import time
from typing import Optional, Dict, Any
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser
import requests
from bs4 import BeautifulSoup
import structlog

logger = structlog.get_logger(__name__)


class WebFetcher:
    """Fetches and cleans web page content."""
    
    def __init__(
        self,
        user_agent: str = "CreditCardOptimizer/1.0",
        timeout: int = 30,
        respect_robots: bool = True,
        use_js_rendering: bool = False,
    ):
        """
        Initialize web fetcher.
        
        Args:
            user_agent: User agent string for requests
            timeout: Request timeout in seconds
            respect_robots: Whether to check robots.txt
            use_js_rendering: Whether to use Selenium for JS-rendered pages
        """
        self.user_agent = user_agent
        self.timeout = timeout
        self.respect_robots = respect_robots
        self.use_js_rendering = use_js_rendering
        
        # Cache for robots.txt parsers
        self._robots_cache: Dict[str, RobotFileParser] = {}
        
        # Rate limiting: domain -> last fetch time
        self._last_fetch: Dict[str, float] = {}
        self._min_delay = 1.0  # Minimum 1 second between requests to same domain
        
        logger.info(
            "web_fetcher_initialized",
            user_agent=user_agent,
            timeout=timeout,
            respect_robots=respect_robots,
            use_js_rendering=use_js_rendering,
        )
    
    def _get_domain(self, url: str) -> str:
        """Extract domain from URL."""
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"
    
    def _check_robots_txt(self, url: str) -> bool:
        """
        Check if URL is allowed by robots.txt.
        
        Args:
            url: URL to check
            
        Returns:
            True if allowed, False otherwise
        """
        if not self.respect_robots:
            return True
        
        domain = self._get_domain(url)
        
        # Check cache
        if domain not in self._robots_cache:
            robots_url = urljoin(domain, "/robots.txt")
            parser = RobotFileParser()
            parser.set_url(robots_url)
            
            try:
                parser.read()
                self._robots_cache[domain] = parser
                logger.debug("robots_txt_loaded", domain=domain)
            except Exception as e:
                logger.warning("robots_txt_load_failed", domain=domain, error=str(e))
                # If we can't load robots.txt, assume allowed
                return True
        
        parser = self._robots_cache[domain]
        allowed = parser.can_fetch(self.user_agent, url)
        
        if not allowed:
            logger.warning("robots_txt_disallowed", url=url)
        
        return allowed
    
    def _apply_rate_limit(self, url: str) -> None:
        """
        Apply rate limiting for domain.
        
        Args:
            url: URL being fetched
        """
        domain = self._get_domain(url)
        
        if domain in self._last_fetch:
            elapsed = time.time() - self._last_fetch[domain]
            if elapsed < self._min_delay:
                sleep_time = self._min_delay - elapsed
                logger.debug("rate_limit_sleep", domain=domain, sleep_time=sleep_time)
                time.sleep(sleep_time)
        
        self._last_fetch[domain] = time.time()
    
    def _clean_html(self, html: str, url: str) -> str:
        """
        Clean HTML content by removing dynamic elements.
        
        Removes:
        - Scripts and styles
        - Comments
        - Timestamps and session IDs
        - Banners and ads
        - Navigation elements (if not content-relevant)
        
        Args:
            html: Raw HTML content
            url: Source URL (for logging)
            
        Returns:
            Cleaned text content
        """
        soup = BeautifulSoup(html, "html.parser")
        
        # Remove script and style elements
        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        
        # Remove comments
        for comment in soup.find_all(string=lambda text: isinstance(text, str) and text.strip().startswith("<!--")):
            comment.extract()
        
        # Remove common dynamic elements by class/id patterns
        dynamic_patterns = [
            r"timestamp",
            r"session",
            r"cookie",
            r"banner",
            r"advertisement",
            r"ad-",
            r"popup",
            r"modal",
        ]
        
        for pattern in dynamic_patterns:
            for element in soup.find_all(class_=re.compile(pattern, re.IGNORECASE)):
                element.decompose()
            for element in soup.find_all(id=re.compile(pattern, re.IGNORECASE)):
                element.decompose()
        
        # Get text content
        text = soup.get_text(separator="\n", strip=True)
        
        # Normalize whitespace
        text = re.sub(r"\n\s*\n", "\n\n", text)  # Multiple newlines -> double newline
        text = re.sub(r" +", " ", text)  # Multiple spaces -> single space
        
        logger.debug(
            "html_cleaned",
            url=url,
            original_length=len(html),
            cleaned_length=len(text),
        )
        
        return text
    
    def fetch(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Fetch and clean content from URL.
        
        Args:
            url: URL to fetch
            
        Returns:
            Dict with keys:
                - url: Original URL
                - content: Cleaned text content
                - status_code: HTTP status code
                - content_type: Content type header
                - fetch_time: Timestamp of fetch
            Returns None if fetch fails
        """
        logger.info("fetching_url", url=url)
        
        # Check robots.txt
        if not self._check_robots_txt(url):
            logger.warning("fetch_blocked_by_robots", url=url)
            return None
        
        # Apply rate limiting
        self._apply_rate_limit(url)
        
        try:
            # Make request
            headers = {"User-Agent": self.user_agent}
            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            
            # Get content type
            content_type = response.headers.get("Content-Type", "").lower()
            
            # Check if it's HTML
            if "text/html" not in content_type:
                logger.warning(
                    "non_html_content",
                    url=url,
                    content_type=content_type,
                )
                return None
            
            # Clean HTML
            cleaned_text = self._clean_html(response.text, url)
            
            result = {
                "url": url,
                "content": cleaned_text,
                "status_code": response.status_code,
                "content_type": content_type,
                "fetch_time": time.time(),
            }
            
            logger.info(
                "fetch_successful",
                url=url,
                status_code=response.status_code,
                content_length=len(cleaned_text),
            )
            
            return result
            
        except requests.exceptions.Timeout:
            logger.error("fetch_timeout", url=url, timeout=self.timeout)
            return None
        except requests.exceptions.RequestException as e:
            logger.error("fetch_failed", url=url, error=str(e))
            return None
        except Exception as e:
            logger.error("fetch_unexpected_error", url=url, error=str(e))
            return None
    
    def fetch_with_js(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Fetch content from JavaScript-rendered page using Selenium.
        
        Note: Requires Selenium and a WebDriver (e.g., ChromeDriver) to be installed.
        
        Args:
            url: URL to fetch
            
        Returns:
            Same format as fetch(), or None if fetch fails
        """
        if not self.use_js_rendering:
            logger.warning("js_rendering_disabled", url=url)
            return self.fetch(url)
        
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
        except ImportError:
            logger.error("selenium_not_installed")
            return self.fetch(url)  # Fall back to regular fetch
        
        logger.info("fetching_url_with_js", url=url)
        
        # Check robots.txt
        if not self._check_robots_txt(url):
            logger.warning("fetch_blocked_by_robots", url=url)
            return None
        
        # Apply rate limiting
        self._apply_rate_limit(url)
        
        driver = None
        try:
            # Set up Chrome options
            chrome_options = Options()
            chrome_options.add_argument("--headless")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument(f"user-agent={self.user_agent}")
            
            # Create driver
            driver = webdriver.Chrome(options=chrome_options)
            driver.set_page_load_timeout(self.timeout)
            
            # Load page
            driver.get(url)
            
            # Wait for page to load (wait for body element)
            WebDriverWait(driver, self.timeout).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Get rendered HTML
            html = driver.page_source
            
            # Clean HTML
            cleaned_text = self._clean_html(html, url)
            
            result = {
                "url": url,
                "content": cleaned_text,
                "status_code": 200,  # Selenium doesn't provide status code
                "content_type": "text/html",
                "fetch_time": time.time(),
            }
            
            logger.info(
                "fetch_with_js_successful",
                url=url,
                content_length=len(cleaned_text),
            )
            
            return result
            
        except Exception as e:
            logger.error("fetch_with_js_failed", url=url, error=str(e))
            return None
        finally:
            if driver:
                driver.quit()

# Made with Bob
