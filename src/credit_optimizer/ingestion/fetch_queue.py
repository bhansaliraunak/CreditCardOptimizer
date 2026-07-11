"""
Fetch Queue

Manages prioritized fetching of sources with:
- Priority-based queue (stale > due for check > never fetched)
- Domain-level rate limiting
- Concurrent fetch prevention for same domain
- Integration with registry store
"""

import time
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from urllib.parse import urlparse
import structlog

from ..registry.store import RegistryStore
from ..registry.models import SourceRecord, IngestionStatus
from .web_fetcher import WebFetcher
from .pdf_fetcher import PDFFetcher
from .content_hasher import ContentHasher

logger = structlog.get_logger(__name__)


@dataclass
class FetchTask:
    """Represents a fetch task in the queue."""
    
    source_id: int
    url: str
    source_type: str
    authority_tier: int
    card_id: str  # card_id is str in SourceRecord
    priority: int  # Lower number = higher priority
    last_checked: Optional[datetime] = None
    content_hash: Optional[str] = None
    
    def __lt__(self, other: "FetchTask") -> bool:
        """Compare tasks by priority for queue ordering."""
        return self.priority < other.priority


@dataclass
class FetchResult:
    """Result of a fetch operation."""
    
    source_id: int
    url: str
    success: bool
    content: Optional[str] = None
    content_hash: Optional[str] = None
    error: Optional[str] = None
    fetch_time: float = field(default_factory=time.time)
    changed: bool = False


class FetchQueue:
    """Manages prioritized fetching of sources."""
    
    def __init__(
        self,
        registry_store: RegistryStore,
        web_fetcher: Optional[WebFetcher] = None,
        pdf_fetcher: Optional[PDFFetcher] = None,
        content_hasher: Optional[ContentHasher] = None,
        min_domain_delay: float = 2.0,  # Minimum 2 seconds between requests to same domain
    ):
        """
        Initialize fetch queue.
        
        Args:
            registry_store: Registry store for source management
            web_fetcher: Web page fetcher (creates default if None)
            pdf_fetcher: PDF fetcher (creates default if None)
            content_hasher: Content hasher (creates default if None)
            min_domain_delay: Minimum delay between requests to same domain
        """
        self.registry_store = registry_store
        self.web_fetcher = web_fetcher or WebFetcher()
        self.pdf_fetcher = pdf_fetcher or PDFFetcher()
        self.content_hasher = content_hasher or ContentHasher()
        self.min_domain_delay = min_domain_delay
        
        # Track last fetch time per domain
        self._domain_last_fetch: Dict[str, float] = defaultdict(float)
        
        # Track currently fetching domains to prevent concurrent fetches
        self._fetching_domains: set[str] = set()
        
        logger.info(
            "fetch_queue_initialized",
            min_domain_delay=min_domain_delay,
        )
    
    def _get_domain(self, url: str) -> str:
        """Extract domain from URL."""
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"
    
    def _calculate_priority(self, source: SourceRecord) -> int:
        """
        Calculate priority for a source.
        
        Priority levels (lower = higher priority):
        1. Stale sources (ingestion_status = STALE)
        2. Sources due for check (last_checked + check_frequency < now)
        3. Sources never fetched (last_checked = None)
        4. Other sources
        
        Within each level, higher authority tier gets higher priority.
        
        Args:
            source: Source record
            
        Returns:
            Priority value (lower = higher priority)
        """
        now = datetime.now()
        
        # Level 1: Stale sources
        if source.ingestion_status == IngestionStatus.STALE:
            return 1000 - source.authority_tier  # Higher tier = lower number = higher priority
        
        # Level 2: Due for check
        if source.last_checked:
            next_check = source.last_checked + timedelta(days=source.check_frequency_days)
            if now >= next_check:
                return 2000 - source.authority_tier
        
        # Level 3: Never fetched
        if source.last_checked is None:
            return 3000 - source.authority_tier
        
        # Level 4: Other sources
        return 4000 - source.authority_tier
    
    def _can_fetch_domain(self, domain: str) -> bool:
        """
        Check if domain can be fetched now.
        
        Args:
            domain: Domain to check
            
        Returns:
            True if domain can be fetched, False otherwise
        """
        # Check if domain is currently being fetched
        if domain in self._fetching_domains:
            logger.debug("domain_currently_fetching", domain=domain)
            return False
        
        # Check rate limit
        last_fetch = self._domain_last_fetch[domain]
        if last_fetch > 0:
            elapsed = time.time() - last_fetch
            if elapsed < self.min_domain_delay:
                logger.debug(
                    "domain_rate_limited",
                    domain=domain,
                    elapsed=elapsed,
                    min_delay=self.min_domain_delay,
                )
                return False
        
        return True
    
    def _mark_domain_fetching(self, domain: str) -> None:
        """Mark domain as currently being fetched."""
        self._fetching_domains.add(domain)
        logger.debug("domain_marked_fetching", domain=domain)
    
    def _unmark_domain_fetching(self, domain: str) -> None:
        """Unmark domain as being fetched."""
        self._fetching_domains.discard(domain)
        self._domain_last_fetch[domain] = time.time()
        logger.debug("domain_unmarked_fetching", domain=domain)
    
    def _fetch_source(self, task: FetchTask) -> FetchResult:
        """
        Fetch content from a source.
        
        Args:
            task: Fetch task
            
        Returns:
            Fetch result
        """
        logger.info("fetching_source", source_id=task.source_id, url=task.url)
        
        domain = self._get_domain(task.url)
        self._mark_domain_fetching(domain)
        
        try:
            # Determine if it's a PDF
            is_pdf = task.url.lower().endswith(".pdf")
            
            # Fetch content
            if is_pdf:
                fetch_result = self.pdf_fetcher.fetch(task.url)
            else:
                fetch_result = self.web_fetcher.fetch(task.url)
            
            if not fetch_result:
                return FetchResult(
                    source_id=task.source_id,
                    url=task.url,
                    success=False,
                    error="Fetch failed",
                )
            
            # Hash content
            content = fetch_result["content"]
            content_hash = self.content_hasher.hash_text(content)
            
            # Check if content changed
            changed = False
            if task.content_hash:
                changed = content_hash != task.content_hash
            else:
                # First fetch, consider it changed
                changed = True
            
            return FetchResult(
                source_id=task.source_id,
                url=task.url,
                success=True,
                content=content,
                content_hash=content_hash,
                fetch_time=fetch_result["fetch_time"],
                changed=changed,
            )
            
        except Exception as e:
            logger.error("fetch_source_failed", source_id=task.source_id, url=task.url, error=str(e))
            return FetchResult(
                source_id=task.source_id,
                url=task.url,
                success=False,
                error=str(e),
            )
        finally:
            self._unmark_domain_fetching(domain)
    
    def get_next_tasks(self, limit: int = 10) -> List[FetchTask]:
        """
        Get next tasks to fetch, respecting domain rate limits.
        
        Args:
            limit: Maximum number of tasks to return
            
        Returns:
            List of fetch tasks, ordered by priority
        """
        # Get all sources that need checking
        stale_sources = self.registry_store.get_stale_sources()
        
        # Convert to tasks and calculate priorities
        tasks = []
        for source in stale_sources:
            # Skip sources with missing required fields
            if source.source_id is None:
                logger.warning("source_missing_id", url=source.source_url)
                continue
            
            priority = self._calculate_priority(source)
            task = FetchTask(
                source_id=source.source_id,
                url=source.source_url,
                source_type=source.source_type,
                authority_tier=source.authority_tier,
                card_id=source.card_id,  # card_id is str in SourceRecord
                priority=priority,
                last_checked=source.last_checked,
                content_hash=source.content_hash,
            )
            tasks.append(task)
        
        # Sort by priority
        tasks.sort()
        
        # Filter by domain availability
        available_tasks = []
        seen_domains = set()
        
        for task in tasks:
            domain = self._get_domain(task.url)
            
            # Skip if domain already in this batch
            if domain in seen_domains:
                continue
            
            # Skip if domain can't be fetched yet
            if not self._can_fetch_domain(domain):
                continue
            
            available_tasks.append(task)
            seen_domains.add(domain)
            
            if len(available_tasks) >= limit:
                break
        
        logger.info(
            "next_tasks_retrieved",
            total_stale=len(stale_sources),
            available_tasks=len(available_tasks),
            limit=limit,
        )
        
        return available_tasks
    
    def fetch_next(self) -> Optional[FetchResult]:
        """
        Fetch the next highest priority source.
        
        Returns:
            Fetch result, or None if no sources available
        """
        tasks = self.get_next_tasks(limit=1)
        if not tasks:
            logger.info("no_tasks_available")
            return None
        
        task = tasks[0]
        result = self._fetch_source(task)
        
        # Update registry
        if result.success:
            if result.changed and result.content_hash:
                # Mark as stale to trigger ingestion
                self.registry_store.mark_source_stale(result.source_id, result.content_hash)
                logger.info("source_marked_stale_for_ingestion", source_id=result.source_id)
            elif result.content_hash:
                # Just update check time
                self.registry_store.update_source_check(result.source_id, result.content_hash)
                logger.info("source_check_updated", source_id=result.source_id)
        else:
            # Record failure
            self.registry_store.record_source_failure(result.source_id, result.error or "Unknown error")
            logger.warning("source_fetch_failed", source_id=result.source_id, error=result.error)
        
        return result
    
    def fetch_batch(self, batch_size: int = 10) -> List[FetchResult]:
        """
        Fetch a batch of sources.
        
        Args:
            batch_size: Number of sources to fetch
            
        Returns:
            List of fetch results
        """
        logger.info("fetching_batch", batch_size=batch_size)
        
        results = []
        tasks = self.get_next_tasks(limit=batch_size)
        
        for task in tasks:
            result = self._fetch_source(task)
            results.append(result)
            
            # Update registry
            if result.success:
                if result.changed and result.content_hash:
                    self.registry_store.mark_source_stale(result.source_id, result.content_hash)
                elif result.content_hash:
                    self.registry_store.update_source_check(result.source_id, result.content_hash)
            else:
                self.registry_store.record_source_failure(result.source_id, result.error or "Unknown error")
        
        logger.info(
            "batch_fetch_complete",
            total_fetched=len(results),
            successful=sum(1 for r in results if r.success),
            changed=sum(1 for r in results if r.changed),
        )
        
        return results

# Made with Bob
