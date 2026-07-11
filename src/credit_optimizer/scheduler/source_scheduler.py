"""
Source Scheduler

Manages periodic checks of registered sources for updates.
Implements the scheduled update check flow from architecture.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from dataclasses import dataclass

from ..registry.store import RegistryStore
from ..registry.models import SourceRecord
from ..ingestion import WebFetcher, PDFFetcher, ContentHasher
from ..knowledge_store.ingestion_manager import IngestionManager

logger = logging.getLogger(__name__)


@dataclass
class ScheduleConfig:
    """Configuration for scheduled checks."""
    
    # Check frequencies by authority tier (in hours)
    tier_1_frequency_hours: int = 24  # Daily for MITC PDFs
    tier_2_frequency_hours: int = 48  # Every 2 days for bank pages
    tier_3_frequency_hours: int = 168  # Weekly for aggregators
    tier_4_frequency_hours: int = 336  # Bi-weekly for blogs
    tier_5_frequency_hours: int = 720  # Monthly for forums
    tier_6_frequency_hours: int = 720  # Monthly for community
    
    # Batch processing
    max_concurrent_checks: int = 5
    batch_size: int = 20
    
    # Retry configuration
    max_retries: int = 3
    retry_delay_seconds: int = 60


class SourceScheduler:
    """
    Schedules and executes periodic source checks.
    
    Implements Flow 2 from architecture: Scheduled Update Check
    """
    
    def __init__(
        self,
        registry: RegistryStore,
        web_fetcher: WebFetcher,
        pdf_fetcher: PDFFetcher,
        content_hasher: ContentHasher,
        ingestion_manager: IngestionManager,
        config: Optional[ScheduleConfig] = None,
    ):
        """
        Initialize source scheduler.
        
        Args:
            registry: Registry store for source records
            web_fetcher: Web content fetcher
            pdf_fetcher: PDF content fetcher
            content_hasher: Content hashing utility
            ingestion_manager: Ingestion pipeline manager
            config: Schedule configuration
        """
        self.registry = registry
        self.web_fetcher = web_fetcher
        self.pdf_fetcher = pdf_fetcher
        self.content_hasher = content_hasher
        self.ingestion_manager = ingestion_manager
        self.config = config or ScheduleConfig()
    
    async def run_scheduled_check(self) -> Dict[str, any]:
        """
        Run a complete scheduled check cycle.
        
        Returns:
            Summary of check results
        """
        logger.info("Starting scheduled source check")
        start_time = datetime.now()
        
        # Step 1: Identify sources due for check
        due_sources = self._identify_due_sources()
        logger.info(f"Found {len(due_sources)} sources due for check")
        
        if not due_sources:
            return {
                "sources_checked": 0,
                "sources_updated": 0,
                "sources_failed": 0,
                "duration_seconds": 0,
            }
        
        # Step 2: Check sources in batches
        results = await self._check_sources_batch(due_sources)
        
        # Step 3: Process stale sources
        stale_sources = [
            source for source, changed in results.items()
            if changed
        ]
        
        logger.info(f"Found {len(stale_sources)} stale sources")
        
        # Step 4: Re-ingest stale sources
        ingestion_results = await self._reingest_stale_sources(stale_sources)
        
        # Step 5: Generate summary
        duration = (datetime.now() - start_time).total_seconds()
        
        summary = {
            "sources_checked": len(due_sources),
            "sources_updated": len(stale_sources),
            "sources_failed": sum(1 for r in ingestion_results.values() if not r),
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat(),
        }
        
        logger.info(
            f"Scheduled check complete: {summary['sources_checked']} checked, "
            f"{summary['sources_updated']} updated, "
            f"{summary['sources_failed']} failed"
        )
        
        return summary
    
    def _identify_due_sources(self) -> List[SourceRecord]:
        """
        Identify sources whose check frequency interval has elapsed.
        
        Returns:
            List of source records due for check
        """
        all_sources = self.registry.get_all_sources()
        due_sources = []
        now = datetime.now()
        
        for source in all_sources:
            if not source.is_active:
                continue
            
            # Determine check frequency based on authority tier
            frequency_hours = self._get_check_frequency(source.authority_tier)
            check_interval = timedelta(hours=frequency_hours)
            
            # Check if due
            if source.last_checked:
                next_check = source.last_checked + check_interval
                if now >= next_check:
                    due_sources.append(source)
            else:
                # Never checked, add to queue
                due_sources.append(source)
        
        return due_sources
    
    def _get_check_frequency(self, authority_tier: int) -> int:
        """Get check frequency in hours for an authority tier."""
        frequency_map = {
            1: self.config.tier_1_frequency_hours,
            2: self.config.tier_2_frequency_hours,
            3: self.config.tier_3_frequency_hours,
            4: self.config.tier_4_frequency_hours,
            5: self.config.tier_5_frequency_hours,
            6: self.config.tier_6_frequency_hours,
        }
        return frequency_map.get(authority_tier, 168)  # Default: weekly
    
    async def _check_sources_batch(
        self,
        sources: List[SourceRecord],
    ) -> Dict[SourceRecord, bool]:
        """
        Check sources in batches for changes.
        
        Args:
            sources: Sources to check
            
        Returns:
            Dictionary mapping source to whether it changed
        """
        results = {}
        
        # Process in batches
        for i in range(0, len(sources), self.config.batch_size):
            batch = sources[i:i + self.config.batch_size]
            
            # Check batch concurrently
            batch_results = await asyncio.gather(
                *[self._check_single_source(source) for source in batch],
                return_exceptions=True
            )
            
            # Collect results
            for source, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error checking source {source.source_id}: {result}"
                    )
                    results[source] = False
                else:
                    results[source] = result
        
        return results
    
    async def _check_single_source(self, source: SourceRecord) -> bool:
        """
        Check a single source for changes.
        
        Args:
            source: Source to check
            
        Returns:
            True if source has changed, False otherwise
        """
        try:
            # Fetch content
            if source.source_url.endswith('.pdf'):
                content = await self.pdf_fetcher.fetch(source.source_url)
            else:
                content = await self.web_fetcher.fetch(source.source_url)
            
            if not content:
                logger.warning(f"Failed to fetch source: {source.source_id}")
                self.registry.update_source_check_time(
                    source.source_id,
                    datetime.now()
                )
                return False
            
            # Hash content
            new_hash = self.content_hasher.hash_content(content)
            
            # Compare with stored hash
            if new_hash == source.content_hash:
                # No change
                logger.debug(f"Source unchanged: {source.source_id}")
                self.registry.update_source_check_time(
                    source.source_id,
                    datetime.now()
                )
                return False
            else:
                # Changed
                logger.info(f"Source changed: {source.source_id}")
                self.registry.mark_source_stale(
                    source.source_id,
                    new_hash
                )
                return True
        
        except Exception as e:
            logger.exception(f"Error checking source {source.source_id}", exc_info=e)
            return False
    
    async def _reingest_stale_sources(
        self,
        sources: List[SourceRecord],
    ) -> Dict[str, bool]:
        """
        Re-ingest stale sources through the ingestion pipeline.
        
        Args:
            sources: Stale sources to re-ingest
            
        Returns:
            Dictionary mapping source_id to success status
        """
        results = {}
        
        for source in sources:
            try:
                logger.info(f"Re-ingesting source: {source.source_id}")
                
                # Trigger ingestion
                success = await self.ingestion_manager.ingest_source(source)
                
                if success:
                    logger.info(f"Successfully re-ingested: {source.source_id}")
                    
                    # Check for devaluation
                    self._check_for_devaluation(source)
                else:
                    logger.warning(f"Failed to re-ingest: {source.source_id}")
                
                results[source.source_id] = success
            
            except Exception as e:
                logger.exception(
                    f"Error re-ingesting source {source.source_id}",
                    exc_info=e
                )
                results[source.source_id] = False
        
        return results
    
    def _check_for_devaluation(self, source: SourceRecord):
        """
        Check if a source update represents a devaluation.
        
        Args:
            source: Source that was updated
        """
        # This would query the vector store for chunks from this source
        # and check if any have update_type=devaluation and severity=high
        # If so, generate an alert in the registry
        
        # Simplified implementation - would need actual chunk analysis
        logger.info(f"Checking for devaluation in source: {source.source_id}")
        
        # In production, this would:
        # 1. Query vector store for chunks from this source
        # 2. Check metadata for update_type and severity
        # 3. If devaluation detected, create alert record
        # 4. Alert could trigger notifications to users
    
    async def run_continuous(self, check_interval_minutes: int = 60):
        """
        Run scheduler continuously with periodic checks.
        
        Args:
            check_interval_minutes: Minutes between check cycles
        """
        logger.info(
            f"Starting continuous scheduler (check every {check_interval_minutes} minutes)"
        )
        
        while True:
            try:
                await self.run_scheduled_check()
            except Exception as e:
                logger.exception("Error in scheduled check cycle", exc_info=e)
            
            # Wait for next cycle
            await asyncio.sleep(check_interval_minutes * 60)


# Made with Bob