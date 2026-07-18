"""
Registry Store Implementation

SQLite-based storage for card manifests, source records, and operational metadata.
Provides the query interface for the source registry system.
"""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any
import structlog

from .models import (
    CardManifest,
    SourceRecord,
    IngestionLogEntry,
    CompletenessAssessment,
    ConflictLogEntry,
    IngestionStatus,
)
from .authority_tiers import AuthorityTier, get_check_frequency

logger = structlog.get_logger()


class ClosingConnection(sqlite3.Connection):
    """SQLite connection that closes when used as a context manager."""

    def __exit__(self, exc_type, exc_value, traceback):
        super().__exit__(exc_type, exc_value, traceback)
        self.close()


class RegistryStore:
    """
    SQLite-based registry store for card and source metadata.
    
    This is the operational brain of the "always updated" requirement.
    It tracks what sources define each card, their authority levels,
    when they were last checked, and whether they've changed.
    """
    
    def __init__(self, db_path: str = "./registry.db"):
        """
        Initialize the registry store.
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        self._ensure_schema()
        logger.info("registry_store_initialized", db_path=db_path)
    
    def _ensure_schema(self):
        """Create tables if they don't exist."""
        schema_path = Path(__file__).parent / "schema.sql"
        with open(schema_path, 'r') as f:
            schema_sql = f.read()
        
        with sqlite3.connect(self.db_path, factory=ClosingConnection) as conn:
            conn.executescript(schema_sql)
            conn.commit()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
        conn.row_factory = sqlite3.Row
        return conn
    
    # ==================== Card Manifest Operations ====================
    
    def register_card(self, card: CardManifest) -> None:
        """
        Register a new card or update existing card manifest.
        
        Args:
            card: CardManifest to register
        """
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cards (
                    card_id, card_name, issuer, card_family, card_network,
                    co_brand_partner, co_brand_loyalty_program, reward_currency_type,
                    completeness_score, covered_dimensions, missing_dimensions,
                    overall_freshness_date, active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                card.card_id,
                card.card_name,
                card.issuer,
                card.card_family,
                card.card_network if isinstance(card.card_network, str) else card.card_network.value,
                card.co_brand_partner,
                card.co_brand_loyalty_program,
                card.reward_currency_type if isinstance(card.reward_currency_type, str) else card.reward_currency_type.value,
                card.completeness_score,
                json.dumps(card.covered_dimensions),
                json.dumps(card.missing_dimensions),
                card.overall_freshness_date.isoformat() if card.overall_freshness_date else None,
                1 if card.active else 0,
                card.created_at.isoformat(),
                datetime.utcnow().isoformat(),
            ))
            conn.commit()
        
        logger.info("card_registered", card_id=card.card_id, card_name=card.card_name)
    
    def get_card(self, card_id: str) -> Optional[CardManifest]:
        """
        Get a card manifest by ID.
        
        Args:
            card_id: Card identifier
            
        Returns:
            CardManifest if found, None otherwise
        """
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM cards WHERE card_id = ?",
                (card_id,)
            ).fetchone()
        
        if not row:
            return None
        
        return self._row_to_card_manifest(row)
    
    def get_all_cards(self, active_only: bool = True) -> List[CardManifest]:
        """
        Get all card manifests.
        
        Args:
            active_only: If True, only return active cards
            
        Returns:
            List of CardManifest objects
        """
        query = "SELECT * FROM cards"
        if active_only:
            query += " WHERE active = 1"
        
        with self._get_connection() as conn:
            rows = conn.execute(query).fetchall()
        
        return [self._row_to_card_manifest(row) for row in rows]
    
    def update_card_completeness(
        self,
        card_id: str,
        completeness_score: float,
        covered_dimensions: List[str],
        missing_dimensions: List[str]
    ) -> None:
        """
        Update a card's completeness metrics.
        
        Args:
            card_id: Card identifier
            completeness_score: New completeness score (0-100)
            covered_dimensions: List of covered topic dimensions
            missing_dimensions: List of missing topic dimensions
        """
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE cards
                SET completeness_score = ?,
                    covered_dimensions = ?,
                    missing_dimensions = ?,
                    updated_at = ?
                WHERE card_id = ?
            """, (
                completeness_score,
                json.dumps(covered_dimensions),
                json.dumps(missing_dimensions),
                datetime.utcnow().isoformat(),
                card_id,
            ))
            conn.commit()
        
        logger.info(
            "card_completeness_updated",
            card_id=card_id,
            score=completeness_score,
            covered=len(covered_dimensions),
            missing=len(missing_dimensions)
        )
    
    # ==================== Source Record Operations ====================
    
    def register_source(self, source: SourceRecord) -> int:
        """
        Register a new source or update existing source record.
        
        Args:
            source: SourceRecord to register
            
        Returns:
            source_id of the registered source
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                INSERT OR REPLACE INTO sources (
                    card_id, source_url, source_type, authority_tier,
                    topic_coverage, check_frequency_days, last_checked,
                    last_changed, last_ingested, content_hash,
                    ingestion_status, failure_count, last_error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                source.card_id,
                source.source_url,
                source.source_type,
                int(source.authority_tier),
                json.dumps(source.topic_coverage),
                source.check_frequency_days,
                source.last_checked.isoformat() if source.last_checked else None,
                source.last_changed.isoformat() if source.last_changed else None,
                source.last_ingested.isoformat() if source.last_ingested else None,
                source.content_hash,
                str(source.ingestion_status) if hasattr(source.ingestion_status, 'value') else source.ingestion_status,
                source.failure_count,
                source.last_error,
                source.created_at.isoformat(),
                datetime.utcnow().isoformat(),
            ))
            source_id = cursor.lastrowid if cursor.lastrowid else 0
            conn.commit()
        
        logger.info(
            "source_registered",
            source_id=source_id,
            card_id=source.card_id,
            url=source.source_url,
            authority_tier=int(source.authority_tier)
        )
        
        return source_id
    
    def get_sources_by_card(self, card_id: str) -> List[SourceRecord]:
        """
        Get all sources for a card.
        
        Args:
            card_id: Card identifier
            
        Returns:
            List of SourceRecord objects
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sources WHERE card_id = ? ORDER BY authority_tier",
                (card_id,)
            ).fetchall()
        
        return [self._row_to_source_record(row) for row in rows]
    
    def get_stale_sources(self) -> List[SourceRecord]:
        """
        Get all sources that need to be checked.
        
        A source is stale if:
        1. It has never been checked, OR
        2. check_frequency_days have elapsed since last_checked, OR
        3. It's marked as STALE status
        
        Returns:
            List of SourceRecord objects that need checking
        """
        now = datetime.utcnow()
        
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM sources
                WHERE ingestion_status != 'deprecated'
                AND (
                    last_checked IS NULL
                    OR ingestion_status = 'stale'
                    OR datetime(last_checked, '+' || check_frequency_days || ' days') <= ?
                )
                ORDER BY authority_tier, last_checked
            """, (now.isoformat(),)).fetchall()
        
        return [self._row_to_source_record(row) for row in rows]
    
    def mark_source_stale(self, source_id: int, new_content_hash: str) -> None:
        """
        Mark a source as stale (content has changed).
        
        Args:
            source_id: Source identifier
            new_content_hash: New content hash
        """
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE sources
                SET ingestion_status = 'stale',
                    content_hash = ?,
                    last_changed = ?,
                    updated_at = ?
                WHERE source_id = ?
            """, (
                new_content_hash,
                datetime.utcnow().isoformat(),
                datetime.utcnow().isoformat(),
                source_id,
            ))
            conn.commit()
        
        logger.info("source_marked_stale", source_id=source_id)
    
    def update_source_check(
        self,
        source_id: int,
        content_hash: str,
        status: IngestionStatus = IngestionStatus.CURRENT
    ) -> None:
        """
        Update source after a successful check (no change detected).
        
        Args:
            source_id: Source identifier
            content_hash: Content hash from check
            status: New ingestion status
        """
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE sources
                SET last_checked = ?,
                    content_hash = ?,
                    ingestion_status = ?,
                    failure_count = 0,
                    last_error = NULL,
                    updated_at = ?
                WHERE source_id = ?
            """, (
                datetime.utcnow().isoformat(),
                content_hash,
                status.value,
                datetime.utcnow().isoformat(),
                source_id,
            ))
            conn.commit()
    
    def record_source_failure(self, source_id: int, error_message: str) -> None:
        """
        Record a source fetch/ingestion failure.
        
        Args:
            source_id: Source identifier
            error_message: Error description
        """
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE sources
                SET failure_count = failure_count + 1,
                    last_error = ?,
                    ingestion_status = 'failed',
                    updated_at = ?
                WHERE source_id = ?
            """, (
                error_message,
                datetime.utcnow().isoformat(),
                source_id,
            ))
            conn.commit()
        
        logger.warning("source_failure_recorded", source_id=source_id, error=error_message)
    
    # ==================== Ingestion Log Operations ====================
    
    def log_ingestion(self, entry: IngestionLogEntry) -> None:
        """
        Log an ingestion event.
        
        Args:
            entry: IngestionLogEntry to record
        """
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO ingestion_log (
                    source_id, card_id, source_url, timestamp, success,
                    chunks_produced, chunks_updated, chunks_deprecated, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.source_id,
                entry.card_id,
                entry.source_url,
                entry.timestamp.isoformat(),
                1 if entry.success else 0,
                entry.chunks_produced,
                entry.chunks_updated,
                entry.chunks_deprecated,
                entry.error_message,
            ))
            conn.commit()
    
    def get_ingestion_history(
        self,
        card_id: Optional[str] = None,
        limit: int = 100
    ) -> List[IngestionLogEntry]:
        """
        Get ingestion history.
        
        Args:
            card_id: Optional card ID to filter by
            limit: Maximum number of entries to return
            
        Returns:
            List of IngestionLogEntry objects
        """
        query = "SELECT * FROM ingestion_log"
        params: tuple = ()
        
        if card_id:
            query += " WHERE card_id = ?"
            params = (card_id,)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params = params + (limit,)
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        
        return [self._row_to_ingestion_log(row) for row in rows]
    
    # ==================== Helper Methods ====================
    
    def _row_to_card_manifest(self, row: sqlite3.Row) -> CardManifest:
        """Convert database row to CardManifest."""
        return CardManifest(
            card_id=row['card_id'],
            card_name=row['card_name'],
            issuer=row['issuer'],
            card_family=row['card_family'],
            card_network=row['card_network'],
            co_brand_partner=row['co_brand_partner'],
            co_brand_loyalty_program=row['co_brand_loyalty_program'],
            reward_currency_type=row['reward_currency_type'],
            source_urls=[],  # Populated separately if needed
            completeness_score=row['completeness_score'],
            covered_dimensions=json.loads(row['covered_dimensions']),
            missing_dimensions=json.loads(row['missing_dimensions']),
            overall_freshness_date=datetime.fromisoformat(row['overall_freshness_date']) if row['overall_freshness_date'] else None,
            active=bool(row['active']),
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
        )
    
    def _row_to_source_record(self, row: sqlite3.Row) -> SourceRecord:
        """Convert database row to SourceRecord."""
        return SourceRecord(
            source_id=row['source_id'],
            card_id=row['card_id'],
            source_url=row['source_url'],
            source_type=row['source_type'],
            authority_tier=AuthorityTier(row['authority_tier']),
            topic_coverage=json.loads(row['topic_coverage']),
            check_frequency_days=row['check_frequency_days'],
            last_checked=datetime.fromisoformat(row['last_checked']) if row['last_checked'] else None,
            last_changed=datetime.fromisoformat(row['last_changed']) if row['last_changed'] else None,
            last_ingested=datetime.fromisoformat(row['last_ingested']) if row['last_ingested'] else None,
            content_hash=row['content_hash'],
            ingestion_status=IngestionStatus(row['ingestion_status']),
            failure_count=row['failure_count'],
            last_error=row['last_error'],
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
        )
    
    def _row_to_ingestion_log(self, row: sqlite3.Row) -> IngestionLogEntry:
        """Convert database row to IngestionLogEntry."""
        return IngestionLogEntry(
            log_id=row['log_id'],
            source_id=row['source_id'],
            card_id=row['card_id'],
            source_url=row['source_url'],
            timestamp=datetime.fromisoformat(row['timestamp']),
            success=bool(row['success']),
            chunks_produced=row['chunks_produced'],
            chunks_updated=row['chunks_updated'],
            chunks_deprecated=row['chunks_deprecated'],
            error_message=row['error_message'],
        )

# Made with Bob
