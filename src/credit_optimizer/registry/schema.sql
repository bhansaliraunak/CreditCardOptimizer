-- Registry Store Schema
-- SQLite database for card manifests, source records, and operational metadata

-- Cards table: One row per card
CREATE TABLE IF NOT EXISTS cards (
    card_id TEXT PRIMARY KEY,
    card_name TEXT NOT NULL,
    issuer TEXT NOT NULL,
    card_family TEXT,
    card_network TEXT NOT NULL,
    co_brand_partner TEXT,
    co_brand_loyalty_program TEXT,
    reward_currency_type TEXT NOT NULL,
    
    -- Knowledge state
    completeness_score REAL DEFAULT 0.0,
    covered_dimensions TEXT DEFAULT '[]',  -- JSON array
    missing_dimensions TEXT DEFAULT '[]',  -- JSON array
    overall_freshness_date TEXT,  -- ISO datetime
    
    -- Status
    active INTEGER DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Sources table: One row per source URL
CREATE TABLE IF NOT EXISTS sources (
    source_id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL,
    source_url TEXT NOT NULL,
    
    -- Classification
    source_type TEXT NOT NULL,
    authority_tier INTEGER NOT NULL,
    topic_coverage TEXT DEFAULT '[]',  -- JSON array
    
    -- Scheduling
    check_frequency_days INTEGER NOT NULL,
    last_checked TEXT,  -- ISO datetime
    last_changed TEXT,  -- ISO datetime
    last_ingested TEXT,  -- ISO datetime
    
    -- Content tracking
    content_hash TEXT,
    
    -- Status
    ingestion_status TEXT DEFAULT 'pending',
    failure_count INTEGER DEFAULT 0,
    last_error TEXT,
    
    -- Metadata
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    
    FOREIGN KEY (card_id) REFERENCES cards(card_id),
    UNIQUE(card_id, source_url)
);

-- Ingestion log: One row per ingestion event
CREATE TABLE IF NOT EXISTS ingestion_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    card_id TEXT NOT NULL,
    source_url TEXT NOT NULL,
    
    -- Ingestion results
    timestamp TEXT NOT NULL,
    success INTEGER NOT NULL,
    chunks_produced INTEGER DEFAULT 0,
    chunks_updated INTEGER DEFAULT 0,
    chunks_deprecated INTEGER DEFAULT 0,
    
    -- Error tracking
    error_message TEXT,
    
    FOREIGN KEY (source_id) REFERENCES sources(source_id),
    FOREIGN KEY (card_id) REFERENCES cards(card_id)
);

-- Completeness assessments: One row per (card, topic_dimension) pair
CREATE TABLE IF NOT EXISTS completeness_assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL,
    topic_dimension TEXT NOT NULL,
    
    -- Coverage state
    has_coverage INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0,
    last_confirmed TEXT,  -- ISO datetime
    
    -- Source tracking
    source_urls TEXT DEFAULT '[]',  -- JSON array
    highest_authority_tier INTEGER,
    
    FOREIGN KEY (card_id) REFERENCES cards(card_id),
    UNIQUE(card_id, topic_dimension)
);

-- Conflict log: One row per detected conflict
CREATE TABLE IF NOT EXISTS conflict_log (
    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    
    -- Conflict details
    conflicting_chunk_ids TEXT NOT NULL,  -- JSON array
    authority_tiers_involved TEXT NOT NULL,  -- JSON array
    resolution_applied TEXT NOT NULL,
    
    -- Metadata
    detected_at TEXT NOT NULL,
    resolved INTEGER DEFAULT 0,
    
    FOREIGN KEY (card_id) REFERENCES cards(card_id)
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_sources_card_id ON sources(card_id);
CREATE INDEX IF NOT EXISTS idx_sources_status ON sources(ingestion_status);
CREATE INDEX IF NOT EXISTS idx_sources_last_checked ON sources(last_checked);
CREATE INDEX IF NOT EXISTS idx_ingestion_log_source_id ON ingestion_log(source_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_log_card_id ON ingestion_log(card_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_log_timestamp ON ingestion_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_completeness_card_id ON completeness_assessments(card_id);
CREATE INDEX IF NOT EXISTS idx_conflict_log_card_id ON conflict_log(card_id);
CREATE INDEX IF NOT EXISTS idx_conflict_log_resolved ON conflict_log(resolved);

-- Made with Bob
