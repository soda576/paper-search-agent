-- Research store schema, version 1.
-- Kept separate from data/searches.sqlite3: this database is created and migrated
-- independently and never overwrites the original search database.

CREATE TABLE IF NOT EXISTS research_schema_migrations (
    name TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_papers (
    id TEXT PRIMARY KEY,
    candidate_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_aliases (
    alias TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES research_papers(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS candidate_links (
    candidate_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES research_papers(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES research_papers(id) ON DELETE CASCADE,
    version_hash TEXT NOT NULL,
    original_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    page_count INTEGER,
    status TEXT NOT NULL,
    error_code TEXT,
    active_index_id TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (paper_id, version_hash)
);

CREATE TABLE IF NOT EXISTS document_indices (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parser_version TEXT NOT NULL,
    embedding_fingerprint TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    status TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (document_id, parser_version, embedding_fingerprint)
);

CREATE TABLE IF NOT EXISTS document_pages (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    parse_quality TEXT NOT NULL,
    PRIMARY KEY (document_id, page)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    index_id TEXT NOT NULL REFERENCES document_indices(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    span_start INTEGER NOT NULL,
    span_end INTEGER NOT NULL,
    section TEXT
);

CREATE INDEX IF NOT EXISTS chunks_index_page ON chunks (index_id, page, ordinal);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5 (
    chunk_id UNINDEXED,
    index_id UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    index_id TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    PRIMARY KEY (chunk_id, index_id)
);

CREATE INDEX IF NOT EXISTS chunk_vectors_index ON chunk_vectors (index_id);

CREATE TABLE IF NOT EXISTS topics (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    goal TEXT NOT NULL DEFAULT '',
    paper_ids_json TEXT NOT NULL DEFAULT '[]',
    scope_json TEXT NOT NULL DEFAULT '[]',
    plan_json TEXT,
    plan_revision INTEGER NOT NULL DEFAULT 1,
    report_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    topic_id TEXT,
    scope_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    question TEXT,
    answer_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS messages_conversation ON messages (conversation_id, created_at);

CREATE TABLE IF NOT EXISTS comparisons (
    id TEXT PRIMARY KEY,
    topic_id TEXT,
    scope_json TEXT NOT NULL DEFAULT '[]',
    comparison_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    input_json TEXT NOT NULL DEFAULT '{}',
    scope_json TEXT NOT NULL DEFAULT '[]',
    result_json TEXT,
    error_code TEXT,
    stop_reason TEXT,
    budget_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS research_jobs_state ON research_jobs (state);

CREATE TABLE IF NOT EXISTS research_events (
    job_id TEXT NOT NULL REFERENCES research_jobs(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY (job_id, seq)
);

CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    topic_id TEXT NOT NULL,
    text TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    origin TEXT NOT NULL DEFAULT 'USER',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS notes_topic ON notes (topic_id);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    topic_id TEXT NOT NULL,
    job_id TEXT,
    scope_json TEXT NOT NULL DEFAULT '[]',
    report_json TEXT NOT NULL,
    markdown TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- Validated answers, so a report can be rebuilt after a restart without
-- re-running the model.
CREATE TABLE IF NOT EXISTS research_answers (
    job_id TEXT NOT NULL,
    answer_id TEXT NOT NULL,
    answer_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (job_id, answer_id)
);