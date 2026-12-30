CREATE TABLE IF NOT EXISTS manuscripts (
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (topic_id, source_id, revision)
);
