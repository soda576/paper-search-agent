CREATE TABLE IF NOT EXISTS qa_attempt_audits (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id TEXT NOT NULL UNIQUE,
    job_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS qa_attempts_by_question
    ON qa_attempt_audits(job_id, question_id, sequence);
