CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email         text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE sessions (
    token_hash bytea PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);
CREATE INDEX ON sessions (user_id);

-- Each paper is also its own ingestion job.
CREATE TABLE papers (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    sha256     bytea NOT NULL,
    filename   text NOT NULL,
    status     text NOT NULL DEFAULT 'queued'
               CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    page_count int,
    error      text,
    attempts   int NOT NULL DEFAULT 0,
    -- queued: earliest start. processing: when the claim expires.
    run_after  timestamptz NOT NULL DEFAULT now(),
    -- Changes on every claim, so a worker that lost its claim cannot write.
    claim_id   uuid,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, sha256)
);
CREATE INDEX ON papers (run_after) WHERE status IN ('queued', 'processing');

CREATE TABLE paper_files (
    paper_id uuid PRIMARY KEY REFERENCES papers ON DELETE CASCADE,
    data     bytea NOT NULL
);

CREATE TABLE chunks (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    paper_id  uuid NOT NULL REFERENCES papers ON DELETE CASCADE,
    ordinal   int NOT NULL,
    page      int NOT NULL,
    text      text NOT NULL,
    embedding vector(384) NOT NULL,
    UNIQUE (paper_id, ordinal)
);
