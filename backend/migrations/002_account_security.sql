ALTER TABLE users ADD COLUMN verified_at timestamptz;

-- One row per logged-in device. Logging in again is the only effect of dropping the old rows.
DROP TABLE sessions;
CREATE TABLE sessions (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id       uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    token_hash    bytea NOT NULL UNIQUE,
    previous_hash bytea,
    rotated_at    timestamptz NOT NULL DEFAULT now(),
    expires_at    timestamptz NOT NULL
);
CREATE INDEX ON sessions (user_id);
CREATE INDEX ON sessions (previous_hash);

CREATE TABLE email_codes (
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    purpose    text NOT NULL CHECK (purpose IN ('verify', 'reset')),
    code_hash  bytea NOT NULL,
    attempts   int NOT NULL DEFAULT 0,
    expires_at timestamptz NOT NULL,
    PRIMARY KEY (user_id, purpose)
);

CREATE TABLE rate_limits (
    key         text PRIMARY KEY,
    count       int NOT NULL,
    window_ends timestamptz NOT NULL
);

ALTER TABLE papers ADD COLUMN size_bytes bigint;
UPDATE papers SET size_bytes = octet_length(f.data) FROM paper_files f WHERE f.paper_id = papers.id;
ALTER TABLE papers ALTER COLUMN size_bytes SET NOT NULL;
