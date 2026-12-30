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
