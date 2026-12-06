-- Runs once, on first Postgres start (empty volume)

-- One row per graded image (written by stream-processor)
CREATE TABLE IF NOT EXISTS screenings (
    id            BIGSERIAL PRIMARY KEY,
    image_id      TEXT        NOT NULL UNIQUE,
    patient_id    TEXT        NOT NULL,
    center_id     TEXT        NOT NULL,
    center_city   TEXT,
    camera_id     TEXT,
    captured_at   TIMESTAMPTZ NOT NULL,
    processed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    grade         SMALLINT    NOT NULL CHECK (grade BETWEEN 0 AND 4),
    label         TEXT        NOT NULL,
    confidence    REAL        NOT NULL,
    is_urgent     BOOLEAN     NOT NULL,
    inference_ms  REAL,
    latency_ms    REAL,       -- capture to result, end to end
    true_grade    SMALLINT    -- ground truth, simulation only
);

CREATE INDEX IF NOT EXISTS idx_screenings_processed_at ON screenings (processed_at);
CREATE INDEX IF NOT EXISTS idx_screenings_center ON screenings (center_id);
CREATE INDEX IF NOT EXISTS idx_screenings_urgent ON screenings (processed_at) WHERE is_urgent;

-- Daily aggregates (written by batch layer)
CREATE TABLE IF NOT EXISTS daily_stats (
    day             DATE    NOT NULL,
    center_id       TEXT    NOT NULL,
    total           INTEGER NOT NULL,
    urgent          INTEGER NOT NULL,
    avg_latency_ms  REAL,
    PRIMARY KEY (day, center_id)
);
