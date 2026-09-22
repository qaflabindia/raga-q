-- Raga-Q schema (PostgreSQL 14+). The API also creates these tables on startup.
CREATE TABLE IF NOT EXISTS audio_clips (
    id                  SERIAL PRIMARY KEY,
    filename            VARCHAR(255) NOT NULL,
    raga_label          VARCHAR(64),
    audio_wav           BYTEA NOT NULL,            -- 60 s, 16 kHz mono PCM WAV blob
    sample_rate         INTEGER NOT NULL,
    duration_sec        DOUBLE PRECISION NOT NULL,
    source_sample_rate  INTEGER NOT NULL,
    source_channels     INTEGER NOT NULL,
    start_offset_sec    DOUBLE PRECISION NOT NULL DEFAULT 0,
    tonic_hz            DOUBLE PRECISION NOT NULL,
    tonic_source        VARCHAR(16) NOT NULL,      -- 'user' | 'estimated'
    features            JSONB NOT NULL,            -- swara profile (12), 10-cent histogram (120)
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_audio_clips_raga_label ON audio_clips (raga_label);

CREATE TABLE IF NOT EXISTS quantum_models (
    id              SERIAL PRIMARY KEY,
    name            VARCHAR(128) NOT NULL,
    backend         VARCHAR(32) NOT NULL,
    n_qubits        INTEGER NOT NULL,
    layers          INTEGER NOT NULL,
    bandwidth       DOUBLE PRECISION NOT NULL DEFAULT 0.3,  -- angle scale for the embedding
    shots           INTEGER NOT NULL,
    train_clip_ids  JSONB NOT NULL,
    train_features  JSONB NOT NULL,
    train_labels    JSONB NOT NULL,
    kernel_matrix   JSONB NOT NULL,
    config          JSONB,                         -- v2: feature set, entangler, C, feature pipeline, tuning report
    metrics         JSONB NOT NULL,                -- LOO metrics: quantum vs classical RBF
    run_metadata    JSONB NOT NULL,                -- device, calibration time, job id, cost
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE quantum_models ADD COLUMN IF NOT EXISTS config JSONB;   -- upgrade from v1

CREATE TABLE IF NOT EXISTS predictions (
    id              SERIAL PRIMARY KEY,
    clip_id         INTEGER NOT NULL REFERENCES audio_clips(id) ON DELETE CASCADE,
    model_id        INTEGER NOT NULL REFERENCES quantum_models(id) ON DELETE CASCADE,
    predicted_raga  VARCHAR(64) NOT NULL,
    scores          JSONB NOT NULL,
    kernel_row      JSONB NOT NULL,
    backend         VARCHAR(32) NOT NULL,
    shots           INTEGER NOT NULL,
    run_metadata    JSONB NOT NULL,
    qasm_example    TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_predictions_clip_id ON predictions (clip_id);
