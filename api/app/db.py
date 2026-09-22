"""PostgreSQL persistence (SQLAlchemy 2). Audio is stored as a BYTEA blob."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import (JSON, DateTime, Float, ForeignKey, Integer, LargeBinary, String,
                        Text, create_engine)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL",
                         "postgresql+psycopg://raga:raga@localhost:5432/ragaq")

JSONType = JSON().with_variant(JSONB(), "postgresql")


def _now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class AudioClip(Base):
    __tablename__ = "audio_clips"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    raga_label: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    audio_wav: Mapped[bytes] = mapped_column(LargeBinary)            # BYTEA blob, 16 kHz mono
    sample_rate: Mapped[int] = mapped_column(Integer)
    duration_sec: Mapped[float] = mapped_column(Float)
    source_sample_rate: Mapped[int] = mapped_column(Integer)
    source_channels: Mapped[int] = mapped_column(Integer)
    start_offset_sec: Mapped[float] = mapped_column(Float, default=0.0)
    tonic_hz: Mapped[float] = mapped_column(Float)
    tonic_source: Mapped[str] = mapped_column(String(16))
    features: Mapped[dict] = mapped_column(JSONType)                   # swara profile, histogram
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class QuantumModel(Base):
    __tablename__ = "quantum_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    backend: Mapped[str] = mapped_column(String(32))
    n_qubits: Mapped[int] = mapped_column(Integer)
    layers: Mapped[int] = mapped_column(Integer)
    bandwidth: Mapped[float] = mapped_column(Float, default=0.3)
    shots: Mapped[int] = mapped_column(Integer)
    train_clip_ids: Mapped[list] = mapped_column(JSONType)
    train_features: Mapped[list] = mapped_column(JSONType)
    train_labels: Mapped[list] = mapped_column(JSONType)
    kernel_matrix: Mapped[list] = mapped_column(JSONType)
    config: Mapped[dict | None] = mapped_column(JSONType, nullable=True)   # v2: features, entangler, C, pipeline, tuning
    metrics: Mapped[dict] = mapped_column(JSONType)                    # LOO quantum vs classical
    run_metadata: Mapped[dict] = mapped_column(JSONType)               # device, calibration, cost
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    clip_id: Mapped[int] = mapped_column(ForeignKey("audio_clips.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("quantum_models.id", ondelete="CASCADE"))
    predicted_raga: Mapped[str] = mapped_column(String(64))
    scores: Mapped[dict] = mapped_column(JSONType)
    kernel_row: Mapped[list] = mapped_column(JSONType)
    backend: Mapped[str] = mapped_column(String(32))
    shots: Mapped[int] = mapped_column(Integer)
    run_metadata: Mapped[dict] = mapped_column(JSONType)
    qasm_example: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)
    if engine.dialect.name == "postgresql":            # upgrade a v1 database in place
        from sqlalchemy import text
        with engine.begin() as con:
            con.execute(text("ALTER TABLE quantum_models ADD COLUMN IF NOT EXISTS config JSONB"))


def get_session():
    with SessionLocal() as s:
        yield s
