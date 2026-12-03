"""Postgres storage (Neon in production, any Postgres locally). The schema is created on first use."""

import threading
from contextlib import contextmanager

import psycopg
from config import env
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL,
    profile     TEXT NOT NULL,
    filename    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS grants (
    id           SERIAL PRIMARY KEY,
    batch_id     INTEGER NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    program      TEXT NOT NULL,
    fields       JSONB NOT NULL,
    text         TEXT NOT NULL,
    text_hash    TEXT NOT NULL,
    closed       BOOLEAN NOT NULL DEFAULT false,
    status       TEXT NOT NULL DEFAULT 'pending',   -- pending / running / done / error
    started_at   TIMESTAMPTZ,
    finished_at  TIMESTAMPTZ,
    error        TEXT,
    result       JSONB
);
CREATE INDEX IF NOT EXISTS grants_batch ON grants(batch_id, position);
CREATE TABLE IF NOT EXISTS corrections (
    id          SERIAL PRIMARY KEY,
    grant_id    INTEGER REFERENCES grants(id) ON DELETE SET NULL,
    profile     TEXT NOT NULL,
    program     TEXT NOT NULL,
    text        TEXT NOT NULL,
    text_hash   TEXT NOT NULL,
    fit         TEXT NOT NULL,                     -- High / Moderate / Low
    note        TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (profile, text_hash)
);
CREATE TABLE IF NOT EXISTS answer_cache (
    key         TEXT PRIMARY KEY,
    answer      JSONB NOT NULL,
    seconds     REAL NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS embeddings (
    text_hash   TEXT PRIMARY KEY,
    vector      BYTEA NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL
);
"""

_ready = False
_lock = threading.Lock()


def url() -> str:
    value = env("DATABASE_URL") or env("POSTGRES_URL")
    if not value:
        raise RuntimeError("DATABASE_URL is not set")
    return value


@contextmanager
def connect():
    """One short-lived connection per request (Neon's pooled endpoint does the pooling)."""
    global _ready
    with psycopg.connect(url(), row_factory=dict_row, autocommit=True, prepare_threshold=None) as conn:
        if not _ready:
            with _lock:
                if not _ready:
                    conn.execute(SCHEMA)
                    _ready = True
        yield conn


def json(value) -> Jsonb:
    return Jsonb(value)


def get_setting(conn, key: str) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = %s", (key,)).fetchone()
    return row["value"] if row else None


def set_setting(conn, key: str, value: str | None) -> None:
    if value is None:
        conn.execute("DELETE FROM settings WHERE key = %s", (key,))
    else:
        conn.execute("INSERT INTO settings (key, value) VALUES (%s, %s) "
                     "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (key, value))
