"""SQLite schema and idempotent additive migrations for Second Mind.

Stores raw redacted transcripts, full-text search indexes (FTS5), extracted
candidates, resolved facts, entity mentions, provenance links, capture drain
state, and audit tables in a single WAL-mode SQLite file.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY,
  project_dir TEXT NOT NULL,
  path TEXT NOT NULL,
  started_at TEXT,
  ended_at TEXT,
  cwd TEXT,
  summary TEXT,
  distilled_at TEXT,
  provider TEXT NOT NULL DEFAULT 'claude',
  parent_session_id TEXT
);

CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  uuid TEXT,
  ts TEXT,
  role TEXT,
  kind TEXT,
  text TEXT,
  tool_name TEXT,
  truncated INTEGER DEFAULT 0,
  blob_sha256 TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  text, content='messages', content_rowid='id'
);

CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id);

CREATE TABLE IF NOT EXISTS ingest_cursor(
  path TEXT PRIMARY KEY,
  byte_offset INTEGER NOT NULL,
  mtime TEXT
);

CREATE TABLE IF NOT EXISTS candidates(
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  norm_key TEXT NOT NULL,
  index_keys TEXT,
  entities TEXT,
  extracted_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  anchor TEXT,
  spo_key TEXT,
  expires_on TEXT,
  tier TEXT,
  distill_provider TEXT,
  distill_model TEXT
);

CREATE INDEX IF NOT EXISTS candidates_session ON candidates(session_id);

CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  norm_key TEXT NOT NULL,
  index_keys TEXT,
  valid_from TEXT,
  valid_to TEXT,
  created_at TEXT NOT NULL,
  expired_at TEXT,
  status TEXT NOT NULL DEFAULT 'active',
  block_key TEXT,
  anchor TEXT,
  spo_key TEXT,
  expires_on TEXT,
  tier TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS facts_active_key
  ON facts(kind, norm_key) WHERE expired_at IS NULL;

CREATE INDEX IF NOT EXISTS facts_block_key
  ON facts(block_key) WHERE expired_at IS NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  text, index_keys, content='facts', content_rowid='id'
);

CREATE TABLE IF NOT EXISTS provenance(
  fact_id INTEGER NOT NULL,
  session_id TEXT NOT NULL,
  message_uuid TEXT,
  observed_at TEXT,
  source TEXT,
  UNIQUE(fact_id, session_id, message_uuid)
);

CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  type TEXT
);

CREATE TABLE IF NOT EXISTS mentions(
  entity_id INTEGER NOT NULL,
  fact_id INTEGER NOT NULL,
  UNIQUE(entity_id, fact_id)
);

CREATE TABLE IF NOT EXISTS run_log(
  run_id INTEGER PRIMARY KEY,
  started TEXT,
  finished TEXT,
  files_read INTEGER,
  lines INTEGER,
  errors TEXT
);

CREATE TABLE IF NOT EXISTS query_log(
  ts TEXT NOT NULL,
  tool TEXT NOT NULL,
  args TEXT,
  result_count INTEGER
);

CREATE TABLE IF NOT EXISTS contradictions(
  id INTEGER PRIMARY KEY,
  winner_fact_id INTEGER NOT NULL,
  loser_fact_id INTEGER NOT NULL,
  rule TEXT NOT NULL,
  evidence TEXT,
  decided_at TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'proposed',
  reversed_at TEXT,
  reversed_reason TEXT
);

CREATE INDEX IF NOT EXISTS contradictions_state_decided
  ON contradictions(state, decided_at);

CREATE TABLE IF NOT EXISTS loop_closures(
  id INTEGER PRIMARY KEY,
  decision_id TEXT NOT NULL,
  loop_fact_id INTEGER NOT NULL REFERENCES facts(id),
  closing_fact_id INTEGER REFERENCES facts(id),
  method TEXT NOT NULL,
  block_source TEXT,
  block_score REAL,
  judge_model TEXT,
  prompt_version TEXT,
  judge_verdict TEXT,
  judge_confidence REAL,
  judge_evidence TEXT,
  decided_at TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'proposed',
  reversed_at TEXT,
  reversed_reason TEXT
);

CREATE INDEX IF NOT EXISTS loop_closures_state_decided
  ON loop_closures(state, decided_at);

CREATE TABLE IF NOT EXISTS candidate_watch(
  candidate_id INTEGER PRIMARY KEY,
  first_seen_run TEXT NOT NULL,
  runs_seen INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS chunk_failures(
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL,
  chunk_sha256 TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 1,
  last_reason TEXT,
  stdout_tail TEXT,
  last_attempt_at TEXT NOT NULL,
  disabled INTEGER NOT NULL DEFAULT 0,
  UNIQUE(session_id, chunk_sha256)
);

CREATE TABLE IF NOT EXISTS drain_cursor(
  path TEXT PRIMARY KEY,
  byte_offset INTEGER NOT NULL,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS in_flight(
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL,
  provider TEXT NOT NULL,
  cwd TEXT,
  text TEXT NOT NULL,
  ts TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  closed_at TEXT
);

CREATE INDEX IF NOT EXISTS in_flight_session ON in_flight(session_id);
"""


def connect(db_path: str | Path, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open a read-write WAL connection with foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
    return conn


def connect_readonly(db_path: str | Path, *, busy_timeout_ms: int = 4000) -> sqlite3.Connection:
    """Open an existing database strictly read-only without creating a file."""
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Second Mind database not found: {path}")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_columns(conn: sqlite3.Connection, table: str, specs: tuple[tuple[str, str], ...]) -> None:
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for col, decl in specs:
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def create_schema(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes and apply additive column migrations safely."""
    conn.executescript(SCHEMA_SQL)
    _ensure_columns(
        conn,
        "sessions",
        (
            ("provider", "TEXT NOT NULL DEFAULT 'claude'"),
            ("parent_session_id", "TEXT"),
        ),
    )
    _ensure_columns(
        conn,
        "facts",
        (
            ("block_key", "TEXT"),
            ("anchor", "TEXT"),
            ("spo_key", "TEXT"),
            ("expires_on", "TEXT"),
            ("tier", "TEXT"),
        ),
    )
    _ensure_columns(
        conn,
        "candidates",
        (
            ("anchor", "TEXT"),
            ("spo_key", "TEXT"),
            ("expires_on", "TEXT"),
            ("tier", "TEXT"),
            ("distill_provider", "TEXT"),
            ("distill_model", "TEXT"),
        ),
    )
    _ensure_columns(
        conn,
        "provenance",
        (
            ("observed_at", "TEXT"),
            ("source", "TEXT"),
        ),
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS facts_block_key ON facts(block_key) WHERE expired_at IS NULL"
    )
    conn.commit()
