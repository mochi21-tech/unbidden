# -*- coding: utf-8 -*-
"""SQLite の接続と DDL（仕様書 ①-2）。台帳 `events` に書く道具もここ。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import sqlite_vec

from . import config
from .event_date import now_iso

LAYERS = ("raw", "memory", "event", "dream", "diary")
LINK_KINDS = ("near", "tag", "cause", "conflict", "source", "dream")

DDL = f"""
CREATE TABLE IF NOT EXISTS memories (
  id             INTEGER PRIMARY KEY,
  layer          TEXT    NOT NULL CHECK (layer IN ('raw','memory','event','dream','diary')),
  heading        TEXT,
  quote          TEXT,
  content        TEXT    NOT NULL,
  session_id     TEXT    NOT NULL,
  source         TEXT    NOT NULL DEFAULT 'manual',
  created_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  event_date     TEXT,
  event_date_end TEXT,
  arousal        REAL    NOT NULL DEFAULT 0.5,
  surprise       REAL,
  heat           REAL    NOT NULL DEFAULT 0.0,
  heat_at        TEXT,
  tags           TEXT    NOT NULL DEFAULT '[]',
  valid_from     TEXT,
  valid_to       TEXT,
  archived_at    TEXT,
  dedupe_key     TEXT    UNIQUE,
  origin         TEXT    NOT NULL DEFAULT 'local' CHECK (origin IN ('d1','local')),
  updated_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_mem_layer_date ON memories(layer, event_date);
CREATE INDEX IF NOT EXISTS idx_mem_session    ON memories(session_id);
CREATE INDEX IF NOT EXISTS idx_mem_heat       ON memories(heat DESC) WHERE archived_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_mem_created    ON memories(created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  heading, quote, content,
  content='memories', content_rowid='id', tokenize='trigram'
);

-- layer を partition key に（raw が 97% を占めるので、記憶の層だけを引く時に KNN が raw で埋まらないように・9/20）
CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
  id        INTEGER PRIMARY KEY,
  layer     TEXT PARTITION KEY,
  embedding float[{config.EMBED_DIM}]
);

CREATE TABLE IF NOT EXISTS links (
  from_id    INTEGER NOT NULL REFERENCES memories(id),
  to_id      INTEGER NOT NULL REFERENCES memories(id),
  kind       TEXT    NOT NULL CHECK (kind IN ('near','tag','cause','conflict','source','dream')),
  weight     REAL    NOT NULL DEFAULT 1.0,
  created_by TEXT    NOT NULL,
  created_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  note       TEXT,
  PRIMARY KEY (from_id, to_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_links_to ON links(to_id, kind);

CREATE TABLE IF NOT EXISTS events (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  actor      TEXT    NOT NULL,
  kind       TEXT    NOT NULL,
  memory_id  INTEGER,
  payload    TEXT    NOT NULL DEFAULT '{{}}'
);
CREATE INDEX IF NOT EXISTS idx_events_mem ON events(memory_id);
CREATE INDEX IF NOT EXISTS idx_events_at  ON events(at);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind, id);

CREATE TABLE IF NOT EXISTS shown (
  session_id TEXT    NOT NULL,
  memory_id  INTEGER NOT NULL,
  turn       INTEGER NOT NULL,
  used       INTEGER NOT NULL DEFAULT 0,
  at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  PRIMARY KEY (session_id, memory_id)
);

CREATE TABLE IF NOT EXISTS catalog (
  built_at   TEXT    NOT NULL,
  rank       INTEGER NOT NULL,
  memory_id  INTEGER NOT NULL REFERENCES memories(id),
  section    TEXT    NOT NULL CHECK (section IN ('now','promise')),
  PRIMARY KEY (built_at, rank)
);

CREATE TABLE IF NOT EXISTS night_cursor (
  step       TEXT    PRIMARY KEY,
  done_upto  TEXT    NOT NULL,
  updated_at TEXT    NOT NULL
);

-- 先回りが「直前の入力」を覚えておく場所（同じ話の続きの判定・③-3）
CREATE TABLE IF NOT EXISTS hook_state (
  session_id TEXT PRIMARY KEY,
  last_embedding BLOB,
  turn       INTEGER NOT NULL DEFAULT 0,
  at         TEXT NOT NULL
);

-- FTS の同期トリガ（外部コンテンツ表。archived の行は入れない: archive/restore で出し入れする）
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, heading, quote, content)
    SELECT new.id, new.heading, new.quote, new.content WHERE new.archived_at IS NULL;
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories WHEN old.archived_at IS NULL BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, heading, quote, content)
    VALUES('delete', old.id, old.heading, old.quote, old.content);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE OF heading, quote, content, archived_at ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, heading, quote, content)
    SELECT 'delete', old.id, old.heading, old.quote, old.content WHERE old.archived_at IS NULL;
  INSERT INTO memories_fts(rowid, heading, quote, content)
    SELECT new.id, new.heading, new.quote, new.content WHERE new.archived_at IS NULL;
END;
"""


def connect(path: Path | None = None, busy_ms: int = 5000, create: bool = True) -> sqlite3.Connection:
    """WAL・busy_timeout・sqlite-vec を効かせた接続を返す。"""
    p = path or config.db_path()
    if not create and not p.exists():
        raise FileNotFoundError(str(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: Python が勝手に BEGIN しない。トランザクションは全部こちらで BEGIN IMMEDIATE / COMMIT
    conn = sqlite3.connect(str(p), timeout=busy_ms / 1000.0, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(f"PRAGMA busy_timeout = {int(busy_ms)}")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    conn.commit()
    _fix_delete_trigger(conn)
    ensure_vec_partition(conn)


def _fix_delete_trigger(conn: sqlite3.Connection) -> None:
    """9/20 以前に作った mem_ad（WHEN 無し）だと、archive 済みの行を purge した時に FTS の delete が二度入って索引が壊れる（Codex）。"""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='mem_ad'").fetchone()
    if row and "WHEN old.archived_at IS NULL" not in (row[0] or ""):
        conn.execute("DROP TRIGGER mem_ad")
        conn.executescript(DDL[DDL.index("CREATE TRIGGER IF NOT EXISTS mem_ad"):DDL.index("CREATE TRIGGER IF NOT EXISTS mem_au")])
        conn.commit()


def ensure_vec_partition(conn: sqlite3.Connection) -> bool:
    """古い memories_vec（layer 列なし）なら partition key 付きに組み直す（ベクトルは写すだけ・焼き直さない）。"""
    try:
        conn.execute("SELECT layer FROM memories_vec LIMIT 0")
        return False
    except sqlite3.OperationalError:
        pass
    dim = config.EMBED_DIM
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(f"CREATE VIRTUAL TABLE memories_vec_new USING vec0(id INTEGER PRIMARY KEY, layer TEXT PARTITION KEY, embedding float[{dim}])")
        conn.execute("INSERT INTO memories_vec_new(id, layer, embedding) SELECT v.id, m.layer, v.embedding FROM memories_vec v JOIN memories m ON m.id = v.id WHERE m.archived_at IS NULL")
        conn.execute("DROP TABLE memories_vec")
        conn.execute(f"CREATE VIRTUAL TABLE memories_vec USING vec0(id INTEGER PRIMARY KEY, layer TEXT PARTITION KEY, embedding float[{dim}])")
        conn.execute("INSERT INTO memories_vec(id, layer, embedding) SELECT id, layer, embedding FROM memories_vec_new")
        conn.execute("DROP TABLE memories_vec_new")
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def log_event(conn: sqlite3.Connection, actor: str, kind: str, memory_id: int | None = None,
              payload: dict[str, Any] | None = None) -> int:
    """台帳に一行。呼び出し側のトランザクションの中で使う（ここでは commit しない）。"""
    cur = conn.execute(
        "INSERT INTO events(at, actor, kind, memory_id, payload) VALUES (?,?,?,?,?)",
        (now_iso(), actor, kind, memory_id, json.dumps(payload or {}, ensure_ascii=False)),
    )
    return int(cur.lastrowid)


def next_local_id(conn: sqlite3.Connection) -> int:
    """ローカル新規の id（①-5）。BEGIN IMMEDIATE の中で呼ぶこと。"""
    row = conn.execute("SELECT MAX(id) FROM memories").fetchone()
    mx = int(row[0] or 0)
    # purge で最大 id が消えても同じ id を振り直さない（台帳に残る save の最大 id が高水位・Codex 9/20）
    hw = conn.execute("SELECT MAX(memory_id) FROM events WHERE kind IN ('save','purge') AND memory_id IS NOT NULL").fetchone()
    hwm = int(hw[0] or 0)
    return max(mx + 1, hwm + 1, config.LOCAL_ID_START)


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    if "tags" in d and isinstance(d["tags"], str):
        try:
            d["tags"] = json.loads(d["tags"])
        except Exception:
            d["tags"] = []
    return d
