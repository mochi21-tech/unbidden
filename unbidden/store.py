# -*- coding: utf-8 -*-
"""記憶の出し入れ（状態遷移表 ①-4 の実装）。何をしても `events` に一行。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

import numpy as np

from . import config
from .db import log_event, next_local_id, row_to_dict
from .embedding import Encoder, cos_from_l2, embed_source, pack
from .event_date import extract_event_date, now_iso, today_jst

MAX_CONTENT = 100_000


def make_heading(content: str, limit: int = config.HEADING_MAX) -> str:
    """見出しが無い時の既定: 本文の一行目を 40 字で。"""
    for line in (content or "").splitlines():
        s = line.strip().lstrip("#-*> ").strip()
        if s:
            return s[:limit]
    return (content or "")[:limit]


def clean_heading(h: str | None, limit: int = config.HEADING_MAX) -> str | None:
    if h is None:
        return None
    s = " ".join(str(h).split())
    return s[:limit] if s else None


def layer_for_source(source: str) -> str:
    """引っ越し時の写像（①-1）。"""
    s = (source or "").lower()
    if "log" in s:          # log・discord_log など、log を含めば生ログ
        return "raw"
    if "summary" in s:
        return "event"
    if s == "diary":
        return "diary"
    return "memory"


def measure_surprise(conn: sqlite3.Connection, vec: np.ndarray, exclude_id: int | None = None) -> float | None:
    """既存との最近傍距離（cos 距離 = 1 − cos）。遠いほど高い。"""
    try:
        rows = conn.execute(
            "SELECT id, distance FROM memories_vec WHERE embedding MATCH ? AND k = 2 ORDER BY distance",
            (pack(vec),),
        ).fetchall()
    except sqlite3.OperationalError:
        return None
    for r in rows:
        if exclude_id is not None and int(r["id"]) == exclude_id:
            continue
        return round(1.0 - cos_from_l2(float(r["distance"])), 4)
    return None


def save(conn: sqlite3.Connection, enc: Encoder | None, *, content: str, session_id: str,
         source: str = "manual", layer: str = "memory", arousal: float = 0.5,
         tags: list[str] | None = None, heading: str | None = None, quote: str | None = None,
         actor: str = "assistant", origin: str = "local", memory_id: int | None = None,
         created_at: str | None = None, event_date: str | None = None, event_date_end: str | None = None,
         dedupe_key: str | None = None, surprise: float | None = None, measure: bool = True,
         vec: np.ndarray | None = None, valid_from: str | None = None) -> int:
    """一枚保存する。呼び出し側が BEGIN していなければここで取る。"""
    if not content:
        raise ValueError("content は空にできません")
    if len(content) > MAX_CONTENT:
        raise ValueError(f"content が長すぎます: {len(content)} > {MAX_CONTENT}")
    if layer not in ("raw", "memory", "event", "dream", "diary"):
        raise ValueError(f"layer が不正: {layer}")
    arousal = max(0.0, min(1.0, float(arousal)))
    tags = [str(t) for t in (tags or []) if str(t).strip()]
    if layer != "raw":
        heading = clean_heading(heading) or make_heading(content)
    else:
        heading = None
    if event_date is None:
        r = extract_event_date(session_id)
        if r is None:
            t = today_jst()
            r = (t, t)
        event_date, event_date_end = r
    elif event_date_end is None:
        event_date_end = event_date
    if vec is None and enc is not None:
        vec = enc.encode_doc(embed_source(layer, heading, quote, content))
    if surprise is None and measure and vec is not None:
        surprise = measure_surprise(conn, vec)

    own_tx = not conn.in_transaction
    if own_tx:
        conn.execute("BEGIN IMMEDIATE")
    try:
        if memory_id is None:
            memory_id = next_local_id(conn)
        now = now_iso()
        conn.execute(
            """INSERT INTO memories(id, layer, heading, quote, content, session_id, source, created_at,
                 event_date, event_date_end, arousal, surprise, heat, heat_at, tags, valid_from, dedupe_key, origin, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,NULL,?,?,?,?,?)""",
            (memory_id, layer, heading, quote, content, session_id, source, created_at or now,
             event_date, event_date_end, arousal, surprise, json.dumps(tags, ensure_ascii=False),
             valid_from, dedupe_key, origin, now),
        )
        if vec is not None:
            conn.execute("INSERT INTO memories_vec(id, layer, embedding) VALUES (?, ?, ?)", (memory_id, layer, pack(vec)))
        log_event(conn, actor, "save", memory_id,
                  {"layer": layer, "source": source, "arousal": arousal, "surprise": surprise, "origin": origin})
        if own_tx:
            conn.commit()
    except Exception:
        if own_tx:
            conn.rollback()
        raise
    return int(memory_id)


def get(conn: sqlite3.Connection, memory_id: int, include_archived: bool = False) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    d = row_to_dict(row)
    if d and d.get("archived_at") and not include_archived:
        return None
    return d


def links_of(conn: sqlite3.Connection, memory_id: int, limit: int = 20) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT l.kind, l.weight, l.note,
                  CASE WHEN l.from_id = ? THEN l.to_id ELSE l.from_id END AS other_id,
                  m.heading, m.layer, m.event_date
           FROM links l JOIN memories m ON m.id = CASE WHEN l.from_id = ? THEN l.to_id ELSE l.from_id END
           WHERE (l.from_id = ? OR l.to_id = ?) AND m.archived_at IS NULL
           ORDER BY l.weight DESC LIMIT ?""",
        (memory_id, memory_id, memory_id, memory_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def open_memory(conn: sqlite3.Connection, memory_id: int) -> dict[str, Any] | None:
    """札の裏を開く（本文・quote・線）。"""
    d = get(conn, memory_id, include_archived=True)
    if d is None:
        return None
    d["links"] = links_of(conn, memory_id)
    return d


def _reembed(conn: sqlite3.Connection, enc: Encoder | None, memory_id: int) -> None:
    if enc is None:
        return
    row = conn.execute("SELECT layer, heading, quote, content, archived_at FROM memories WHERE id=?", (memory_id,)).fetchone()
    if row is None:
        return
    conn.execute("DELETE FROM memories_vec WHERE id = ?", (memory_id,))
    if row["archived_at"] is None:
        vec = enc.encode_doc(embed_source(row["layer"], row["heading"], row["quote"], row["content"]))
        conn.execute("INSERT INTO memories_vec(id, layer, embedding) VALUES (?, ?, ?)", (memory_id, row["layer"], pack(vec)))


def update(conn: sqlite3.Connection, enc: Encoder | None, memory_id: int, *, heading: str | None = None,
           arousal: float | None = None, tags: list[str] | None = None, quote: str | None = None,
           valid_to: str | None = None, actor: str = "assistant") -> dict[str, Any]:
    """retitle / reweigh / retag / supersede（①-4）。quote は空の時だけ入れられる（原文は不変）。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = get(conn, memory_id, include_archived=True)
        if row is None:
            raise ValueError(f"ID {memory_id} の記憶が見つかりません")
        changed: list[str] = []
        now = now_iso()
        if heading is not None:
            h = clean_heading(heading)
            if h and h != row["heading"]:
                conn.execute("UPDATE memories SET heading=?, updated_at=? WHERE id=?", (h, now, memory_id))
                log_event(conn, actor, "retitle", memory_id, {"before": row["heading"], "after": h, "by": actor})
                changed.append("heading")
        if arousal is not None:
            a = max(0.0, min(1.0, float(arousal)))
            if a != float(row["arousal"]):
                conn.execute("UPDATE memories SET arousal=?, updated_at=? WHERE id=?", (a, now, memory_id))
                log_event(conn, actor, "reweigh", memory_id, {"before": row["arousal"], "after": a})
                changed.append("arousal")
        if tags is not None:
            t = [str(x) for x in tags if str(x).strip()]
            if t != row["tags"]:
                conn.execute("UPDATE memories SET tags=?, updated_at=? WHERE id=?",
                             (json.dumps(t, ensure_ascii=False), now, memory_id))
                log_event(conn, actor, "retag", memory_id, {"before": row["tags"], "after": t})
                changed.append("tags")
        if quote is not None:
            if row["quote"]:
                raise ValueError("quote は原文・不変です（既に入っている）")
            q = quote.strip()
            if q:
                conn.execute("UPDATE memories SET quote=?, updated_at=? WHERE id=?", (q, now, memory_id))
                log_event(conn, actor, "quote", memory_id, {"after": q})
                changed.append("quote")
        if valid_to is not None:
            conn.execute("UPDATE memories SET valid_to=?, updated_at=? WHERE id=?", (valid_to, now, memory_id))
            log_event(conn, actor, "supersede", memory_id, {"old": memory_id, "valid_to": valid_to})
            changed.append("valid_to")
        if any(c in changed for c in ("heading", "quote", "tags")):
            _reembed(conn, enc, memory_id)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    d = get(conn, memory_id, include_archived=True) or {}
    d["status"] = "updated" if changed else "no_changes"
    d["changed"] = changed
    return d


def archive(conn: sqlite3.Connection, memory_id: int, reason: str = "", actor: str = "assistant") -> bool:
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT archived_at FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            conn.rollback()
            return False
        if row["archived_at"] is None:
            conn.execute("UPDATE memories SET archived_at=?, updated_at=? WHERE id=?", (now_iso(), now_iso(), memory_id))
            conn.execute("DELETE FROM memories_vec WHERE id = ?", (memory_id,))
            log_event(conn, actor, "archive", memory_id, {"reason": reason})
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def restore(conn: sqlite3.Connection, enc: Encoder | None, memory_id: int, actor: str = "assistant") -> bool:
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT archived_at FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            conn.rollback()
            return False
        if row["archived_at"] is not None:
            conn.execute("UPDATE memories SET archived_at=NULL, updated_at=? WHERE id=?", (now_iso(), memory_id))
            _reembed(conn, enc, memory_id)
            log_event(conn, actor, "restore", memory_id, {})
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def purge(conn: sqlite3.Connection, memory_id: int, by: str = "user") -> bool:
    """物理削除（手動の儀式・①-4）。台帳には id と時刻だけ残す。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT id FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            conn.rollback()
            return False
        conn.execute("DELETE FROM memories_vec WHERE id = ?", (memory_id,))
        conn.execute("DELETE FROM links WHERE from_id = ? OR to_id = ?", (memory_id, memory_id))
        conn.execute("DELETE FROM shown WHERE memory_id = ?", (memory_id,))
        conn.execute("DELETE FROM catalog WHERE memory_id = ?", (memory_id,))
        conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        log_event(conn, by, "purge", memory_id, {"by": by})
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def add_link(conn: sqlite3.Connection, from_id: int, to_id: int, kind: str, weight: float = 1.0,
             created_by: str = "assistant", note: str | None = None) -> bool:
    """線を一本（同じ組と種類なら二度張らない）。呼び出し側のトランザクションの中でも外でも使える。"""
    if from_id == to_id:
        return False
    own_tx = not conn.in_transaction
    if own_tx:
        conn.execute("BEGIN IMMEDIATE")
    try:
        cur = conn.execute(
            "INSERT OR IGNORE INTO links(from_id, to_id, kind, weight, created_by, created_at, note) VALUES (?,?,?,?,?,?,?)",
            (from_id, to_id, kind, float(weight), created_by, now_iso(), note),
        )
        if cur.rowcount:
            log_event(conn, created_by, "link", from_id, {"from": from_id, "to": to_id, "kind": kind, "weight": weight})
        if own_tx:
            conn.commit()
    except Exception:
        if own_tx:
            conn.rollback()
        raise
    return bool(cur.rowcount)


# ---- 先回りの表（shown）と温度 ----

def record_shown(conn: sqlite3.Connection, session_id: str, ids: list[int], chars: int) -> int:
    """添えた札を表に。戻り値はこのセッションの往復番号。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT COALESCE(MAX(turn),0) FROM shown WHERE session_id=?", (session_id,)).fetchone()
        turn = int(row[0]) + 1
        now = now_iso()
        for i in ids:
            conn.execute("INSERT OR IGNORE INTO shown(session_id, memory_id, turn, used, at) VALUES (?,?,?,0,?)",
                         (session_id, int(i), turn, now))
        log_event(conn, "hook_in", "show", None, {"session_id": session_id, "turn": turn, "ids": ids, "chars": chars})
        conn.commit()
        return turn
    except Exception:
        conn.rollback()
        raise


def apply_used(conn: sqlite3.Connection, session_id: str, ids: list[int]) -> dict[str, list[int]]:
    """[used:] の申告を shown と照合して温める（③-4）。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        shown = {int(r[0]) for r in conn.execute("SELECT memory_id FROM shown WHERE session_id=?", (session_id,))}
        ids = list(dict.fromkeys(ids))    # 一回の申告の中の重複は一つに（[used: 1, 1] で二度温めない・Codex）
        used = [i for i in ids if i in shown]
        ignored = [i for i in ids if i not in shown]
        now = now_iso()
        for i in used:
            conn.execute("UPDATE memories SET heat = heat + 1, heat_at = ? WHERE id = ?", (now, i))
            conn.execute("UPDATE shown SET used = 1 WHERE session_id = ? AND memory_id = ?", (session_id, i))
        if used or ignored:
            log_event(conn, "hook_stop", "use", None, {"session_id": session_id, "ids": used, "ignored": ignored})
        conn.commit()
        return {"used": used, "ignored": ignored}
    except Exception:
        conn.rollback()
        raise


def dedupe_key_for_chunks(chunk_ids: list[int]) -> str:
    h = hashlib.sha256(",".join(str(i) for i in sorted(set(chunk_ids))).encode()).hexdigest()
    return "ev:" + h
