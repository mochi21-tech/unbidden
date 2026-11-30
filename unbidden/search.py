# -*- coding: utf-8 -*-
"""引く（検索・grep・時系列・サイコロ）と、先回りの候補集め（recall）。"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import config
from .db import row_to_dict
from .embedding import Encoder, cos_from_l2, pack
from .event_date import event_date_filter

DEFAULT_LAYERS = ("memory", "event", "diary")     # 既定の検索対象（①-1）。raw は明示した時だけ
RECALL_LAYERS = ("memory", "event")               # 先回りの対象

_FTS_SPECIAL = re.compile(r'["\(\)\*\^\:\.\{\}\-]')


def _fts_query(q: str) -> str:
    s = _FTS_SPECIAL.sub(" ", q)
    s = re.sub(r"\b(AND|OR|NOT|NEAR)\b", lambda m: m.group().lower(), s)
    return " ".join(s.split())


def _layer_cond(layers: tuple[str, ...] | list[str] | None, p: str = "m.") -> tuple[str, list[str]]:
    if not layers:
        return "", []
    return f" AND {p}layer IN ({','.join('?' for _ in layers)})", list(layers)


def _filters(session_id: str | None, source: str | None, date_from: str | None, date_to: str | None,
             layers: tuple[str, ...] | list[str] | None, p: str = "m.") -> tuple[str, list[Any]]:
    conds: list[str] = [f"{p}archived_at IS NULL"]
    vals: list[Any] = []
    if session_id:
        conds.append(f"{p}session_id LIKE ?")
        vals.append("%" + session_id + "%")
    if source:
        conds.append(f"{p}source LIKE ?")
        vals.append("%" + source + "%")
    dc, dv = event_date_filter(date_from, date_to, p)
    conds.extend(dc)
    vals.extend(dv)
    lc, lv = _layer_cond(layers, p)
    sql = " AND ".join(conds) + lc
    return sql, vals + lv


def score_heat(heat: float, heat_at: str | None, now: datetime | None = None) -> float:
    """温度の鮮度補正（①-6）。蔵の数は動かさず、読む時に掛ける。"""
    if not heat or not heat_at:
        return 0.0
    now = now or datetime.now(timezone.utc)
    try:
        t = datetime.fromisoformat(heat_at.replace("Z", "+00:00"))
    except ValueError:
        return float(heat)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    days = max(0.0, (now - t).total_seconds() / 86400.0)
    return float(heat) * (config.HEAT_DECAY ** days)


def time_decay(created_at: str, arousal: float, halflife_days: int = 30) -> float:
    """検索の並びに使う鮮度（前に使っていた記憶サーバーと同じ式）。arousal が高いほど半減期が伸びる。"""
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return 1.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)   # D1 の古い行は "2026-01-01 12:00:00"（Z 無し）
    age = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
    if age <= 0:
        return 1.0
    hl = halflife_days * (1 + max(0.0, min(1.0, arousal)) * 3)
    return float(0.5 ** (age / hl))


# ---- 全文・ベクトル・融合 ----

def fts(conn: sqlite3.Connection, query: str, top_k: int, session_id=None, source=None,
        date_from=None, date_to=None, layers=DEFAULT_LAYERS) -> list[dict[str, Any]]:
    q = _fts_query(query)
    if not q:
        return []
    where, vals = _filters(session_id, source, date_from, date_to, layers)
    sql = f"""SELECT m.*, rank AS fts_rank FROM memories_fts f JOIN memories m ON f.rowid = m.id
              WHERE memories_fts MATCH ? AND {where} ORDER BY rank LIMIT ?"""
    try:
        rows = conn.execute(sql, [q, *vals, top_k]).fetchall()
    except sqlite3.OperationalError as e:
        if any(w in str(e).lower() for w in ("syntax", "parse", "malformed")):
            return []
        raise
    return [row_to_dict(r) for r in rows]


def vector(conn: sqlite3.Connection, qvec: np.ndarray, top_k: int, session_id=None, source=None,
           date_from=None, date_to=None, layers=DEFAULT_LAYERS, exclude: set[int] | None = None) -> list[dict[str, Any]]:
    where, vals = _filters(session_id, source, date_from, date_to, layers)
    has_filter = bool(session_id or source or date_from or date_to or exclude)
    k = max(top_k * 4, 100) if has_filter else max(top_k * 2, 20)
    part_sql, part_vals = "", []
    if layers:
        part_sql = f" AND v.layer IN ({','.join('?' for _ in layers)})"   # partition key（KNN の前に絞られる）
        part_vals = list(layers)
    sql = f"""SELECT m.*, v.distance FROM memories_vec v JOIN memories m ON v.id = m.id
              WHERE v.embedding MATCH ? AND k = ?{part_sql} AND {where} ORDER BY v.distance"""
    rows = conn.execute(sql, [pack(qvec), k, *part_vals, *vals]).fetchall()
    out = []
    for r in rows:
        if exclude and int(r["id"]) in exclude:
            continue
        d = row_to_dict(r)
        d["cos"] = round(cos_from_l2(float(d.pop("distance"))), 4)
        out.append(d)
        if len(out) >= top_k:
            break
    return out


def hybrid(conn: sqlite3.Connection, enc: Encoder, query: str, top_k: int = 5, session_id=None, source=None,
           date_from=None, date_to=None, layer: str | None = None, rrf_k: int = 60) -> list[dict[str, Any]]:
    """FTS ＋ ベクトル → RRF → 時間減衰。既定は raw を含めない（layer='raw' で地下）。"""
    layers = (layer,) if layer else DEFAULT_LAYERS
    qvec = enc.encode_query(query)
    f = fts(conn, query, top_k * 2, session_id, source, date_from, date_to, layers)
    v = vector(conn, qvec, top_k * 2, session_id, source, date_from, date_to, layers)
    meta: dict[int, dict[str, Any]] = {}
    score: dict[int, float] = {}
    for lst in (f, v):
        for rank, item in enumerate(lst):
            i = int(item["id"])
            score[i] = score.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
            meta.setdefault(i, item)
    out = []
    for i, s in score.items():
        m = meta[i]
        final = s * time_decay(str(m["created_at"]), float(m["arousal"]))
        out.append(_public(m, score=round(final, 6)))
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:top_k]


def hybrid_all(conn: sqlite3.Connection, enc: Encoder, query: str, top_k: int = 5, **kw) -> list[dict[str, Any]]:
    """全層（raw 込み）で引く。D1 と比べる受け入れ試験用。"""
    qvec = enc.encode_query(query)
    f = fts(conn, query, top_k * 2, layers=None, **kw)
    v = vector(conn, qvec, top_k * 2, layers=None, **kw)
    meta: dict[int, dict[str, Any]] = {}
    score: dict[int, float] = {}
    for lst in (f, v):
        for rank, item in enumerate(lst):
            i = int(item["id"])
            score[i] = score.get(i, 0.0) + 1.0 / (60 + rank + 1)
            meta.setdefault(i, item)
    out = [_public(meta[i], score=round(s * time_decay(str(meta[i]["created_at"]), float(meta[i]["arousal"])), 6)) for i, s in score.items()]
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:top_k]


def _public(m: dict[str, Any], **extra) -> dict[str, Any]:
    d = {k: m.get(k) for k in ("id", "layer", "heading", "quote", "content", "session_id", "source", "created_at",
                               "event_date", "event_date_end", "arousal", "heat", "tags")}
    if "cos" in m:
        d["cos"] = m["cos"]
    d.update(extra)
    return d


# ---- grep・時系列・セッション・サイコロ ----

def _like(kw: str) -> str:
    return "%" + re.sub(r"[\\%_]", lambda m: "\\" + m.group(), kw) + "%"


def _snippet(content: str, kw: str, ctx: int = 120) -> str:
    pos = content.lower().find(kw.lower())
    if pos < 0:
        return content[: ctx * 2]
    a, b = max(0, pos - ctx), min(len(content), pos + len(kw) + ctx)
    return ("…" if a else "") + content[a:b] + ("…" if b < len(content) else "")


def grep(conn: sqlite3.Connection, keywords: list[str], top_k: int = 10, session_id=None, source=None,
         date_from=None, date_to=None, order: str = "desc", full_content: bool = False,
         layer: str | None = None) -> list[dict[str, Any]]:
    """字面の部分一致（AND）。地下（raw）も含めて全部を引く＝意図して降りる道具。"""
    conds = ["m.archived_at IS NULL"]
    vals: list[Any] = []
    for kw in keywords:
        conds.append("(m.content LIKE ? ESCAPE '\\' OR m.tags LIKE ? ESCAPE '\\' OR COALESCE(m.heading,'') LIKE ? ESCAPE '\\' OR COALESCE(m.quote,'') LIKE ? ESCAPE '\\')")
        vals += [_like(kw)] * 4
    if session_id:
        conds.append("m.session_id LIKE ?"); vals.append("%" + session_id + "%")
    if source:
        conds.append("m.source LIKE ?"); vals.append("%" + source + "%")
    if layer:
        conds.append("m.layer = ?"); vals.append(layer)
    dc, dv = event_date_filter(date_from, date_to, "m.")
    conds += dc; vals += dv
    o = "ASC" if order == "asc" else "DESC"
    sql = f"""SELECT m.* FROM memories m WHERE {' AND '.join(conds)}
              ORDER BY COALESCE(m.event_date, substr(m.created_at,1,10)) {o}, m.created_at {o}, m.id {o} LIMIT ?"""
    out = []
    for r in conn.execute(sql, [*vals, top_k]):
        m = row_to_dict(r)
        content = m["content"]
        d = _public(m)
        d["match_counts"] = [content.lower().count(k.lower()) for k in keywords]
        d["content"] = content if full_content else _snippet(content, keywords[0])
        d["content_length"] = len(content)
        out.append(d)
    return out


def recent(conn: sqlite3.Connection, limit: int = 5, order: str = "desc", session_id=None, source=None,
           date_from=None, date_to=None, around_id: int | None = None, layer: str | None = None) -> list[dict[str, Any]]:
    if around_id is not None:
        row = conn.execute("SELECT session_id, created_at FROM memories WHERE id=?", (around_id,)).fetchone()
        if row is None:
            return []
        base = re.sub(r"-chunk\d+$", "", row["session_id"])
        half = max(1, limit // 2)
        before = conn.execute(
            """SELECT m.* FROM memories m WHERE m.archived_at IS NULL AND (m.session_id = ? OR m.session_id LIKE ?) AND m.id < ?
               ORDER BY m.id DESC LIMIT ?""", (base, base + "-chunk%", around_id, half)).fetchall()
        after = conn.execute(
            """SELECT m.* FROM memories m WHERE m.archived_at IS NULL AND (m.session_id = ? OR m.session_id LIKE ?) AND m.id >= ?
               ORDER BY m.id ASC LIMIT ?""", (base, base + "-chunk%", around_id, limit - len(before))).fetchall()
        rows = list(reversed(before)) + list(after)
        return [_public(row_to_dict(r)) for r in rows]
    where, vals = _filters(session_id, source, date_from, date_to, (layer,) if layer else DEFAULT_LAYERS)   # raw は明示した時だけ（①-1）
    o = "DESC" if order == "desc" else "ASC"
    rows = conn.execute(f"SELECT m.* FROM memories m WHERE {where} ORDER BY m.created_at {o}, m.id {o} LIMIT ?",
                        [*vals, limit]).fetchall()
    return [_public(row_to_dict(r)) for r in rows]


def sessions(conn: sqlite3.Connection, limit: int = 20, session_id=None, source=None, date_from=None, date_to=None) -> list[dict[str, Any]]:
    where, vals = _filters(session_id, source, date_from, date_to, None)
    rows = conn.execute(
        f"""SELECT m.session_id, COUNT(*) AS memory_count, MAX(m.created_at) AS last_updated,
                   MIN(m.event_date) AS event_date, MAX(m.event_date_end) AS event_date_end
            FROM memories m WHERE {where} GROUP BY m.session_id ORDER BY last_updated DESC, MAX(m.id) DESC LIMIT ?""",
        [*vals, limit]).fetchall()
    return [dict(r) for r in rows]


def random(conn: sqlite3.Connection, count: int = 1, source=None, min_arousal: float | None = None,
           plain: bool = False, layer: str | None = None) -> list[dict[str, Any]]:
    conds = ["m.archived_at IS NULL"]
    vals: list[Any] = []
    if source:
        conds.append("m.source LIKE ?"); vals.append("%" + source + "%")
    if min_arousal is not None:
        conds.append("m.arousal >= ?"); vals.append(float(min_arousal))
    if layer:
        conds.append("m.layer = ?"); vals.append(layer)
    else:
        conds.append("m.layer IN ('memory','event','diary')")   # サイコロも raw は明示した時だけ（97% が生ログなので）
    weight = "1.0" if plain else "(0.5 + m.arousal)"
    # 重み付き抽選: -ln(U)/w が小さい順（指数分布の順序統計）
    rows = conn.execute(
        f"""SELECT m.* FROM memories m WHERE {' AND '.join(conds)}
            ORDER BY -ln(abs(random()) / 9223372036854775807.0 + 1e-12) / {weight} LIMIT ?""",
        [*vals, count]).fetchall()
    return [_public(row_to_dict(r)) for r in rows]


# ---- 先回り（②-2・③-3）----

def recall(conn: sqlite3.Connection, qvec: np.ndarray, *, exclude: set[int], seeds: int = config.RECALL_SEEDS,
           top: int = config.RECALL_TOP, min_cos: float = config.RECALL_MIN_COS) -> tuple[list[dict[str, Any]], float]:
    """起点 → 線で隣を 1 段 → 温度＋近さ（同点は arousal）で上位。戻り値=(札, 最良の cos)。"""
    seeds_rows = vector(conn, qvec, seeds, layers=RECALL_LAYERS, exclude=set())
    if not seeds_rows:
        return [], 0.0
    best = max(r["cos"] for r in seeds_rows)
    if best < min_cos:
        return [], best
    cand: dict[int, dict[str, Any]] = {}
    for r in seeds_rows:
        cand[int(r["id"])] = {**r, "via": "seed"}
    seed_ids = list(cand.keys())
    ph = ",".join("?" for _ in seed_ids)
    rows = conn.execute(
        f"""SELECT l.from_id, l.to_id, l.kind, l.weight, m.* FROM links l
            JOIN memories m ON m.id = CASE WHEN l.from_id IN ({ph}) THEN l.to_id ELSE l.from_id END
            WHERE (l.from_id IN ({ph}) OR l.to_id IN ({ph})) AND l.kind IN ('near','tag','cause')
              AND m.archived_at IS NULL AND m.layer IN ('memory','event')""",
        [*seed_ids, *seed_ids, *seed_ids]).fetchall()
    for r in rows:
        d = row_to_dict(r)
        i = int(d["id"])
        if i in cand:
            continue
        src = int(d["from_id"]) if int(d["from_id"]) in cand else int(d["to_id"])
        base = cand.get(src, {}).get("cos", 0.0)
        d["cos"] = round(float(base) * min(1.0, float(d["weight"])) * 0.9, 4)   # 隣は起点より少し薄く
        d["via"] = f"{d['kind']}:{src}"
        cand[i] = d
    now = datetime.now(timezone.utc)
    ranked = []
    for i, d in cand.items():
        if i in exclude:
            continue
        if float(d.get("cos", 0.0)) < (min_cos if d.get("via") == "seed" else min_cos - 0.05):
            continue   # 関係ない札を無理に添えない（一枚ずつ足切り）
        heat = score_heat(float(d.get("heat") or 0), d.get("heat_at"), now)
        s = float(d.get("cos", 0.0)) + 0.05 * math.log1p(heat)
        ranked.append((s, float(d.get("arousal") or 0), d))
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    out = []
    for s, _, d in ranked[:top]:
        out.append({"id": int(d["id"]), "heading": d.get("heading") or "", "cos": d.get("cos"), "score": round(s, 4),
                    "via": d.get("via"), "event_date": d.get("event_date")})
    return out, best


def catalog_ids(conn: sqlite3.Connection) -> set[int]:
    """最新の目録に載っている札（再掲しないため・②-2）。"""
    row = conn.execute("SELECT MAX(built_at) FROM catalog").fetchone()
    if not row or not row[0]:
        return set()
    return {int(r[0]) for r in conn.execute("SELECT memory_id FROM catalog WHERE built_at = ?", (row[0],))}


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    d: dict[str, Any] = {"total": conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]}
    d["by_layer"] = {r[0]: r[1] for r in conn.execute("SELECT layer, COUNT(*) FROM memories GROUP BY layer")}
    d["archived"] = conn.execute("SELECT COUNT(*) FROM memories WHERE archived_at IS NOT NULL").fetchone()[0]
    d["vectors"] = conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0]
    d["links"] = conn.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    d["events"] = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    d["max_id"] = conn.execute("SELECT MAX(id) FROM memories").fetchone()[0]
    d["cursor"] = {r[0]: r[1] for r in conn.execute("SELECT step, done_upto FROM night_cursor")}
    return d
