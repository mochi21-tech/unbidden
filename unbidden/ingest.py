# -*- coding: utf-8 -*-
"""生ログ（会話ログの md）の取り込み。

- **思考（Thinking）は DB に入れない**。md にだけ残る
- **一枚＝一往復**。利用者の一言と、それに続くアシスタントの返事（連投もまとめて）。アシスタントだけが続く区間は一回＝一枚
- 長い往復だけ 4,000 字で発言境界で割る（「（続き）」）。一発言が 4,000 字を超える時だけ段落で割る
- **発言の切り出しは、このリポジトリには入っていない。** 会話ログの形は人によって違うので、
  `<UNBIDDEN_LLM_ROOT>/scripts/rebuild_log_chunks.py` に自分のログの形に合わせた切り出しを置く。要る関数は 5 つ:
    detect_formats(text) -> list[str]                    … ログの形式名の列（分からなければ空。["discord"] なら下の parse_discord へ）
    parse_utterances(text, fmts, include_thinking)       … [(役, 本文), ...]。役は "user" / "ai" / "thinking"
    parse_discord(text)                                  … 同上（Discord の書き出し用。使わなければ空の列を返す）
    clean_text(text) -> str                              … 形式が分からない時の下処理
    split_long_utterance(body, max_chars) -> list[str]   … 長い一発言を段落で割る
  これが無い時、夜の係は ingest の工程を飛ばす（ほかの工程は動く）。

話者のラベルは環境変数で変えられる: UNBIDDEN_USER_LABEL（既定「利用者」）・UNBIDDEN_AI_LABEL（既定「アシスタント」）。
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from . import config, store
from .db import log_event
from .embedding import embed_source
from .event_date import now_iso

MAX_CHARS = 4000
USER_LABEL = os.environ.get("UNBIDDEN_USER_LABEL") or "利用者"
AI_LABEL = os.environ.get("UNBIDDEN_AI_LABEL") or "アシスタント"


def _chunker():
    scripts = config.llm_root() / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    try:
        import rebuild_log_chunks as r
    except ImportError as e:
        raise RuntimeError(f"発言の切り出し（{scripts / 'rebuild_log_chunks.py'}）が見つかりません。"
                           "自分の会話ログの形に合わせて用意してください（このファイルの頭の説明）。") from e
    return r


def chunker_available() -> bool:
    return (config.llm_root() / "scripts" / "rebuild_log_chunks.py").exists()


def utterances_of(path: Path) -> tuple[list[tuple[str, str]], str]:
    """(役, 本文) の列と形式名。思考は落とす。"""
    r = _chunker()
    text = path.read_text(encoding="utf-8", errors="replace")
    fmts = r.detect_formats(text)
    if fmts == ["discord"]:
        utts, fmt = r.parse_discord(text), "discord"
    elif fmts:
        utts, fmt = r.parse_utterances(text, fmts, include_thinking=False), "+".join(fmts)
    else:
        utts, fmt = [("ai", p) for p in r.clean_text(text).split("\n\n") if p.strip()], "plain"
    utts = [(role, body) for role, body in utts if role != "thinking" and body.strip()]
    return utts, fmt


def exchange_chunks(utts: list[tuple[str, str]], with_labels: bool = True, max_chars: int = MAX_CHARS) -> list[str]:
    """一往復＝一枚。user で始まり、次の user の直前まで。user 無しで始まる区間は ai 一発言＝一枚。"""
    r = _chunker()
    exchanges: list[list[str]] = []
    cur: list[str] = []
    cur_has_user = False
    for role, body in utts:
        label = USER_LABEL if role == "user" else AI_LABEL
        piece = f"{label}:\n{body}" if with_labels else body
        if role == "user":
            if cur:
                exchanges.append(cur)
            cur, cur_has_user = [piece], True
        else:
            if cur_has_user:
                cur.append(piece)
            else:
                if cur:
                    exchanges.append(cur)
                cur, cur_has_user = [piece], False
    if cur:
        exchanges.append(cur)

    chunks: list[str] = []
    for ex in exchanges:
        # 一発言が長すぎる時だけ段落で割る
        pieces: list[str] = []
        for p in ex:
            if len(p) > max_chars:
                head, _, body = p.partition(":\n")
                for k, part in enumerate(r.split_long_utterance(body, max_chars - 200)):
                    pieces.append(f"{head}{'（続き）' if k else ''}:\n{part}" if with_labels else part)
            else:
                pieces.append(p)
        buf: list[str] = []
        size = 0
        n_out = 0
        for p in pieces:
            if buf and size + len(p) + 2 > max_chars:
                chunks.append("\n\n".join(buf) if n_out == 0 else "（続き）\n\n" + "\n\n".join(buf))
                n_out += 1
                buf, size = [], 0
            buf.append(p)
            size += len(p) + 2
        if buf:
            chunks.append("\n\n".join(buf) if n_out == 0 else "（続き）\n\n" + "\n\n".join(buf))
    return chunks


def raw_arousal(text: str) -> float:
    from .night import raw_arousal as f
    return f(text)


def ingest_file(conn, enc, path: Path, actor: str = "night") -> int:
    """一つの md を切って raw に。戻り値は枚数。呼び出し側で二重取り込みを避けること。"""
    utts, fmt = utterances_of(path)
    if not utts:
        return 0
    chunks = exchange_chunks(utts, with_labels=(fmt != "plain"))
    stem = path.stem
    texts = [embed_source("raw", None, None, c) for c in chunks]
    vecs = []
    for i in range(0, len(texts), 32):
        vecs.extend(enc.encode_docs(texts[i:i + 32]))
    conn.execute("BEGIN IMMEDIATE")
    try:
        for i, (c, v) in enumerate(zip(chunks, vecs)):
            sid = f"{stem}-chunk{i + 1}" if len(chunks) > 1 else stem
            store.save(conn, None, content=c, session_id=sid, source="log", layer="raw", arousal=raw_arousal(c),
                       actor=actor, vec=v, measure=False)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return len(chunks)


def already_ingested(conn, stem: str) -> bool:
    return conn.execute("SELECT 1 FROM memories WHERE layer='raw' AND archived_at IS NULL AND (session_id = ? OR session_id LIKE ?) LIMIT 1",
                        (stem, stem + "-chunk%")).fetchone() is not None


def reingest_all(conn, enc, note=print, force: bool = False) -> dict[str, Any]:
    """今ある raw を全部しまい、log/ の md を一往復で切り直して入れる。
    生きた raw が既にある時は force が無ければ断る（二度走らせると同じ生ログの写しがしまい込みで増えるだけ・レビュー 9/20）。"""
    log_dir = config.log_md_dir()
    alive = conn.execute("SELECT COUNT(*) FROM memories WHERE layer='raw' AND archived_at IS NULL").fetchone()[0]
    if alive and not force:
        note(f"生きた raw が {alive} 枚あります。切り直すなら --force（今の raw は全部しまわれます）")
        return {"refused": True, "alive": alive}
    files = sorted(p for p in log_dir.rglob("*.md") if not p.name.startswith("._"))
    conn.execute("BEGIN IMMEDIATE")
    n_old = conn.execute("SELECT COUNT(*) FROM memories WHERE layer='raw' AND archived_at IS NULL").fetchone()[0]
    now = now_iso()
    conn.execute("UPDATE memories SET archived_at=?, updated_at=? WHERE layer='raw' AND archived_at IS NULL", (now, now))
    conn.execute("DELETE FROM memories_vec WHERE layer='raw'")
    log_event(conn, "assistant", "archive", None, {"reason": "生ログの切り直し（思考を外す・一往復で一枚）", "count": n_old, "bulk": True})
    conn.commit()
    note(f"しまった旧 raw: {n_old} 枚")
    total = 0
    done = 0
    for p in files:
        try:
            n = ingest_file(conn, enc, p, actor="assistant")
        except Exception as e:
            note(f"  失敗 {p.name}: {e!r}")
            continue
        total += n
        done += 1
        if done % 20 == 0:
            note(f"  {done}/{len(files)} ファイル・{total} 枚")
    conn.execute("BEGIN IMMEDIATE")
    log_event(conn, "assistant", "reingest", None, {"files": done, "chunks": total, "archived_old": n_old})
    conn.commit()
    note(f"入れ直し: {done} ファイル・{total} 枚（旧 {n_old} 枚はしまった）")
    return {"files": done, "chunks": total, "archived_old": n_old}
