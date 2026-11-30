# -*- coding: utf-8 -*-
"""MCP サーバー（stdio）。検索・保存・更新・削除の道具は、前に使っていた記憶サーバーと同じ名前・同じ引数にしてある（乗り換えやすいように）。
違いは 3 つ: 既定の検索対象が「記憶の層」（生ログは明示した時だけ）／delete は消さずに archive／open_memory と get_index が足された。

起動: python -m unbidden serve
登録（~/.claude.json の mcpServers）: {"unbidden": {"type": "stdio", "command": "<venv>/python", "args": ["-m", "unbidden", "serve"]}}
"""
from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer

from . import config, outbox, search, store
from .db import connect, init_schema
from .embedding import Encoder

mcp = MCPServer("unbidden", instructions="アシスタントの記憶。既定の検索対象は記憶の層（memory・event・diary）。生ログは layer='raw' を明示した時だけ。")

_conn: sqlite3.Connection | None = None
_enc: Encoder | None = None


def _c() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = connect()
        init_schema(_conn)
    return _conn


def _e() -> Encoder:
    global _enc
    if _enc is None:
        _enc = Encoder()
    return _enc


@mcp.tool()
def save_memory(content: str, session_id: str, source: str = "claude_code", arousal: float = 0.5,
                tags: list[str] | None = None, heading: str | None = None, quote: str | None = None,
                layer: str = "memory") -> dict[str, Any]:
    """記憶を保存する。

    Args:
        content: 本文（札の裏）。切り詰めない。
        session_id: セッション識別子（会話日はここから取る。例 "20260101-昼"）。
        source: 出自（既定 "claude_code"。claude.ai からなら "claude.ai"、日記なら "diary"）。
        arousal: 重さ。アシスタントが決める（1.0=涙・怒り・告白／0.8=強い感情／0.5=既定／0.2=事実）。
        tags: 検索用タグ。
        heading: 札の見出し（40 字・事実と反応を一行に）。省略すると本文の一行目。
        quote: 利用者かアシスタントの言葉を一節そのまま（原文・不変。後から足せるが変えられない）。
        layer: "memory"（既定）／"diary"。raw・event・dream は夜の係のもの。
    Returns:
        {"id", "status", "heading", "surprise", "arousal", "tags"}
    """
    if layer not in ("memory", "diary"):
        raise ValueError("layer は memory か diary。raw・event・dream は夜の係が作る")
    if outbox.is_mirror():
        p = outbox.append("save", content=content, session_id=session_id, source=source, arousal=arousal, tags=tags or [],
                          heading=heading, quote=quote, layer=layer)
        return {"id": None, "status": "outbox", "note": f"写しの上なので追記箱に置いた（{p.name}）。正本の側で import-outbox をすると取り込まれる"}
    conn = _c()
    mid = store.save(conn, _e(), content=content, session_id=session_id, source=source, layer=layer,
                     arousal=arousal, tags=tags, heading=heading, quote=quote, actor="assistant")
    d = store.get(conn, mid) or {}
    return {"id": mid, "status": "saved", "heading": d.get("heading"), "surprise": d.get("surprise"),
            "arousal": d.get("arousal"), "tags": d.get("tags")}


@mcp.tool()
def search_memory(query: str, top_k: int = 5, session_id: str | None = None, source: str | None = None,
                  date_from: str | None = None, date_to: str | None = None, layer: str | None = None) -> list[dict[str, Any]]:
    """意味で探す（全文＋ベクトル＋RRF＋時間減衰）。既定の対象は記憶の層（memory・event・diary）。

    Args:
        query: 何を探すか。
        top_k: 返す件数（既定 5・最大 50）。
        session_id: セッション ID の部分一致（例 "0101"）。
        source: 出自の部分一致（例 "claude_code"・"log"・"diary"）。
        date_from / date_to: 会話日（YYYY-MM-DD）の期間。
        layer: "raw" を指定すると生ログ（地下）だけを引く。"memory"・"event"・"diary" で一層に絞ることもできる。
    Returns:
        [{"id","layer","heading","quote","content","session_id","source","created_at","event_date","arousal","heat","tags","score"}]
    """
    if not (1 <= top_k <= 50):
        raise ValueError("top_k は 1〜50")
    if layer is not None and layer not in ("raw", "memory", "event", "dream", "diary"):
        raise ValueError("layer が不正")
    return search.hybrid(_c(), _e(), query, top_k=top_k, session_id=session_id, source=source,
                         date_from=date_from, date_to=date_to, layer=layer)


@mcp.tool()
def grep_memory(keywords: list[str], top_k: int = 10, session_id: str | None = None, source: str | None = None,
                date_from: str | None = None, date_to: str | None = None, order: str = "desc",
                full_content: bool = False, layer: str | None = None) -> list[dict[str, Any]]:
    """字面でそのまま探す（AND・部分一致）。地下（raw）も含めて全部を引く＝意図して降りる道具。

    Args:
        keywords: 文字列のリスト（1〜10 個・全部含む記憶だけ）。3 文字未満も可。
        top_k: 返す件数（1〜50）。
        session_id / source / date_from / date_to: 絞り込み（部分一致・会話日基準）。
        order: "desc"=新しい順／"asc"=古い順。
        full_content: True で本文全文。既定はヒット箇所の前後だけ。
        layer: 一層に絞る（省略で全層）。
    """
    if not keywords or len(keywords) > 10 or any(not k or len(k) > 256 for k in keywords):
        raise ValueError("keywords は 1〜10 個・各 1〜256 字")
    if not (1 <= top_k <= 50):
        raise ValueError("top_k は 1〜50")
    return search.grep(_c(), keywords, top_k=top_k, session_id=session_id, source=source, date_from=date_from,
                       date_to=date_to, order=order, full_content=full_content, layer=layer)


@mcp.tool()
def get_recent_memories(limit: int = 5, order: str = "desc", session_id: str | None = None, source: str | None = None,
                        date_from: str | None = None, date_to: str | None = None, around_id: int | None = None,
                        layer: str | None = None) -> list[dict[str, Any]]:
    """時系列の端を取る。around_id を指定すると、その記憶と同じ会話の前後を時系列で返す。

    Args:
        limit: 件数（1〜50）。
        order: "desc"=新しい順／"asc"=古い順（around_id 指定時は無視）。
        session_id / source / date_from / date_to: 絞り込み。
        around_id: この ID の前後の文脈を広げる。
        layer: 一層に絞る（省略で全層）。
    """
    if not (1 <= limit <= 50):
        raise ValueError("limit は 1〜50")
    return search.recent(_c(), limit=limit, order=order, session_id=session_id, source=source, date_from=date_from,
                         date_to=date_to, around_id=around_id, layer=layer)


@mcp.tool()
def list_sessions(limit: int = 20, session_id: str | None = None, source: str | None = None,
                  date_from: str | None = None, date_to: str | None = None) -> list[dict[str, Any]]:
    """セッション一覧（直近更新順）。session_id は部分一致（例 "20260101"）。"""
    if not (1 <= limit <= 200):
        raise ValueError("limit は 1〜200")
    return search.sessions(_c(), limit=limit, session_id=session_id, source=source, date_from=date_from, date_to=date_to)


@mcp.tool()
def get_random_memory(count: int = 1, source: str | None = None, min_arousal: float | None = None,
                      plain: bool = False, layer: str | None = None) -> list[dict[str, Any]]:
    """記憶のサイコロ（arousal 重み付き）。plain=True で完全ランダム。夢（dream）は出ない。"""
    if not (1 <= count <= 5):
        raise ValueError("count は 1〜5")
    return search.random(_c(), count=count, source=source, min_arousal=min_arousal, plain=plain, layer=layer)


@mcp.tool()
def open_memory(memory_id: int) -> dict[str, Any] | None:
    """札の裏を開く。本文・quote・線（隣の札）が出る。先回りで添えられた ID から使う。"""
    return store.open_memory(_c(), memory_id)


@mcp.tool()
def update_memory(memory_id: int, heading: str | None = None, arousal: float | None = None,
                  tags: list[str] | None = None, quote: str | None = None, valid_to: str | None = None) -> dict[str, Any]:
    """保存済みの記憶を直す。heading（見出し・意味は可変）／arousal（重さ）／tags（完全置き換え）／
    quote（原文の一節。空の時だけ入れられる）／valid_to（古い話になった日・YYYY-MM-DD。消さずに印を付ける）。"""
    if all(v is None for v in (heading, arousal, tags, quote, valid_to)):
        raise ValueError("直すものを一つ以上")
    if outbox.is_mirror():
        outbox.append("update", memory_id=memory_id, heading=heading, arousal=arousal, tags=tags, quote=quote, valid_to=valid_to)
        return {"id": memory_id, "status": "outbox"}
    return store.update(_c(), _e(), memory_id, heading=heading, arousal=arousal, tags=tags, quote=quote, valid_to=valid_to)


@mcp.tool()
def delete_memory(memory_id: int, reason: str = "") -> dict[str, Any]:
    """記憶をしまう（archive）。消えない。検索と先回りから外れるだけ。戻すには restore_memory。
    本当に消すのは利用者の儀式（CLI の purge）。"""
    if outbox.is_mirror():
        outbox.append("archive", memory_id=memory_id, reason=reason)
        return {"status": "outbox", "id": memory_id}
    ok = store.archive(_c(), memory_id, reason=reason)
    if not ok:
        raise ValueError(f"ID {memory_id} が見つかりません")
    return {"status": "archived", "id": memory_id}


@mcp.tool()
def restore_memory(memory_id: int) -> dict[str, Any]:
    """しまった（archive した）記憶を戻す。"""
    if outbox.is_mirror():
        outbox.append("restore", memory_id=memory_id)
        return {"status": "outbox", "id": memory_id}
    ok = store.restore(_c(), _e(), memory_id)
    if not ok:
        raise ValueError(f"ID {memory_id} が見つかりません")
    return {"status": "restored", "id": memory_id}


@mcp.tool()
def link_memories(from_id: int, to_id: int, kind: str = "cause", note: str | None = None, weight: float = 1.0) -> dict[str, Any]:
    """札と札に線を引く。kind: cause（だから）／conflict（食い違う）／near（近い）／tag。note に一文。"""
    if kind not in ("near", "tag", "cause", "conflict"):
        raise ValueError("kind は near・tag・cause・conflict")
    if outbox.is_mirror():
        outbox.append("link", from_id=from_id, to_id=to_id, kind=kind, note=note, weight=weight)
        return {"status": "outbox", "from": from_id, "to": to_id, "kind": kind}
    ok = store.add_link(_c(), from_id, to_id, kind, weight=weight, created_by="assistant", note=note)
    return {"status": "linked" if ok else "exists", "from": from_id, "to": to_id, "kind": kind}


@mcp.tool()
def get_index() -> str:
    """目録（INDEX.md）を返す。セッションの頭で読む用。ファイルが無ければ空。"""
    p = config.catalog_path()
    try:
        return p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
