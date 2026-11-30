# -*- coding: utf-8 -*-
"""Cloudflare D1（書ける副系）との出入り。wrangler（グローバル）を worker ディレクトリで呼ぶ。

使うかどうかは環境変数で決める。どちらも設定されていなければ present() は False で、夜の係は同期（sync_in・sync_out）を飛ばす。

  UNBIDDEN_D1_NAME        D1 のデータベース名
  UNBIDDEN_D1_WORKER_DIR  wrangler.toml のある worker ディレクトリ

wrangler が無い・ログインが切れている時も present() は False か、呼び出しが例外になる（夜の係は理由を残して次の工程へ進む）。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def db_name() -> str:
    return (os.environ.get("UNBIDDEN_D1_NAME") or "").strip()


def worker_dir() -> Path | None:
    env = (os.environ.get("UNBIDDEN_D1_WORKER_DIR") or "").strip()
    return Path(env).expanduser() if env else None


def present() -> bool:
    w = worker_dir()
    return bool(db_name()) and w is not None and w.exists() and shutil.which("wrangler") is not None


def _wrangler() -> str:
    return shutil.which("wrangler") or "wrangler"     # Windows は wrangler.cmd のことがある


_warmed = False


def _warm() -> None:
    """最初の一発だけ `wrangler whoami` を空打ちしてアクセストークンのリフレッシュを済ませる。
    期限切れのトークンで本命が飛ぶと Authentication error [code: 10000] になる。
    失敗しても本命は呼ぶ（whoami が落ちる理由は本命でも出る）。"""
    global _warmed
    if _warmed:
        return
    _warmed = True
    try:
        subprocess.run([_wrangler(), "whoami"], cwd=str(worker_dir()), capture_output=True, text=True, timeout=60)
    except Exception:
        pass


def query(sql: str, timeout: int = 180) -> list[dict[str, Any]]:
    _warm()
    cmd = [_wrangler(), "d1", "execute", db_name(), "--remote", "--json", "--command", sql]
    r = subprocess.run(cmd, cwd=str(worker_dir()), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:500])
    data = json.loads(r.stdout)
    return data[0].get("results", []) if data else []


def _q(s: str | None) -> str:
    if s is None:
        return "NULL"
    return "'" + str(s).replace("'", "''") + "'"


def columns() -> set[str]:
    rows = query("PRAGMA table_info(memories);")
    return {r["name"] for r in rows}


def fetch_after(after_id: int, upto: int, limit: int = 500) -> list[dict[str, Any]]:
    return query(f"SELECT id, content, session_id, source, created_at, arousal, tags, event_date, event_date_end "
                 f"FROM memories WHERE id > {int(after_id)} AND id < {int(upto)} ORDER BY id LIMIT {int(limit)};")


def fetch_ids(upto: int) -> set[int]:
    ids: set[int] = set()
    after = 0
    while True:
        rows = query(f"SELECT id FROM memories WHERE id > {after} AND id < {int(upto)} ORDER BY id LIMIT 3000;")
        if not rows:
            break
        for r in rows:
            ids.add(int(r["id"]))
        after = int(rows[-1]["id"])
        if len(rows) < 3000:
            break
    return ids


def upsert(rows: list[dict[str, Any]], cols: set[str]) -> int:
    """id を明示して upsert（ON CONFLICT DO UPDATE）。D1 に無い列（heading・layer・archived_at）は落とす。"""
    if not rows:
        return 0
    n = 0
    stmts: list[str] = []
    size = 0
    for r in rows:
        if stmts and (len(stmts) >= 50 or size > 60_000):   # 引数の長さで区切る（OS の argv 上限）
            query(" ".join(stmts), timeout=300)
            n += len(stmts)
            stmts, size = [], 0
        fields = {"id": int(r["id"]), "content": _q(r["content"]), "session_id": _q(r["session_id"]), "source": _q(r["source"]),
                  "created_at": _q(r["created_at"]), "arousal": float(r["arousal"]), "tags": _q(r["tags"]),
                  "event_date": _q(r.get("event_date")), "event_date_end": _q(r.get("event_date_end"))}
        for extra in ("heading", "layer", "archived_at"):
            if extra in cols and extra in r:
                fields[extra] = _q(r[extra])
        keys = ",".join(fields)
        vals = ",".join(str(v) for v in fields.values())
        sets = ",".join(f"{k}=excluded.{k}" for k in fields if k != "id")
        st = f"INSERT INTO memories ({keys}) VALUES ({vals}) ON CONFLICT(id) DO UPDATE SET {sets};"   # REPLACE は DELETE→INSERT になるので使わない
        stmts.append(st)
        size += len(st)
    if stmts:
        query(" ".join(stmts), timeout=300)
        n += len(stmts)
    return n


def delete_ids(ids: list[int]) -> int:
    if not ids:
        return 0
    query("DELETE FROM memories WHERE id IN (" + ",".join(str(int(i)) for i in ids) + ");")
    return len(ids)
