# -*- coding: utf-8 -*-
"""追記箱。正本ではなく写しの上で動かす日（別の機械に DB の写しだけを持って行った日など）のための仕組み。

写しの上では DB に書かず、`UNBIDDEN_HOME/outbox/YYYYMMDD.jsonl` に一行一件で足す。
正本の側で `python -m unbidden import-outbox` をすると取り込む（件数だけ言う）。
取り込んだ行は `outbox/done/` へ移す（消さない）。

一行の形: {"op": "save"|"update"|"archive"|"link", "at": "...", ...引数}
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import config
from .event_date import now_iso


def is_mirror() -> bool:
    """今の置き場が、正本ではなく写しか（写しの上では DB に書かず、追記箱にためる）。
    ①UNBIDDEN_MIRROR=1／0 で強制 ②指定が無ければ、DB の隣に `.mirror` という印のファイルがあれば写し。"""
    v = os.environ.get("UNBIDDEN_MIRROR")
    if v == "1":
        return True
    if v == "0":
        return False
    return (config.home() / ".mirror").exists()


def append(op: str, **fields: Any) -> Path:
    d = config.outbox_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / (datetime.now().strftime("%Y%m%d") + ".jsonl")
    rec = {"op": op, "at": now_iso(), "host": sys.platform, **fields}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p


def pending_files() -> list[Path]:
    d = config.outbox_dir()
    if not d.exists():
        return []
    return sorted(p for p in d.glob("*.jsonl") if p.is_file())


def import_all(conn, enc, quiet: bool = False) -> dict[str, int]:
    """箱の中身を DB へ。
    - 壊れた行（JSON でない・op が無い・必須の欄が無い）は飛ばして数える
    - DB のロック等の一時的な失敗は、そこで止める（箱は done/ へ移さない・次回に続きから）
    - 何行目まで済んだかは outbox/.progress.json に残す（途中で落ちても同じ行を二度入れない）"""
    import sqlite3

    from . import store

    counts = {"save": 0, "update": 0, "archive": 0, "restore": 0, "link": 0, "bad": 0, "files": 0, "stopped": 0}
    done_dir = config.outbox_dir() / "done"
    prog_path = config.outbox_dir() / ".progress.json"
    try:
        progress = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else {}
    except Exception:
        progress = {}

    def save_progress():
        try:
            prog_path.write_text(json.dumps(progress, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    for p in pending_files():
        counts["files"] += 1
        start = int(progress.get(p.name, 0))
        stopped = False
        with open(p, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if lineno <= start:
                    continue
                line = line.strip()
                if not line:
                    progress[p.name] = lineno
                    continue
                try:
                    r = json.loads(line)
                    op = r.get("op")
                except Exception:
                    counts["bad"] += 1
                    progress[p.name] = lineno
                    continue
                try:
                    if op == "save":
                        store.save(conn, enc, content=r["content"], session_id=r["session_id"], source=r.get("source", "claude_code"),
                                   layer=r.get("layer", "memory"), arousal=float(r.get("arousal", 0.5)), tags=r.get("tags"),
                                   heading=r.get("heading"), quote=r.get("quote"), actor="outbox", created_at=r.get("at"))
                    elif op == "update":
                        store.update(conn, enc, int(r["memory_id"]), heading=r.get("heading"), arousal=r.get("arousal"),
                                     tags=r.get("tags"), quote=r.get("quote"), valid_to=r.get("valid_to"), actor="outbox")
                    elif op == "archive":
                        store.archive(conn, int(r["memory_id"]), reason=r.get("reason", "outbox"), actor="outbox")
                    elif op == "restore":
                        store.restore(conn, enc, int(r["memory_id"]), actor="outbox")
                    elif op == "link":
                        store.add_link(conn, int(r["from_id"]), int(r["to_id"]), r.get("kind", "cause"), float(r.get("weight", 1.0)),
                                       "outbox", r.get("note"))
                    else:
                        counts["bad"] += 1
                        progress[p.name] = lineno
                        continue
                    counts[op] += 1
                    progress[p.name] = lineno
                except sqlite3.OperationalError as e:      # ロック・ディスク等の一時的な失敗 → ここで止める
                    if not quiet:
                        print(f"outbox: {p.name} の {lineno} 行目で止めました（{e}）。次回に続きから")
                    counts["stopped"] += 1
                    stopped = True
                    break
                except (KeyError, ValueError, TypeError):   # 欄が足りない・値が変 → その行だけ飛ばす
                    counts["bad"] += 1
                    progress[p.name] = lineno
        save_progress()
        if stopped:
            break
        done_dir.mkdir(parents=True, exist_ok=True)
        dest = done_dir / p.name
        if dest.exists():   # 同じ日に二度取り込んだ時は上書きしない
            dest = done_dir / f"{p.stem}_{datetime.now().strftime('%H%M%S')}{p.suffix}"
        p.rename(dest)
        progress.pop(p.name, None)
        save_progress()
    if not quiet:
        n = counts["save"] + counts["update"] + counts["archive"] + counts["restore"] + counts["link"]
        print(f"outbox: {counts['files']} 箱・{n} 件を取り込みました（壊れた行 {counts['bad']}）")
    return counts
