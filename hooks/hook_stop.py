#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""申告を拾って温める（Stop フック・仕様書 ③-4）。

返事の末尾 200 字の `[used: 100001, 100002]` を読み、そのセッションで添えた札（shown）にある id だけ heat+1。
無い id は無視（ignored に残す）。空の `[used:]` は「使わなかった」の申告。書式が無ければ何もしない。
何が起きても exit 0。

登録: "Stop": [{"hooks": [{"type": "command", "command": "<venv python> <dev/unbidden>/hooks/hook_stop.py", "timeout": 5}]}]
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

T0 = time.time()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unbidden import config  # noqa: E402

LOG = config.logs_dir() / "hook.log"
USED_RE = re.compile(r"\[used:\s*([0-9０-９,、\s]*)\]")
_Z2H = str.maketrans("０１２３４５６７８９、", "0123456789,")


def note(session: str, took: float, reason: str, extra: str = "") -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\thook_stop\t{session[:8]}\t{took:.2f}s\t{reason}\t{extra}\n")
    except Exception:
        pass


def parse_used(text: str) -> list[int] | None:
    """末尾 200 字の最後の [used: …]。無ければ None。空なら []。"""
    tail = (text or "")[-200:]
    ms = list(USED_RE.finditer(tail))
    if not ms:
        return None
    body = ms[-1].group(1).translate(_Z2H)
    ids = []
    for tok in re.split(r"[,\s]+", body):
        if tok.isdigit():
            ids.append(int(tok))
    return ids


def main() -> int:
    if os.environ.get("UNBIDDEN_HOOKS_OFF") == "1":
        return 0   # 夜の係が claude -p を呼ぶ時（9/20）
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}   # 配列や文字列が来ても落ちない（Codex のレビュー 9/20: exit 1 で落ちていた）
    session = str(data.get("session_id") or "nosession")
    if data.get("stop_hook_active"):
        return 0
    text = data.get("last_assistant_message") or ""
    if not text and data.get("transcript_path"):
        text = _last_assistant_text(data["transcript_path"])
    ids = parse_used(text)
    if ids is None:
        return 0
    if not config.db_path().exists():
        note(session, time.time() - T0, "no_db")
        return 0
    try:
        from unbidden import store
        from unbidden.db import connect

        conn = connect(busy_ms=int(config.HOOK_STOP_BUDGET * 1000))
        if time.time() - T0 > config.HOOK_STOP_BUDGET:
            note(session, time.time() - T0, "timeout")
            return 0
        r = store.apply_used(conn, session, ids)
        note(session, time.time() - T0, "used", f"used={r['used']} ignored={r['ignored']}")
    except Exception as e:
        note(session, time.time() - T0, "error", repr(e)[:200])
    return 0


def _last_assistant_text(path: str) -> str:
    try:
        p = Path(path)
        size = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, size - 200_000))
            tail = f.read().decode("utf-8", errors="ignore")
        for line in reversed(tail.splitlines()):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") == "assistant" and not d.get("isSidechain"):
                c = (d.get("message") or {}).get("content")
                if isinstance(c, list):
                    t = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
                    if t.strip():
                        return t
    except Exception:
        pass
    return ""


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:   # 何が起きても Claude Code を止めない
        sys.exit(0)
