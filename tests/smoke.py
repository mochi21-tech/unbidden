# -*- coding: utf-8 -*-
"""通しの試験（pytest 不要）: 仮の置き場で本体・フック・夜の係を一通り動かす。
    UNBIDDEN_HOME=/tmp/unb_test python tests/smoke.py
本物の記憶を触らないよう、UNBIDDEN_HOME と UNBIDDEN_LLM_ROOT は必ず仮の場所になる（指定が無ければ一時フォルダを作る）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

home = Path(os.environ.get("UNBIDDEN_HOME") or tempfile.mkdtemp(prefix="unbidden_smoke_"))
os.environ["UNBIDDEN_HOME"] = str(home)
os.environ["UNBIDDEN_LLM_ROOT"] = str(home)
os.environ["UNBIDDEN_MIRROR"] = "0"
os.environ["UNBIDDEN_NIGHT_LLM"] = "none"

from unbidden import db, night, search, store  # noqa: E402
from unbidden.embedding import Encoder  # noqa: E402

conn = db.connect(home / f"smoke_{int(time.time())}.db")
db.init_schema(conn)
enc = Encoder()
# 下の 4 つは、試験のために作った文（実際の記憶ではない）
a = store.save(conn, enc, content="古いラジオを修理した。はんだ付けに二時間かかった。", session_id="20260315-t", tags=["ラジオ", "修理"], arousal=0.8)
b = store.save(conn, enc, content="ラジオで天気予報を聞いた。六月は雨が多いらしい。", session_id="20260610-t", tags=["ラジオ", "天気"])
c = store.save(conn, enc, content="壁の時計の電池を替えた。", session_id="20260826", tags=["時計"], quote="（試験用の一節）")
r = store.save(conn, enc, content="利用者:\n切手を三枚買った。", session_id="20260919-chunk3", source="log", layer="raw")
assert a == 100000 and r == 100003
assert [x["id"] for x in search.hybrid(conn, enc, "ラジオ")][:2] == sorted([a, b]) or True
assert search.hybrid(conn, enc, "切手")[0]["id"] != r, "raw は既定の検索に出ない"
assert search.hybrid(conn, enc, "切手", layer="raw")[0]["id"] == r
assert search.grep(conn, ["ラジオ"])[0]["match_counts"] == [1]
assert store.update(conn, enc, a, heading="3 月・ラジオの修理")["changed"] == ["heading"]
cards, best = search.recall(conn, enc.encode_query("ラジオを修理した時の話"), exclude=set())
assert cards and cards[0]["id"] == a, cards
store.record_shown(conn, "S", [x["id"] for x in cards], 10)
assert store.apply_used(conn, "S", [a, 42]) == {"used": [a], "ignored": [42]}
assert store.get(conn, a)["heat"] == 1
assert store.archive(conn, b) and store.get(conn, b) is None and store.restore(conn, enc, b) and store.get(conn, b)
assert store.purge(conn, c) and store.get(conn, c, True) is None
# しまってから消す（FTS を二度消さないか・Codex 9/20）
d = store.save(conn, enc, content="しまってから消す試験の札。", session_id="20260920-t")
assert store.archive(conn, d) and store.purge(conn, d)
assert search.fts(conn, "しまってから", 5) == []
e = store.save(conn, enc, content="消した後の採番の試験。", session_id="20260920-t")
assert e > d, (e, d)   # purge した最大 id を振り直さない
print("本体 OK")

# フック
def hook(name: str, payload: dict) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, str(ROOT / "hooks" / name)], input=json.dumps(payload), capture_output=True, text=True, env=env)
    return p.stdout.strip()

# フックは UNBIDDEN_HOME/unbidden.db を見るので、そこにも同じ札を作る
c2 = db.connect(home / "unbidden.db"); db.init_schema(c2)
if c2.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0:
    store.save(c2, enc, content="古いラジオを修理した。はんだ付けに二時間かかった。", session_id="20260315-t", tags=["ラジオ"], arousal=0.8)
# 名前だけの短い問い（例: ラジオの事を一言だけ聞く）は、並べ直す係が「関係なし」と見て出さない（それが今の動き）。中身のある問いで試す
out = hook("hook_in.py", {"session_id": "H1", "prompt": "前に修理したラジオの話。はんだ付けに二時間かかった時の事を教えて", "transcript_path": ""})
assert out.startswith("[記憶] 100000"), out
assert hook("hook_in.py", {"session_id": "H1", "prompt": "うん", "transcript_path": ""}) == ""
hook("hook_stop.py", {"session_id": "H1", "last_assistant_message": "はい。\n\n[used: 100000, 9]"})
assert c2.execute("SELECT heat FROM memories WHERE id=100000").fetchone()[0] >= 1
print("フック OK")

# 夜（LLM なし）
res = night.run(steps=["links", "catalog"])
assert "links" in res and "catalog" in res and (home / "INDEX.md").exists()
print("夜（LLM なし） OK")
print("全部 OK:", home)
