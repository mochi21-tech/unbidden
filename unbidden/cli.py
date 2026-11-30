# -*- coding: utf-8 -*-
"""python -m unbidden <命令>

  serve            MCP サーバー（stdio）
  night            夜の代謝（--steps backup,sync_in,... / --date YYYY-MM-DD / --dry-run）
  catalog          目録を今すぐ組む（夜の catalog 工程だけ）
  warm <id>...     手で選んだ記憶を温める（--by で量）
  reingest         生ログを会話ログから切り直す（今の生ログは全部しまう。--force）
  import-outbox    Windows の日の追記箱を取り込む
  backup           控えを一本取る（--hourly で 24 本ローテ）
  purge <id>       物理削除の儀式（--i-mean-it が要る）
  stats            件数・層・ベクトル・線・台帳・カーソル
  model            ruri の ONNX を書き出す（--python <optimum-onnx の入った python>・--rerank で並べ直す係）
  hooks-config     settings.json に足す JSON を表示
  mcp-config       ~/.claude.json に足す JSON を表示
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config


def _enc():
    from .embedding import Encoder
    return Encoder()


def cmd_serve(a):
    from .server import main as serve
    serve()


def cmd_night(a):
    from . import night
    steps = a.steps.split(",") if a.steps else None
    r = night.run(steps=steps, date=a.date, dry_run=a.dry_run)
    print(json.dumps(r, ensure_ascii=False))


def cmd_catalog(a):
    from . import night
    r = night.run(steps=["catalog"])
    print(json.dumps(r, ensure_ascii=False))


def cmd_import_outbox(a):
    from . import outbox
    from .db import connect, init_schema
    conn = connect()
    init_schema(conn)
    outbox.import_all(conn, _enc())


def cmd_backup(a):
    from . import night
    p = night.backup(hourly=a.hourly)
    print(p)


def cmd_purge(a):
    from . import store
    from .db import connect
    if not a.i_mean_it:
        print("本当に消すなら --i-mean-it を付けてください（消えたら戻りません。台帳に id と時刻だけ残ります）")
        sys.exit(2)
    conn = connect(create=False)
    ok = store.purge(conn, a.id, by="user")
    print("消しました" if ok else "その id はありません")


def cmd_warm(a):
    """手で選んだ札を温める（最初の目録は、手で選んだ札から始められる）。heat+1・events(use, actor=assistant)。"""
    from .db import connect, log_event
    from .event_date import now_iso
    conn = connect(create=False)
    ids = [int(x) for x in a.ids]
    conn.execute("BEGIN IMMEDIATE")
    ok = []
    for i in ids:
        cur = conn.execute("UPDATE memories SET heat = heat + ?, heat_at = ? WHERE id = ? AND archived_at IS NULL", (a.by, now_iso(), i))
        if cur.rowcount:
            ok.append(i)
    log_event(conn, "assistant", "use", None, {"ids": ok, "ignored": [i for i in ids if i not in ok], "by_hand": True, "amount": a.by})
    conn.commit()
    print(f"温めた: {len(ok)} 枚（無かった: {len(ids)-len(ok)}）")


def cmd_reingest(a):
    """生ログを log/ の md から切り直す（思考なし・一往復一枚）。今の raw は全部しまう。"""
    from . import ingest
    from .db import connect, init_schema
    conn = connect(create=False)
    init_schema(conn)
    r = ingest.reingest_all(conn, _enc(), force=a.force)
    print(json.dumps(r, ensure_ascii=False))


def cmd_stats(a):
    from . import search
    from .db import connect, init_schema
    conn = connect()
    init_schema(conn)
    print(json.dumps(search.stats(conn), ensure_ascii=False, indent=1))
    print("home:", config.home(), "| model:", config.model_dir(), "| night_llm:", config.night_llm())


def cmd_model(a):
    if a.rerank:
        from .rerank import export_model
    else:
        from .embedding import export_model
    p = export_model(python=a.python)
    print("書き出し先:", p)


def _venv_python() -> str:
    return sys.executable


def cmd_hooks_config(a):
    import shlex
    import subprocess
    py = _venv_python()
    h = config.REPO_DIR / "hooks"

    def cmdline(*parts):   # 空白やドライブ文字を含むパスでも壊れない引用（Codex）
        return subprocess.list2cmdline(parts) if sys.platform == "win32" else " ".join(shlex.quote(str(x)) for x in parts)

    j = {
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": cmdline(py, str(h / "hook_in.py")), "timeout": 5}]}],
        "Stop": [{"hooks": [{"type": "command", "command": cmdline(py, str(h / "hook_stop.py")), "timeout": 5}]}],
    }
    print(json.dumps(j, ensure_ascii=False, indent=2))


def cmd_mcp_config(a):
    j = {"unbidden": {"type": "stdio", "command": _venv_python(), "args": ["-m", "unbidden", "serve"],
                      "env": {"PYTHONPATH": str(config.REPO_DIR)}}}
    print(json.dumps(j, ensure_ascii=False, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="unbidden", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve").set_defaults(f=cmd_serve)
    s = sub.add_parser("night"); s.add_argument("--steps"); s.add_argument("--date"); s.add_argument("--dry-run", action="store_true"); s.set_defaults(f=cmd_night)
    sub.add_parser("catalog").set_defaults(f=cmd_catalog)
    sub.add_parser("import-outbox").set_defaults(f=cmd_import_outbox)
    s = sub.add_parser("backup"); s.add_argument("--hourly", action="store_true"); s.set_defaults(f=cmd_backup)
    s = sub.add_parser("purge"); s.add_argument("id", type=int); s.add_argument("--i-mean-it", action="store_true"); s.set_defaults(f=cmd_purge)
    sub.add_parser("stats").set_defaults(f=cmd_stats)
    s = sub.add_parser("reingest"); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_reingest)
    s = sub.add_parser("warm"); s.add_argument("ids", nargs="+"); s.add_argument("--by", type=float, default=1.0); s.set_defaults(f=cmd_warm)
    s = sub.add_parser("model"); s.add_argument("--python"); s.add_argument("--rerank", action="store_true", help="並べ直す係を書き出す"); s.set_defaults(f=cmd_model)
    sub.add_parser("hooks-config").set_defaults(f=cmd_hooks_config)
    sub.add_parser("mcp-config").set_defaults(f=cmd_mcp_config)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
