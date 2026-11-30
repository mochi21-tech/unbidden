#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""先回り（UserPromptSubmit フック・仕様書 ③-3）。

stdin の JSON（session_id・prompt・transcript_path）を読み、入力＋直近 3 往復を ruri で埋め込み、
記憶の層から札（id と見出しだけ）を上位 5 枚選んで stdout に一行出す:
    [記憶] 100001 見出し ／ 100002 見出し ／ …
何が起きても exit 0・失敗は stdout 空（fail-open）。理由は UNBIDDEN_HOME/logs/hook.log に一行。

登録（シェルではなく python で直に呼ぶ。Windows でも同じ形で動くように）:
    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "<venv python> <dev/unbidden>/hooks/hook_in.py", "timeout": 5}]}]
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
_STRIP = re.compile(r"[\[\]\n\r／|]+")
_SYS_BLOCK = re.compile(r"<(system-reminder|task-notification|local-command-\w+)>.*?</\1>", re.S)
# 人が打った入力ではなく、決まった時刻に自動で送る入力（夜の便など）の頭に付けている文字列。これで始まる入力には記憶を添えない。
# 自分の運用に合わせて UNBIDDEN_WAKE_PREFIX で変える
_WAKE_PREFIX = os.environ.get("UNBIDDEN_WAKE_PREFIX") or "[night shift prompt]"
_ATTACH_OR_HB = re.compile(r"\[添付[^\]]*\]|\[HeartBeat\]")   # スマホのアプリの添付行と HeartBeat の合図（9/28）


def note(session: str, took: float, reason: str, extra: str = "") -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\thook_in\t{session[:8]}\t{took:.2f}s\t{reason}\t{extra}\n")
    except Exception:
        pass


def _text_of(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def recent_turns(path: str | None, n: int = 3, max_chars: int = 1200) -> str:
    """transcript の末尾から直近 n 往復の本文（user と assistant の text だけ）。読むだけ・書かない。"""
    if not path:
        return ""
    try:
        p = Path(path)
        if not p.exists():
            return ""
        size = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, size - 4_000_000))   # 道具の出入りが大きいと 400KB では本文に届かない（9/20 実測 0 字）
            tail = f.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""
    turns: list[str] = []
    seen = {"user": 0, "assistant": 0}
    for line in reversed(tail.splitlines()):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("isSidechain"):
            continue
        t = d.get("type")
        if t not in ("user", "assistant"):
            continue
        m = d.get("message") or {}
        if t == "user" and isinstance(m.get("content"), list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"]):
            continue
        txt = _SYS_BLOCK.sub("", _text_of(m)).strip()
        if not txt or txt.startswith((_WAKE_PREFIX, "<", "[Request interrupted")) or seen[t] >= n:
            continue   # 空・夜の便・システムの通知（<task-notification> 等）は往復に数えない
        seen[t] += 1
        turns.append(txt[:400])
        if seen["user"] >= n and seen["assistant"] >= n:
            break
    return "\n".join(reversed(turns))[-max_chars:]


_WORD = re.compile(r"[ァ-ヶー]{3,}|[A-Za-z][A-Za-z0-9_.-]{2,}|「([^」]{2,20})」")
NAME_MAX_DOCS = 150   # これより多くの札（全層）に出る言葉は名前ではない
_KANJI = re.compile(r"[一-龥々]{2,}")   # 漢字の言葉はタグだけ・当たり 30 枚まで（当たり過ぎる一語を落とすため）


def _reranker():
    """並べ直す係。ONNX が無ければ None（先回りは係なしで動く）。"""
    try:
        from unbidden.rerank import Reranker
        return Reranker()
    except Exception:
        return None


def _rerank_pick(conn, rr, prompt: str, pool: list[dict]) -> list[dict]:
    """候補を係に読ませ、RERANK_MIN 以上を点数順に RECALL_TOP 枚。cos 欄には「係の点数 近さ」を残す。"""
    if not pool:
        return []
    seen: dict[int, dict] = {}
    for c in pool:
        seen.setdefault(int(c["id"]), c)
    ids = list(seen)
    ph = ",".join("?" for _ in ids)
    body = {int(r[0]): (r[1] or "", r[2] or "") for r in conn.execute(f"SELECT id, heading, content FROM memories WHERE id IN ({ph})", ids)}
    texts = [body.get(i, ("", ""))[0] + "\n" + body.get(i, ("", ""))[1] for i in ids]
    scores = rr.score(prompt, texts)
    ranked = sorted(zip(scores, ids), key=lambda t: t[0], reverse=True)
    out = []
    for sc, i in ranked:
        if sc < config.RERANK_MIN:
            break
        c = seen[i]
        c["cos"] = f"係={sc:.2f} {c.get('cos')}"
        out.append(c)
        if len(out) >= config.RECALL_TOP:
            break
    return out


def _rank_by_cos(conn, cards: list[dict], qvec, unpack, top: int | None = None) -> list[dict]:
    """名前の道の候補を今の入力との近さ（cos）で並べ替え、RECALL_NAME_MIN_COS 以上の上位 RECALL_NAME_TOP 枚だけ残す。
    字面だけだと「効果」→「◯◯効果」のような外れが上位を埋める。近さで並べると、今の話に合う札が上に来る。"""
    if not cards:
        return cards
    import numpy as np
    scored = []
    for c in cards:
        r = conn.execute("SELECT embedding FROM memories_vec WHERE id=?", (int(c["id"]),)).fetchone()
        cos = float(np.dot(qvec, unpack(r[0]))) if r else 0.0
        if cos < config.RECALL_NAME_MIN_COS:
            continue
        c["cos"] = f"{c['cos']} {cos:.3f}"
        scored.append((cos, c))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in scored[: (top or config.RECALL_NAME_TOP)]]


def name_hits(conn, prompt: str, recent: str, exclude: set[int], limit: int) -> tuple[list[dict], list[str]]:
    """入力にある固有名詞らしい言葉（カタカナ 3 字以上・英数 3 字以上・「」の中）が、札のタグか見出しに字面で当たるか。
    直近の往復に既に出ている言葉は見ない（新しく出た名前だけ）。名前かどうかは珍しさ（全層の本文で 150 枚以下）で決める。
    名前の道が無いと、新しく出た固有名を「同じ話題の続き」と判定して引かない事があった（それで足した道）。"""
    words: list[tuple[str, bool]] = []   # (言葉, タグだけか)
    for m in _WORD.finditer(prompt):
        w = (m.group(1) or m.group(0)).strip()
        if len(w) >= 3 and w not in [x for x, _ in words] and w not in recent:
            words.append((w, False))
    for m in _KANJI.finditer(prompt):
        w = m.group(0)
        if w not in [x for x, _ in words] and w not in recent:
            words.append((w, True))
    if not words:
        return [], []
    from unbidden.db import row_to_dict
    cards: dict[int, dict] = {}
    hit_words: list[str] = []
    for w, tags_only in words[:6]:
        like = "%" + w.replace("%", "\\%").replace("_", "\\_") + "%"
        # 名前かどうかは珍しさで決める: 全層の本文で NAME_MAX_DOCS 枚より多く出る言葉は普通の言葉（実測の例: 「今日」4242 枚・「説明」1021 枚・「再起動」381 枚。固有名は 30〜100 枚ほど）
        n_all = conn.execute("SELECT count(*) FROM (SELECT 1 FROM memories WHERE archived_at IS NULL AND content LIKE ? ESCAPE '\\' LIMIT ?)",
                             (like, NAME_MAX_DOCS + 1)).fetchone()[0]
        if n_all > NAME_MAX_DOCS:
            continue
        where = "m.tags LIKE ? ESCAPE '\\'" if tags_only else "(m.tags LIKE ? ESCAPE '\\' OR COALESCE(m.heading,'') LIKE ? ESCAPE '\\')"
        rows = conn.execute(
            f"""SELECT m.* FROM memories m WHERE m.archived_at IS NULL AND m.layer IN ('memory','event') AND {where}
               ORDER BY m.heat DESC, m.arousal DESC, COALESCE(m.event_date, substr(m.created_at,1,10)) DESC LIMIT ?""",
            ([like] if tags_only else [like, like]) + [limit * 2]).fetchall()
        if not rows:
            continue
        hit_words.append(w)
        for r in rows:
            d = row_to_dict(r)
            if int(d["id"]) in exclude or int(d["id"]) in cards:
                continue
            d["cos"] = "name:" + w
            cards[int(d["id"])] = d
            if len(cards) >= limit:
                break
        if len(cards) >= limit:
            break
    return list(cards.values()), hit_words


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
    prompt = _SYS_BLOCK.sub("", str(data.get("prompt") or "")).strip()   # 背景作業の知らせ等は発言ではない
    # 添付の行 `[添付1: /path]`・`[添付: 画像]` と HeartBeat の合図は発言ではない。パスの字面（cli_temp 等）が名前の道に乗って外れを 4 枚出し、
    # [HeartBeat] は「HeartBeat」の字が入る札に係が 0.95 を付けて 4 枚外した（9/28・21 枚中 8 枚がこの二つ）→ 剥がして残りで判定
    prompt = _ATTACH_OR_HB.sub("", prompt).strip()
    if len(prompt) < 3 or prompt.startswith((_WAKE_PREFIX, "<")):
        note(session, time.time() - T0, "short_or_wake")
        return 0
    if not config.db_path().exists():
        note(session, time.time() - T0, "no_db")
        return 0
    try:
        import numpy as np

        from unbidden import search, store
        from unbidden.db import connect
        from unbidden.embedding import Encoder, pack, unpack

        conn = connect(busy_ms=config.HOOK_BUSY_MS)   # スキーマは作らない（夜の係と鍵を取り合わない・レビュー 9/20）
        enc = Encoder()
        if time.time() - T0 > config.HOOK_IN_BUDGET:
            note(session, time.time() - T0, "timeout_load")
            return 0
        recent = recent_turns(data.get("transcript_path"))
        # 今の一言を主・直近の往復は従（3 往復に薄められると前の話題の札が遅れて出る）
        qvec = enc.encode_query(prompt[: config.EMBED_MAX_CHARS])
        if recent:
            ctx = enc.encode_query((prompt + "\n" + recent)[: config.EMBED_MAX_CHARS])
            qvec = config.PROMPT_WEIGHT * qvec + (1.0 - config.PROMPT_WEIGHT) * ctx
            qvec = qvec / (float(np.linalg.norm(qvec)) or 1.0)

        shown = {int(r[0]) for r in conn.execute("SELECT memory_id FROM shown WHERE session_id=?", (session,))}
        exclude = shown | search.catalog_ids(conn)
        named_pool, hit_words = name_hits(conn, prompt, recent, exclude, config.RECALL_NAME_TOP * 6)   # 新しく出た名前は話題判定より先（9/20）
        named = _rank_by_cos(conn, list(named_pool), qvec, unpack)   # 字面の候補は今の入力との近さで並べ替えて上位だけ（珍しい名前を残し、「効果」のようなありふれた語の部分一致を落とす）

        if not named and len(prompt) < config.RECALL_MIN_PROMPT:
            note(session, time.time() - T0, "short")
            return 0
        st = conn.execute("SELECT last_embedding FROM hook_state WHERE session_id=?", (session,)).fetchone()
        if not named and st and st[0]:
            prev = unpack(st[0])
            if float(np.dot(prev, qvec)) > config.RECALL_SAME_TOPIC_COS:
                _remember(conn, session, qvec)
                note(session, time.time() - T0, "same_topic")
                return 0

        cards, best = named, 1.0
        rr = _reranker()
        if rr is not None:
            # 並べ直す係（9/23）: 名前の道の候補＋近さの候補を RERANK_POOL 枚集め、係の点数で選び直す
            pool = _rank_by_cos(conn, list(named_pool), qvec, unpack, top=config.RERANK_NAME_POOL)   # 名前の道は近さ順で数枚まで（22 枚読ませて 2.5 秒＝予算超え・9/23）
            more, best = search.recall(conn, qvec, exclude=exclude | {int(c["id"]) for c in pool}, top=config.RERANK_POOL - len(pool))
            pool = pool + more
            cards = _rerank_pick(conn, rr, prompt, pool)
        elif len(cards) < config.RECALL_TOP:
            more, best = search.recall(conn, qvec, exclude=exclude | {int(c["id"]) for c in cards})
            cards = cards + more[: config.RECALL_TOP - len(cards)]
        if not cards:
            _remember(conn, session, qvec)
            note(session, time.time() - T0, "none", f"best={best:.3f}")
            return 0
        if time.time() - T0 > config.HOOK_IN_BUDGET:
            note(session, time.time() - T0, "timeout_search")   # 出せなかった時は「直前の入力」を更新しない（次で同じ話扱いにしない・Codex）
            return 0
        parts = []
        for c in cards:
            h = _STRIP.sub(" ", c["heading"] or "").strip()[: config.HEADING_MAX]
            d = (c.get("event_date") or "")[5:].replace("-", "/")
            parts.append(f"{c['id']} {h}" + (f"（{d}）" if d else ""))   # 日付は見出しに書かず機械が添える（9/20）
        line = "[記憶] " + " ／ ".join(parts)
        store.record_shown(conn, session, [c["id"] for c in cards], len(line))
        _remember(conn, session, qvec)
        try:   # 利用者が読める形でも残す（画面には出ないので）
            with open(config.logs_dir() / "shown.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{prompt[:40].replace(chr(10), ' ')}\n")
                for c in cards:
                    f.write(f"    {c['id']}\t{c['heading'] or ''}\t{c.get('event_date') or ''}\tcos={c.get('cos')}\n")
        except Exception:
            pass
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        note(session, time.time() - T0, "shown", f"n={len(cards)} best={best:.3f} chars={len(line)}" + (f" name={','.join(hit_words)}" if hit_words else ""))
        return 0
    except Exception as e:  # fail-open
        note(session, time.time() - T0, "error", repr(e)[:200])
        return 0


def _remember(conn, session: str, qvec) -> None:
    from unbidden.embedding import pack
    from unbidden.event_date import now_iso
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO hook_state(session_id, last_embedding, turn, at) VALUES (?,?,1,?) "
            "ON CONFLICT(session_id) DO UPDATE SET last_embedding=excluded.last_embedding, turn=turn+1, at=excluded.at",
            (session, pack(qvec), now_iso()))
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:   # 何が起きても Claude Code を止めない
        sys.exit(0)
