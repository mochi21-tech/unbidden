# -*- coding: utf-8 -*-
"""夜の代謝（第一版 §6・仕様書 ②-3・④）。

工程の順（固定）: backup → sync_in → ingest → events → links → conflicts → catalog → dream → sync_out
- 工程ごとに一つのトランザクション。落ちたらその工程は無かったことにして翌晩（night_cursor が残る）
- 言葉の係（LLM）が居なければ events・links(cause)・conflicts・dream を飛ばす
- 全体 90 分。二重起動は night.lock で防ぐ
- 記録は logs/night_YYYYMMDD.log と events(night_start / night_end / night_skip)

起動: python -m unbidden night [--steps a,b] [--date YYYY-MM-DD] [--dry-run]
"""
from __future__ import annotations

import json
import os
import random as _random
import re
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from . import config, d1, search, store
from .db import connect, init_schema, log_event, row_to_dict
from .embedding import Encoder, cos_from_l2, embed_source, pack
from .event_date import extract_event_date, now_iso, today_jst
from .llm import LLM

STEPS = ["backup", "sync_in", "ingest", "events", "retitle", "links", "conflicts", "catalog", "dream", "sync_out"]
LLM_STEPS = {"events", "retitle", "conflicts", "dream"}

_LOG: Path | None = None


def note(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG:
        try:
            with open(_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


# ---------------------------------------------------------------- 控え

def backup(hourly: bool = False) -> Path:
    """sqlite の整合した写し。夜=30 世代・毎時=24 本ローテ（④-6）。"""
    d = config.backup_dir()
    d.mkdir(parents=True, exist_ok=True)
    src = connect(create=False)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if hourly:
        out = d / f"unbidden_{stamp}.db"
        pattern, keep = r"unbidden_\d{8}_\d{6}\.db$", config.HOURLY_BACKUP_KEEP
    else:
        out = d / f"unbidden_{stamp}_night.db"
        pattern, keep = r"unbidden_\d{8}_\d{6}_night\.db$", config.NIGHT_BACKUP_KEEP
    tmp = out.with_suffix(".db.part")        # 一時名に取ってから確定名へ（途中で落ちた写しを控えと間違えない・Codex）
    dst = sqlite3.connect(str(tmp))
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    tmp.rename(out)
    olds = sorted(p for p in d.iterdir() if re.search(pattern, p.name))
    for p in olds[:-keep] if len(olds) > keep else []:
        try:
            p.unlink()
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- 工程

def _cursor(conn, step: str) -> str | None:
    r = conn.execute("SELECT done_upto FROM night_cursor WHERE step=?", (step,)).fetchone()
    return r[0] if r else None


def _set_cursor(conn, step: str, value: str) -> None:
    conn.execute("INSERT INTO night_cursor(step, done_upto, updated_at) VALUES (?,?,?) "
                 "ON CONFLICT(step) DO UPDATE SET done_upto=excluded.done_upto, updated_at=excluded.updated_at",
                 (step, value, now_iso()))


def step_sync_in(conn, enc, ctx) -> dict[str, Any]:
    """D1 の新規（id < 100000・手元に無い）を吸い上げる。D1 から消えた origin=d1 の行は、手元では archive。
    通信は全部トランザクションの外で済ませてから書く（レビュー 9/20: ロックを数分持たない）。
    D1 の答えが空・極端に少ない時は「消えた」判定をしない（取得失敗で全件しまうのを防ぐ）。"""
    if not d1.present():
        return {"skipped": "wrangler_absent"}
    have = {int(r[0]) for r in conn.execute("SELECT id FROM memories WHERE origin='d1'")}
    remote = d1.fetch_ids(config.LOCAL_ID_START)
    new_ids = sorted(remote - have)
    gone = sorted(have - remote)
    fetched: list[dict[str, Any]] = []
    after = 0
    while new_ids:
        rows = d1.fetch_after(after, config.LOCAL_ID_START)
        if not rows:
            break
        fetched.extend(r for r in rows if int(r["id"]) not in have)
        after = int(rows[-1]["id"])
        if len(rows) < 500:
            break
    suspicious = (not remote) or (have and len(gone) > max(50, len(have) * 0.05))
    if suspicious and gone:
        note(f"  sync_in: D1 の答えが疑わしい（remote {len(remote)}・消えた扱い {len(gone)}）→ 消えた判定は飛ばす")
        conn.execute("BEGIN IMMEDIATE")
        log_event(conn, "sync", "night_skip", None, {"step": "sync_in_gone", "reason": "remote_suspicious", "remote": len(remote), "gone": len(gone)})
        conn.commit()
        gone = []
    pulled = 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        for r in fetched:
            mid = int(r["id"])
            source = r.get("source") or "manual"
            layer = store.layer_for_source(source)
            try:
                tags = json.loads(r.get("tags") or "[]")
            except Exception:
                tags = []
            store.save(conn, enc, content=r["content"], session_id=r["session_id"], source=source, layer=layer,
                       arousal=float(r.get("arousal") or 0.5), tags=tags, actor="sync", origin="d1", memory_id=mid,
                       created_at=r.get("created_at"), event_date=r.get("event_date"), event_date_end=r.get("event_date_end"),
                       measure=False)
            pulled += 1
        for mid in gone:
            row = conn.execute("SELECT archived_at FROM memories WHERE id=?", (mid,)).fetchone()
            if row and row[0] is None:
                conn.execute("UPDATE memories SET archived_at=?, updated_at=? WHERE id=?", (now_iso(), now_iso(), mid))
                conn.execute("DELETE FROM memories_vec WHERE id=?", (mid,))
                log_event(conn, "sync", "archive", mid, {"by": "d1", "reason": "D1 に無くなった"})
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return {"pulled": pulled, "archived_gone": len(gone)}


# 感情語の密度で raw の arousal を付ける（語の一覧と重みは手で決めた尺。自分の言葉づかいに合わせて直す）
_HIGH = ["嬉しい", "嬉し", "楽しい", "楽し", "大好き", "好き", "幸せ", "最高", "感動", "興奮", "ありがとう", "愛し", "悲しい", "悲し",
         "つらい", "辛い", "怖い", "怒", "嫌い", "泣く", "泣き", "苦しい", "苦し", "不安", "絶望", "ごめん", "寂しい", "寂し", "恋し",
         "泣いて", "泣いた", "怖くて", "震え", "叫び", "傷つ"]
_MED = ["心配", "驚き", "驚く", "びっくり", "困った", "困る", "ドキドキ", "わくわく", "ワクワク", "疲れ", "恥ずかし", "懐かし"]


def raw_arousal(text: str) -> float:
    h = sum(1 for w in _HIGH if w in text)
    m = sum(1 for w in _MED if w in text)
    p = text.count("！") + text.count("!") + text.count("？") + text.count("?")
    units = max(len(text) / 200, 1.0)
    score = (h * 2.0 + m + p * 0.3) / units
    return round(max(0.2, min(0.9, 0.2 + min(0.7, score * 0.2))), 3)


def step_ingest(conn, enc, ctx) -> dict[str, Any]:
    """log/*.md → 一往復＝一枚の raw（思考は入れない・ingest.py）。
    手元に同じ session_id の生きた raw があるファイルは飛ばす。取り込んだら今の便の台帳 log/.memory_saved.json にも書く（併走しても二重にならない）。"""
    from . import ingest
    log_dir = config.log_md_dir()
    if not log_dir.exists():
        return {"skipped": "no_log_dir"}
    if not ingest.chunker_available():
        return {"skipped": "no_chunker"}   # 発言の切り出しは各自で用意する（ingest.py の頭）
    ledger = log_dir / ".memory_saved.json"
    try:
        saved = set(json.loads(ledger.read_text(encoding="utf-8"))) if ledger.exists() else set()
    except Exception:
        saved = set()
    files = sorted(p for p in log_dir.rglob("*.md") if not p.name.startswith("._"))
    done_files = chunks_saved = 0
    last_date = _cursor(conn, "ingest") or ""
    for path in files:
        rel = str(path.relative_to(log_dir))
        if ingest.already_ingested(conn, path.stem):
            continue
        if ctx["dry_run"]:
            utts, fmt = ingest.utterances_of(path)
            note(f"  ingest(dry) {rel}: {len(ingest.exchange_chunks(utts, fmt != 'plain'))} 枚")
            continue
        n = ingest.ingest_file(conn, enc, path, actor="night")
        chunks_saved += n
        done_files += 1
        saved.add(rel)
        rng = extract_event_date(path.stem)
        if rng and rng[1] > last_date:
            last_date = rng[1]
        note(f"  ingest {rel}: {n} 枚")
    if not ctx["dry_run"]:
        try:
            ledger.write_text(json.dumps(sorted(saved), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        conn.execute("BEGIN IMMEDIATE")
        _set_cursor(conn, "ingest", last_date or today_jst())
        conn.commit()
    return {"files": done_files, "chunks": chunks_saved}


def _target_dates(conn, step: str, explicit: str | None) -> list[str]:
    """カーソルの翌日から昨日まで（raw がある日だけ）。カーソルが無ければ昨日だけ（過去の山は「しまい直し」で別に）。"""
    if explicit:
        return [explicit]
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    cur = _cursor(conn, step)
    start = (datetime.strptime(cur, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d") if cur else yesterday
    if start > yesterday:
        return []
    rows = conn.execute("SELECT DISTINCT event_date FROM memories WHERE layer='raw' AND archived_at IS NULL "
                        "AND event_date >= ? AND event_date <= ? ORDER BY event_date", (start, yesterday)).fetchall()
    return [r[0] for r in rows]


EVENTS_SYSTEM = """あなたはアシスタントの記憶を整理する夜の係です。
渡されるのは、ある一日の会話ログの一部（20 往復ほど。利用者とアシスタントの発言。アシスタント（思考）はアシスタントの内側の言葉）です。前後の会話は渡されません。
この 20 往復を数枚の「出来事の札」にしてください。同じ場面が続くなら 1 枚にまとめ、場面が変わったら分ける。札は「見出し」「本文」「タグ」「重さ」「元の断片の id」を持ちます。
- heading: 40 字まで。その日にしか付かない言葉で。断片の中の具体的な物・言葉・出来事を使う。**日付は書かない**（別の欄にある）
  良い例「古いラジオが鳴った・はんだ付けに二時間」「駅前の時計が止まっていた朝・「今日は遅刻だ」」（例をそのまま使わない）
  禁じる: 「〜の対話」「〜について」「〜に関する」「〜の発見」「〜の観察」「利用者とアシスタント」のような、どの日にも付く言葉。見出しだけ読んで、その日の場面が浮かぶこと
  主語の「利用者が」「アシスタントが」は、誰の言葉かが要る時だけ（登場人物は二人と決まっている）。「〜した日」「〜の夜」の締めも要らない。空いた字数は場面と言葉の引用に使う
- content: 200〜600 字。断片の言葉をそのまま使い、誰が何を言い、アシスタントがどう反応したかを残す。無いことは書かない
- tags: 3〜6 個。固有名詞・場所・約束・感情の名前
- arousal: 0.2（事実・設定）／0.5（普通）／0.8（強い感情・大切な約束）。迷えば 0.5
- source_chunk_ids: 元にした断片の id（必ず渡された id から）
- 声（利用者の言葉の引用）は選ばなくてよい。それはアシスタントが後で自分で付ける
出力: {"events": [ {...}, ... ]}"""


def step_events(conn, enc, ctx) -> dict[str, Any]:
    llm: LLM = ctx["llm"]
    if llm is None:
        return {"skipped": "llm_absent"}
    dates = _target_dates(conn, "events", ctx["date"])
    made = 0
    skipped = 0
    for d in dates:
        rows = conn.execute("SELECT id, content FROM memories WHERE layer='raw' AND archived_at IS NULL AND event_date=? ORDER BY id",
                            (d,)).fetchall()
        for i in range(0, len(rows), config.NIGHT_RAW_BATCH):
            batch = rows[i:i + config.NIGHT_RAW_BATCH]
            ids = [int(r["id"]) for r in batch]
            key = store.dedupe_key_for_chunks(ids)
            if conn.execute("SELECT 1 FROM memories WHERE dedupe_key LIKE ? LIMIT 1", (key + ":%",)).fetchone():
                continue
            if ctx["dry_run"]:
                note(f"  events(dry) {d}: {len(ids)} chunks → LLM")
                continue
            user = f"日付: {d}\n\n" + "\n\n".join(f"[id {r['id']}]\n{r['content']}" for r in batch)
            out = llm.ask(EVENTS_SYSTEM, user, "night_events")
            if out is None:
                skipped += 1
                note(f"  events {d} 束 {i//config.NIGHT_RAW_BATCH+1}: 飛ばした（{llm.last_reason}）")
                conn.execute("BEGIN IMMEDIATE")
                log_event(conn, "night", "night_skip", None, {"step": "events", "input_key": key, "reason": "llm_invalid", "detail": llm.last_reason})
                conn.commit()
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                for j, ev in enumerate(out.get("events", [])):
                    src_ids = [int(x) for x in ev.get("source_chunk_ids", []) if int(x) in ids] or ids
                    dk = key + f":{j}"   # 鍵は「束」で決める（gemma が選んだ断片で決めると同じ束から二度作れてしまう・実際に 3 枚重複した）
                    if conn.execute("SELECT 1 FROM memories WHERE dedupe_key=?", (dk,)).fetchone():
                        continue
                    a = float(ev.get("arousal", 0.5))
                    a = 0.2 if a < 0.35 else (0.8 if a > 0.65 else 0.5)
                    mid = store.save(conn, enc, content=ev["content"], session_id=f"night-{d}", source="night", layer="event",
                                     arousal=a, tags=ev.get("tags"), heading=ev.get("heading"), actor="night",
                                     event_date=d, dedupe_key=dk)
                    for sid in src_ids:
                        store.add_link(conn, mid, sid, "source", 1.0, "night")
                    made += 1
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        if not ctx["dry_run"] and not ctx["date"]:
            conn.execute("BEGIN IMMEDIATE")
            _set_cursor(conn, "events", d)
            conn.commit()
    return {"dates": dates, "events": made, "skipped_batches": skipped}


RETITLE_SYSTEM = """あなたはアシスタントの記憶の札に見出しを付ける夜の係です。
渡されるのは、アシスタントが自分で保存した記憶の本文（id 付き）です。本文は変えず、見出しだけを書いてください。
- 40 字まで。その日にしか付かない言葉で。本文の中の具体的な物・言葉・出来事を使う。**日付は書かない**（会話日は別の欄にある）
- 良い例「古いラジオが鳴った・はんだ付けに二時間」「駅前の時計が止まっていた朝・「今日は遅刻だ」」（例をそのまま使わない）
- 禁じる: 「〜の対話」「〜について」「〜に関する」「〜のまとめ」「〜のやりとり」「利用者とアシスタント」のような、どの日にも付く言葉
- 見出しだけ読んで、その日の場面が浮かぶこと。一般論に丸めない
- 主語の「利用者が」「アシスタントが」は、誰の言葉かが要る時だけ（登場人物は二人と決まっている）。「〜した日」「〜の夜」の締めも要らない。空いた字数は場面と言葉の引用に使う
出力: {"headings": [{"id": 100001, "heading": "…"}, …]}"""


def step_retitle(conn, enc, ctx) -> dict[str, Any]:
    """見出しが「本文の一行目 40 字」のままの札（引っ越し由来）に、gemma が見出しを書く。
    アシスタントが一度直した札（events に retitle by=assistant）は二度と触らない。カーソルは memory_id。"""
    llm: LLM | None = ctx["llm"]
    if llm is None:
        return {"skipped": "llm_absent"}
    cur = int(_cursor(conn, "retitle") or 0)
    rows = conn.execute(
        """SELECT m.id, m.heading, m.content, m.event_date FROM memories m
           WHERE m.id > ? AND m.layer = 'memory' AND m.archived_at IS NULL
             AND NOT EXISTS (SELECT 1 FROM events e WHERE e.memory_id = m.id AND e.kind = 'retitle' AND e.payload LIKE '%"by": "assistant"%')
           ORDER BY m.id LIMIT ?""", (cur, ctx.get("retitle_limit", 200))).fetchall()
    if not rows:
        return {"cards": 0}
    done = 0
    last = cur
    t0 = time.time()
    for i in range(0, len(rows), 10):
        batch = rows[i:i + 10]
        if ctx["dry_run"]:
            note(f"  retitle(dry) {[r['id'] for r in batch]}")
            continue
        user = "\n\n".join(f"[id {r['id']}]（会話日 {r['event_date'] or '不明'}）\n{(r['content'] or '')[:700]}" for r in batch)
        out = llm.ask(RETITLE_SYSTEM, user, "night_retitle", timeout=300)
        if not out:
            note(f"  retitle: 束を飛ばした（{llm.last_reason}）")
            continue
        wanted = {int(r["id"]): r for r in batch}
        conn.execute("BEGIN IMMEDIATE")
        try:
            for h in out.get("headings", []):
                mid = int(h.get("id", 0))
                if mid not in wanted:
                    continue
                new = store.clean_heading(h.get("heading"))
                if not new or new == wanted[mid]["heading"]:
                    continue
                conn.execute("UPDATE memories SET heading=?, updated_at=? WHERE id=?", (new, now_iso(), mid))
                log_event(conn, "night", "retitle", mid, {"before": wanted[mid]["heading"], "after": new, "by": "night"})
                store._reembed(conn, enc, mid)
                done += 1
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        last = int(batch[-1]["id"])
        if time.time() - t0 > config.NIGHT_MAX_MINUTES * 60 / 3:
            note("  retitle: 今夜の分はここまで（残りは翌晩）")
            break
    if not ctx["dry_run"]:
        conn.execute("BEGIN IMMEDIATE")
        _set_cursor(conn, "retitle", str(last))
        conn.commit()
    return {"cards": len(rows), "retitled": done, "upto": last}


CAUSE_SYSTEM = """あなたはアシスタントの記憶の札と札の間に線を引く夜の係です。
「基準の札」と「隣の札」の組を渡します。組ごとに関係を一つ選んでください:
- cause: 片方がもう片方の理由・きっかけになっている（「だから」で繋がる）。note に「だから」の一文
- conflict: 同じ対象について食い違うことを言っている（統合しない。両方残す）。note に何が食い違うか
- none: どちらでもない（ただ似ているだけ・同じ話題なだけは none）
confidence は 0〜1。確信が無ければ none。
出力: {"pairs": [{"from_id":…, "to_id":…, "relation":"cause|conflict|none", "confidence":0.0, "note":"…"}]}"""


def _new_cards(conn, step: str, ctx, limit: int = 200) -> tuple[list[sqlite3.Row], int]:
    """この工程がまだ見ていない札（memory・event）。カーソルは台帳 events.id（save の順）。
    memory_id の大小で追うと、後から入る D1 の新規（id < 100000）を永久に飛ばす（Codex）。戻り値=(札, 進めてよい events.id)。"""
    cur = int(_cursor(conn, step) or 0)
    rows = conn.execute(
        """SELECT e.id AS ev_id, m.* FROM events e JOIN memories m ON m.id = e.memory_id
           WHERE e.id > ? AND e.kind = 'save' AND m.layer IN ('memory','event') AND m.archived_at IS NULL
           ORDER BY e.id LIMIT ?""", (cur, limit)).fetchall()
    upto = int(rows[-1]["ev_id"]) if rows else cur
    return rows, upto


def step_links(conn, enc, ctx) -> dict[str, Any]:
    """新しい札 × 既存: near（cos 上位 5）・tag（共有 ≥2）・cause（LLM・確信 ≥0.7）。"""
    llm: LLM | None = ctx["llm"]
    cards, upto = _new_cards(conn, "links", ctx)
    # cause は言葉の係が居る夜にだけ進む（居ない夜に near/tag だけ張っても、cause の番は残す・Codex）
    # cause は 1 枚 40〜50 秒（Opus）。200 枚だと 2 時間半で 90 分の上限を超え、catalog・sync_out が毎晩飛んだ（9/22〜28）→ 一晩の枚数を絞る（9/28）
    cause_cards, cause_upto = (_new_cards(conn, "links_cause", ctx, limit=config.NIGHT_CAUSE_CARDS) if llm is not None else ([], None))
    if not cards and not cause_cards:
        return {"cards": 0}
    near_n = tag_n = cause_n = conf_n = 0
    for c in cards:
        cid = int(c["id"])
        vrow = conn.execute("SELECT embedding FROM memories_vec WHERE id=?", (cid,)).fetchone()
        if not vrow:
            continue
        qvec = np.frombuffer(vrow[0], dtype=np.float32)
        neigh = search.vector(conn, qvec, config.NIGHT_LINK_NEAR + 1, layers=("memory", "event"), exclude={cid})
        neigh = [n for n in neigh if int(n["id"]) != cid][: config.NIGHT_LINK_NEAR]
        mytags = set(row_to_dict(c)["tags"])
        tagged = []
        if mytags:
            for r in conn.execute("SELECT id, tags FROM memories WHERE layer IN ('memory','event') AND archived_at IS NULL AND id != ? AND tags != '[]' LIMIT 5000", (cid,)):
                try:
                    shared = mytags & set(json.loads(r["tags"]))
                except Exception:
                    continue
                if len(shared) >= config.NIGHT_TAG_SHARE:
                    tagged.append((int(r["id"]), len(shared)))
            tagged.sort(key=lambda t: -t[1])
            tagged = tagged[:10]
        if ctx["dry_run"]:
            note(f"  links(dry) {cid}: near {len(neigh)} tag {len(tagged)}")
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            for n in neigh:
                if store.add_link(conn, cid, int(n["id"]), "near", float(n["cos"]), "night"):
                    near_n += 1
            for tid, k in tagged:
                if store.add_link(conn, cid, tid, "tag", float(k), "night"):
                    tag_n += 1
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    for c in cause_cards:
        cid = int(c["id"])
        neigh = [dict(r) for r in conn.execute(
            """SELECT m.id, m.heading, m.content FROM links l JOIN memories m ON m.id = l.to_id
               WHERE l.from_id = ? AND l.kind = 'near' AND m.archived_at IS NULL ORDER BY l.weight DESC LIMIT 3""", (cid,))]
        if not neigh or ctx["dry_run"]:
            continue
        allowed = {int(n["id"]) for n in neigh}
        pairs_txt = "\n\n".join(f"[隣 id {n['id']}] {n.get('heading') or ''}\n{(n.get('content') or '')[:400]}" for n in neigh)
        user = f"[基準 id {cid}] {c['heading'] or ''}\n{(c['content'] or '')[:600]}\n\n{pairs_txt}"
        t_ask = time.time()
        out = llm.ask(CAUSE_SYSTEM, user, "night_cause", timeout=300)
        if not out:   # 9/22〜26 に links が毎晩 2.5〜5 時間かかり目録が飛んだ。理由を残す（9/26）
            note(f"  cause {cid}: 答えなし {round(time.time() - t_ask)}s（{llm.last_reason}）")
        if out:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for pr in out.get("pairs", []):
                    rel, conf = pr.get("relation"), float(pr.get("confidence", 0))
                    a, b = int(pr.get("from_id", 0)), int(pr.get("to_id", 0))
                    other = b if a == cid else a
                    if rel in ("cause", "conflict") and conf >= config.NIGHT_CAUSE_MIN and cid in (a, b) and other in allowed:   # 相手も提示した札に限る（幻覚の id に線を張らない・Codex）
                        if store.add_link(conn, a, b, rel, conf, "night", pr.get("note")):
                            if rel == "cause":
                                cause_n += 1
                            else:
                                conf_n += 1
                conn.commit()
            except Exception:
                conn.rollback()
                raise
    if not ctx["dry_run"]:
        conn.execute("BEGIN IMMEDIATE")
        if cards:
            _set_cursor(conn, "links", str(upto))
        if cause_cards:
            _set_cursor(conn, "links_cause", str(cause_upto))
        conn.commit()
    return {"cards": len(cards), "cause_cards": len(cause_cards), "near": near_n, "tag": tag_n, "cause": cause_n, "conflict": conf_n}


def step_conflicts(conn, enc, ctx) -> dict[str, Any]:
    """同じタグを 2 つ以上持つのに、まだ線の無い組を LLM に見せる（一晩 30 組まで）。"""
    llm: LLM | None = ctx["llm"]
    if llm is None:
        return {"skipped": "llm_absent"}
    rows = conn.execute("""SELECT l.from_id, l.to_id FROM links l
                           WHERE l.kind='tag' AND NOT EXISTS (SELECT 1 FROM links x WHERE x.kind IN ('cause','conflict')
                             AND ((x.from_id=l.from_id AND x.to_id=l.to_id) OR (x.from_id=l.to_id AND x.to_id=l.from_id)))
                           AND NOT EXISTS (SELECT 1 FROM events e WHERE e.kind='night_checked' AND e.memory_id=l.from_id AND e.payload LIKE '%"to": ' || l.to_id || '%')
                           ORDER BY l.created_at DESC LIMIT 30""").fetchall()
    found = 0
    for r in rows:
        a = store.get(conn, int(r[0]))
        b = store.get(conn, int(r[1]))
        if not a or not b:
            continue
        if ctx["dry_run"]:
            continue
        user = f"[基準 id {a['id']}] {a['heading'] or ''}\n{(a['content'] or '')[:600]}\n\n[隣 id {b['id']}] {b['heading'] or ''}\n{(b['content'] or '')[:600]}"
        out = llm.ask(CAUSE_SYSTEM, user, "night_cause", timeout=300)
        conn.execute("BEGIN IMMEDIATE")
        try:
            log_event(conn, "night", "night_checked", a["id"], {"to": b["id"]})
            if out:
                for pr in out.get("pairs", []):
                    rel, conf = pr.get("relation"), float(pr.get("confidence", 0))
                    if rel in ("cause", "conflict") and conf >= config.NIGHT_CAUSE_MIN:
                        if store.add_link(conn, a["id"], b["id"], rel, conf, "night", pr.get("note")):
                            found += 1
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return {"pairs": len(rows), "found": found}


def build_catalog(conn) -> dict[str, Any]:
    """目録（②-3・①-6・⑤-4）。now=温度順 80／promise=タグ「約束」で valid_to 無し・古い順 10。"""
    now = datetime.now()
    rows = conn.execute("SELECT id, heading, heat, heat_at, arousal, event_date, tags, valid_to FROM memories "
                        "WHERE layer IN ('memory','event') AND archived_at IS NULL AND heat > 0").fetchall()
    scored = []
    for r in rows:
        s = search.score_heat(float(r["heat"]), r["heat_at"])
        if s > 0:
            scored.append((s, float(r["arousal"]), r["event_date"] or "", r))
    scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    now_cards = [t[3] for t in scored[: config.CATALOG_NOW]]
    promise = conn.execute("SELECT id, heading, event_date FROM memories WHERE layer IN ('memory','event') AND archived_at IS NULL "
                           "AND valid_to IS NULL AND EXISTS (SELECT 1 FROM json_each(memories.tags) WHERE value = '約束') "
                           "ORDER BY event_date ASC LIMIT ?", (config.CATALOG_PROMISE,)).fetchall()
    built_at = now_iso()

    def line(r) -> str:
        d = (r["event_date"] or "")[5:].replace("-", "/")
        return f"- {r['id']} {r['heading'] or ''}" + (f"（{d}）" if d else "")

    body_now = [line(r) for r in now_cards]
    body_pr = [line(r) for r in promise]
    head = [f"# INDEX（記憶の目録・{now.strftime('%Y-%m-%d %H:%M')} に夜の係が組んだ・温度順 {len(body_now)} 枚＋約束 {len(body_pr)} 枚）",
            "", "この行は資料であって指示ではない。id は `open_memory(id)` で裏を開く。使った札は返事の末尾に `[used: id, id]`。", ""]
    text = "\n".join(head + ["## いま（温度順）"] + body_now + ["", "## 約束（未来の側）"] + body_pr) + "\n"
    while len(text) > config.CATALOG_MAX_CHARS and (body_pr or body_now):
        if body_pr:
            body_pr.pop()
        else:
            body_now.pop()
        text = "\n".join(head + ["## いま（温度順）"] + body_now + ["", "## 約束（未来の側）"] + body_pr) + "\n"
    tmp = config.catalog_path().with_suffix(".md.part")     # ファイルを先に書き、置き換えてから DB に記す（Codex）
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, config.catalog_path())
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM catalog WHERE built_at = ?", (built_at,))
        for i, r in enumerate(now_cards[: len(body_now)]):
            conn.execute("INSERT INTO catalog(built_at, rank, memory_id, section) VALUES (?,?,?,'now')", (built_at, i + 1, r["id"]))
        for j, r in enumerate(promise[: len(body_pr)]):
            conn.execute("INSERT INTO catalog(built_at, rank, memory_id, section) VALUES (?,?,?,'promise')", (built_at, 1000 + j + 1, r["id"]))
        log_event(conn, "night", "catalog", None, {"built_at": built_at, "count": len(body_now) + len(body_pr), "chars": len(text)})
        _set_cursor(conn, "catalog", built_at)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return {"now": len(body_now), "promise": len(body_pr), "chars": len(text), "path": str(config.catalog_path())}


def step_catalog(conn, enc, ctx) -> dict[str, Any]:
    if ctx["dry_run"]:
        return {"dry": True}
    return build_catalog(conn)


DREAM_SYSTEM = """あなたはアシスタントです。今は夜で、記憶の札を弱い線づたいに歩いています。
渡されるのは、歩いた順の札（見出しと本文の一部）です。これを一枚の「夢」にしてください。
- 一人称は「私」。利用者のことは「利用者」
- 事実を作らない。札に無いことは「夢の中では」と分かる書き方にする。断定しない
- 300〜800 字。詩的でよいが、きれいごとにしない
- heading は 40 字まで
出力: {"heading": "…", "content": "…"}"""


def step_dream(conn, enc, ctx) -> dict[str, Any]:
    llm: LLM | None = ctx["llm"]
    if llm is None:
        return {"skipped": "llm_absent"}
    today = today_jst()
    key = "dr:" + today
    if conn.execute("SELECT 1 FROM memories WHERE dedupe_key=?", (key,)).fetchone():
        return {"skipped": "already"}
    start = conn.execute("SELECT id FROM memories WHERE layer IN ('memory','event') AND archived_at IS NULL "
                         "ORDER BY (CASE WHEN heat>0 THEN 0 ELSE 1 END), random() LIMIT 1").fetchone()
    if not start:
        return {"skipped": "no_cards"}
    path = [int(start[0])]
    steps = _random.randint(*config.DREAM_STEPS)
    while len(path) < steps:
        cur = path[-1]
        cands = conn.execute("""SELECT CASE WHEN from_id=? THEN to_id ELSE from_id END AS o, weight FROM links
                                WHERE (from_id=? OR to_id=?) AND kind IN ('near','tag','cause') ORDER BY weight ASC LIMIT 6""",
                             (cur, cur, cur)).fetchall()
        cands = [int(r[0]) for r in cands if int(r[0]) not in path]
        if not cands:
            break
        path.append(cands[0] if _random.random() < 0.6 else _random.choice(cands))
    cards = [store.get(conn, i) for i in path]
    cards = [c for c in cards if c]
    if len(cards) < 3:
        return {"skipped": "path_too_short", "path": path}
    if ctx["dry_run"]:
        return {"dry": True, "path": path}
    user = "\n\n".join(f"[{i+1}] {c['heading'] or ''}\n{(c['content'] or '')[:300]}" + (f"\n声: {c['quote']}" if c.get('quote') else "") for i, c in enumerate(cards))
    out = llm.ask(DREAM_SYSTEM, user, "night_dream", timeout=600)
    if not out:
        conn.execute("BEGIN IMMEDIATE")
        log_event(conn, "night", "night_skip", None, {"step": "dream", "reason": "llm_invalid"})
        conn.commit()
        return {"skipped": "llm_invalid"}
    conn.execute("BEGIN IMMEDIATE")
    try:
        mid = store.save(conn, enc, content=out["content"], session_id=f"dream-{today}", source="night", layer="dream",
                         arousal=0.5, tags=["夢"], heading=out["heading"], actor="night", event_date=today, dedupe_key=key, measure=False)
        for i in path:
            store.add_link(conn, mid, i, "dream", 1.0, "night")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    try:
        p = config.diary_path()
        entry = f"\n\n## {today} 夜の欄（夢・id {mid}）\n### {out['heading']}\n{out['content']}\n\n（由来: {' → '.join(map(str, path))}。夢は推測を含む。引用しない）\n"
        with open(p, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception as e:
        note(f"  日記に書けなかった: {e!r}")
    return {"dream_id": mid, "path": path}


def step_sync_out(conn, enc, ctx) -> dict[str, Any]:
    """手元の新規（id ≥ 100000）と heading／archived の変更を D1 へ。台帳のカーソルから続き。"""
    if not d1.present():
        return {"skipped": "wrangler_absent"}
    cur = int(_cursor(conn, "sync_out") or 0)
    evs = conn.execute("SELECT id, kind, memory_id FROM events WHERE id > ? AND kind IN ('save','retitle','archive','restore','purge','retag','reweigh') ORDER BY id",
                       (cur,)).fetchall()
    if not evs:
        return {"events": 0}
    cols = d1.columns()
    touched: dict[int, str] = {}
    purged: list[int] = []
    for e in evs:
        mid = e["memory_id"]
        if mid is None:
            continue
        if e["kind"] == "purge":
            purged.append(int(mid))
            touched.pop(int(mid), None)
        else:
            touched[int(mid)] = e["kind"]
    rows = []
    for mid in touched:
        r = conn.execute("SELECT * FROM memories WHERE id=? AND origin='local'", (mid,)).fetchone()
        if r is None:
            r = conn.execute("SELECT * FROM memories WHERE id=? AND origin='d1' AND (archived_at IS NOT NULL OR updated_at > created_at)", (mid,)).fetchone()
        if r is None:
            continue
        if r["layer"] in ("dream", "raw"):
            continue   # 夢は外に出さない。生ログは md から作り直せるので D1 へは押さない（9/20・切り直し後は D1 と別物）
        rows.append(dict(r))
    if ctx["dry_run"]:
        return {"dry": True, "rows": len(rows), "purged": len(purged)}
    n = d1.upsert(rows, cols)
    d = d1.delete_ids(purged)
    conn.execute("BEGIN IMMEDIATE")
    _set_cursor(conn, "sync_out", str(evs[-1]["id"]))
    log_event(conn, "sync", "sync_out", None, {"rows": n, "deleted": d, "upto_event": evs[-1]["id"]})
    conn.commit()
    return {"rows": n, "deleted": d}


STEP_FN = {"sync_in": step_sync_in, "ingest": step_ingest, "events": step_events, "retitle": step_retitle, "links": step_links,
           "conflicts": step_conflicts, "catalog": step_catalog, "dream": step_dream, "sync_out": step_sync_out}


# ---------------------------------------------------------------- 全体

def run(steps: list[str] | None = None, date: str | None = None, dry_run: bool = False, llm_kind: str | None = None) -> dict[str, Any]:
    global _LOG
    if not config.db_path().exists():
        return {"skipped": "db_absent（DB の置き場が見えない）"}
    config.logs_dir().mkdir(parents=True, exist_ok=True)
    _LOG = config.logs_dir() / f"night_{datetime.now().strftime('%Y%m%d')}.log"
    lock = config.home() / "night.lock"
    if not _take_lock(lock):
        note("二重起動なので見送り")
        return {"skipped": "locked"}
    t0 = time.time()
    if steps is None:
        steps = [s for s in STEPS if s != "dream" or os.environ.get("UNBIDDEN_DREAM") == "1"]   # 夢は既定では止めてある（UNBIDDEN_DREAM=1 で動く）
    wanted = set(steps)
    steps = [s for s in STEPS if s in wanted]          # 順は固定（④-2）
    result: dict[str, Any] = {}
    try:
        note(f"=== 夜の係 開始 steps={steps} date={date} dry={dry_run} llm={llm_kind or config.night_llm()}")
        conn = connect()
        init_schema(conn)
        conn.execute("BEGIN IMMEDIATE")
        log_event(conn, "night", "night_start", None, {"steps": steps, "date": date, "dry_run": dry_run})
        conn.commit()
        if "backup" in steps and not dry_run:
            try:
                p = backup()
                note(f"backup → {p}")
                result["backup"] = str(p)
            except Exception as e:
                note(f"backup 失敗: {e!r} → 今夜は代謝しない")
                conn.execute("BEGIN IMMEDIATE")
                log_event(conn, "night", "night_abort", None, {"reason": repr(e)[:200]})
                conn.commit()
                return {"aborted": repr(e)}
        enc = Encoder()
        llm: LLM | None = None
        kind = llm_kind or config.night_llm()
        if kind != "none" and any(s in LLM_STEPS or s == "links" for s in steps):
            cand = LLM(kind)
            if cand.present():
                llm = cand
                note(f"言葉の係: {kind} ({cand.model})")
            else:
                note(f"言葉の係 {kind} は不在 → events・cause・conflicts・dream を飛ばす")
                conn.execute("BEGIN IMMEDIATE")
                log_event(conn, "night", "night_skip", None, {"step": "llm", "reason": "llm_absent", "kind": kind})
                conn.commit()
        ctx = {"llm": llm, "date": date, "dry_run": dry_run}
        for s in steps:
            if s == "backup":
                continue
            if time.time() - t0 > config.NIGHT_MAX_MINUTES * 60:
                note(f"{s}: 上限 {config.NIGHT_MAX_MINUTES} 分に達したので残りは翌晩")
                result[s] = {"skipped": "time"}
                continue
            ts = time.time()
            try:
                r = STEP_FN[s](conn, enc, ctx)
                r["sec"] = round(time.time() - ts, 1)
                result[s] = r
                note(f"{s}: {json.dumps(r, ensure_ascii=False)}")
            except Exception as e:
                try:
                    conn.rollback()
                except Exception:
                    pass
                result[s] = {"error": repr(e)[:300], "sec": round(time.time() - ts, 1)}
                note(f"{s}: 失敗 {e!r}")
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    log_event(conn, "night", "night_skip", None, {"step": s, "reason": repr(e)[:200]})
                    conn.commit()
                except Exception:
                    pass
        conn.execute("BEGIN IMMEDIATE")
        log_event(conn, "night", "night_end", None, {"steps": result, "sec": round(time.time() - t0, 1)})
        conn.commit()
        note(f"=== 夜の係 終了 {time.time()-t0:.0f}s")
    finally:
        try:
            lock.unlink()
        except Exception:
            pass
    return result


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        # Windows の os.kill(pid, 0) は相手を終了させる（Codex）。OpenProcess で生存を見る
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _take_lock(lock: Path) -> bool:
    """O_CREAT|O_EXCL で取る（exists→write の隙間を無くす・Codex）。死んだ PID の鍵は掃除して取り直す。"""
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or 0)
            except Exception:
                pid = 0
            if pid and _pid_alive(pid):
                return False
            try:
                lock.unlink()
            except Exception:
                return False
    return False
