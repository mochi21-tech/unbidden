# -*- coding: utf-8 -*-
"""session_id から会話日（event_date）を抽出する。

D1 と同期する場合は、D1 側で会話日を付ける処理と同じ決まりにしておく（ずれると、同じログの会話日が
どちらで保存したかで変わる）。対応する形:
    20260612 / 20260611-chunk17                     → 単日
    20260609-10-chunk9 / 20260425-27-chunk58        → 複数日（開始日-終了日の「日」）
    log-20260318-29-0                               → 複数日（末尾は通し番号）
    log-20260216-17 / log-20260301-0                → 単日（末尾の数字は通し番号）
    20260607_1-chunk27                              → 単日
    claude-conversation-2026-06-08-0a1b2c3d-chunk1  → 単日（ISO）
    summary_archive_2026_03_10_12                   → 複数日（アンダースコア）
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))

_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_UNDERSCORE = re.compile(r"(?:^|[^0-9])(\d{4})_(\d{2})_(\d{2})(?:_(\d{1,2})(?=$|[^0-9]))?")
_COMPACT = re.compile(r"(?:^|[^0-9])(\d{4})(\d{2})(\d{2})(?:-(\d{1,2})(?=-))?")


def _valid(y: int, m: int, d: int) -> bool:
    if not (2020 <= y <= 2099):
        return False
    try:
        date(y, m, d)
        return True
    except ValueError:
        return False


def _fmt(y: int, m: int, d: int) -> str:
    return f"{y:04d}-{m:02d}-{d:02d}"


def _range(m: re.Match) -> tuple[str, str] | None:
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not _valid(y, mo, d):
        return None
    start = _fmt(y, mo, d)
    if m.lastindex and m.lastindex >= 4 and m.group(4) is not None:
        end_day = int(m.group(4))
        if end_day > d and _valid(y, mo, end_day):
            return (start, _fmt(y, mo, end_day))
    return (start, start)


def extract_event_date(session_id: str) -> tuple[str, str] | None:
    """(開始日, 終了日) を返す。単日なら同じ値。取れなければ None。"""
    m = _ISO.search(session_id)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid(y, mo, d):
            iso = _fmt(y, mo, d)
            return (iso, iso)
    m = _UNDERSCORE.search(session_id)
    if m:
        r = _range(m)
        if r:
            return r
    m = _COMPACT.search(session_id)
    if m:
        r = _range(m)
        if r:
            return r
    return None


def today_jst() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d")


def now_iso() -> str:
    """DB に書く時刻（UTC・秒まで・Z 付き）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def event_date_filter(date_from: str | None, date_to: str | None, prefix: str = "") -> tuple[list[str], list[str]]:
    """会話日の期間オーバーラップ判定。event_date が無い行は created_at の日付で代用。"""
    p = prefix
    conds: list[str] = []
    vals: list[str] = []
    if date_from:
        conds.append(f"COALESCE({p}event_date_end, {p}event_date, substr({p}created_at, 1, 10)) >= ?")
        vals.append(date_from[:10])
    if date_to:
        conds.append(f"COALESCE({p}event_date, substr({p}created_at, 1, 10)) <= ?")
        vals.append(date_to[:10])
    return conds, vals
