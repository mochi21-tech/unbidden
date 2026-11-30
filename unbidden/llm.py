# -*- coding: utf-8 -*-
"""夜の言葉の係（仕様書 ④-3・④-4）。窓口は二本: Ollama（gemma）と Claude Code（claude -p）。

返事は JSON だけを求め、`schemas/*.json` で検証する。検証に落ちたら同じ入力で 2 回までやり直し、
駄目なら None（呼び出し側がその入力を飛ばして night_skip を書く）。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from . import config

SCHEMA_DIR = config.REPO_DIR / "schemas"
_JSON_BLOCK = re.compile(r"\{.*\}|\[.*\]", re.S)


class LLM:
    """kind = ollama / claude / none。present() が False なら不在。"""

    def __init__(self, kind: str | None = None, model: str | None = None):
        self.kind = kind or config.night_llm()
        self.model = model or (config.OLLAMA_MODEL if self.kind == "ollama" else config.CLAUDE_MODEL)

    def present(self) -> bool:
        if self.kind == "ollama":
            try:
                with urllib.request.urlopen(config.OLLAMA_URL + "/api/tags", timeout=3) as r:
                    names = [m["name"] for m in json.load(r).get("models", [])]
                return any(self.model == n or self.model.split(":")[0] == n.split(":")[0] for n in names) or bool(names)
            except Exception:
                return False
        if self.kind == "claude":
            return shutil.which("claude") is not None
        return False

    def ask(self, system: str, user: str, schema: str, timeout: int = 600) -> Any | None:
        sch = json.loads((SCHEMA_DIR / f"{schema}.json").read_text(encoding="utf-8"))
        prompt = (f"{system}\n\n{user}\n\n出力は JSON だけ。前置きも後書きも要らない。"
                  "文字列の中に注釈・自分への指示・英語のメモを混ぜない（9/20 の試運転で「// a bit too long?」が本文に混じった）。")
        self.last_reason = ""
        for attempt in range(3):
            try:
                text = self._call(prompt, timeout)
            except Exception as e:
                text = ""
                self.last_reason = f"call: {e!r}"[:200]
                continue
            obj = extract_json(text)
            if obj is None:
                self.last_reason = "not_json: " + text[:120].replace("\n", " ")
                continue
            drop_long_tags(obj, sch)
            err = validate_reason(obj, sch)
            if err:
                self.last_reason = "schema: " + err[:200]
                continue
            if self.kind == "ollama" and not looks_clean(obj):   # 英語混じりの検査は gemma だけ（Sonnet は技術の日を正しく写す・9/20）
                self.last_reason = "unclean: " + json.dumps(obj, ensure_ascii=False)[:160]
                continue
            return obj
        return None

    def _call(self, prompt: str, timeout: int) -> str:
        if self.kind == "ollama":
            body = json.dumps({"model": self.model, "prompt": prompt, "stream": False, "format": "json", "think": False,
                               "options": {"temperature": 0.3, "num_ctx": 16384}}).encode()
            req = urllib.request.Request(config.OLLAMA_URL + "/api/generate", data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r).get("response", "")
        if self.kind == "claude":
            cmd = [shutil.which("claude") or "claude", "-p", "--model", self.model, "--output-format", "json"]
            empty = config.home() / "claude_p"          # CLAUDE.md を読ませない（空の場所から呼ぶ）
            empty.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "UNBIDDEN_HOOKS_OFF": "1"}   # 声・気配・記憶のフックを動かさない（9/20）
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout,
                               cwd=str(empty), env=env)
            try:
                d = json.loads(r.stdout)
                return d.get("result", "") if isinstance(d, dict) else str(d)
            except Exception:
                return r.stdout
        raise RuntimeError("言葉の係が不在")


def extract_json(text: str) -> Any | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except Exception:
        pass
    m = _JSON_BLOCK.search(t)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


_ASCII_WORDS = re.compile(r"[A-Za-z]{3,}(?:\s+[A-Za-z]{2,}){5,}")     # 英語の文が 6 語以上続く
_COMMENT = re.compile(r"//\s*[A-Za-z]")                                  # 「// a bit too long?」型の独り言


def looks_clean(obj: Any) -> bool:
    """本文にモデルの独り言（英語の文・// のメモ）が混じっていないか。
    技術の話をした日は、製品名・ON/OFF・503 のような英字が普通に混じるので、割合の足切りは緩め（0.35）。"""
    def walk(x) -> bool:
        if isinstance(x, dict):
            return all(walk(v) for v in x.values())
        if isinstance(x, list):
            return all(walk(v) for v in x)
        if isinstance(x, str) and len(x) > 60:
            if _COMMENT.search(x) or _ASCII_WORDS.search(x):
                return False
            letters = sum(c.isascii() and c.isalpha() for c in x)
            if letters / max(len(x), 1) > 0.35:
                return False
        return True
    return walk(obj)


def drop_long_tags(obj: Any, schema: dict[str, Any]) -> Any:
    """タグ欄だけ、上限より長いタグを捨ててから検証に回す。
    長いタグが 1 つあるだけで、束ごと検証に落ちるのを防ぐ。上限は上げない（タグが長いほど、読む側の文脈を使う）。
    捨てると最少枚数を割る時だけ、上限で切って残す。"""
    if isinstance(obj, dict) and schema.get("type") == "object":
        for key, sub in (schema.get("properties") or {}).items():
            if key not in obj:
                continue
            limit = (sub.get("items") or {}).get("maxLength") if key == "tags" else None
            if limit and isinstance(obj[key], list):
                tags = obj[key]
                is_long = [isinstance(t, str) and len(t) > limit for t in tags]
                keep = [t for t, lng in zip(tags, is_long) if not lng]
                need = int(sub.get("minItems", 0)) - len(keep)
                if need > 0:
                    keep += [t[:limit] for t, lng in zip(tags, is_long) if lng][:need]
                obj[key] = keep
            else:
                drop_long_tags(obj[key], sub)
    elif isinstance(obj, list) and schema.get("type") == "array":
        for x in obj:
            drop_long_tags(x, schema.get("items") or {})
    return obj


def validate_reason(obj: Any, schema: dict[str, Any]) -> str:
    """検証に落ちた理由（通れば空文字）。"""
    try:
        import jsonschema
        jsonschema.validate(obj, schema)
        return ""
    except ImportError:
        return "" if isinstance(obj, (dict, list)) else "not_object"
    except Exception as e:
        return str(getattr(e, "message", e))


def validate(obj: Any, schema: dict[str, Any]) -> bool:
    try:
        import jsonschema
        jsonschema.validate(obj, schema)
        return True
    except ImportError:
        return isinstance(obj, (dict, list))
    except Exception:
        return False
