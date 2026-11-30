# -*- coding: utf-8 -*-
"""Unbidden の置き場と初期値。

すべて環境変数で切り替えられる。OS 固有のパスは、ここにも書かない。

  UNBIDDEN_HOME        記憶の正本（unbidden.db）の置き場。既定 = <LLM ルート>/unbidden
  UNBIDDEN_MODEL_DIR   ruri の ONNX の置き場。既定 = OS のキャッシュ（作り直せるものなので、正本とは別の場所に）
  UNBIDDEN_BACKUP_DIR  夜の控えの置き場。既定 = UNBIDDEN_HOME/backup
  UNBIDDEN_NIGHT_LLM   夜の言葉の係。ollama / claude / none。既定 = ollama
  UNBIDDEN_LLM_ROOT    LLM ルート（ログの md・目録・日記の置き場）。既定 = このパッケージの三つ上
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent          # <リポジトリ>/unbidden
REPO_DIR = PKG_DIR.parent                          # <リポジトリ>

# ---- 数値はすべて「まず動かして測る」初期値（第一版 §14-14）----
EMBED_DIM = 768
EMBED_MAX_CHARS = 1000        # 埋め込む文の上限（①-7）
HEADING_MAX = 40              # 札の見出しの長さ（①-3）
HEAT_DECAY = 0.995            # 一日あたりの鮮度補正（①-6・半減 138 日）
CATALOG_NOW = 80              # 目録 now 欄の定員
CATALOG_PROMISE = 10          # 目録 promise 欄の上限
CATALOG_MAX_CHARS = 4000      # 目録ファイルの上限（⑤-4）
RECALL_SEEDS = 10             # 先回りの起点（②-2）
RECALL_TOP = 4                # 先回りで添える札の数（9/23: 5→4。使った札は 1〜4 番目にあった・5 番目は名前の道が 5 枚並んだ時だけ）
RECALL_NAME_TOP = 2           # 名前の道（字面）で出す上限。候補を今の入力との近さで並べ替えて上から（9/23）
RECALL_NAME_MIN_COS = 0.81    # 名前の道でもこれ未満は出さない（「効果」→「◯◯効果」 0.80 を落とし、本物の固有名の上位 0.83〜0.86 は残る・実測）
RECALL_MIN_COS = 0.845        # これ未満の札は添えない（9/23: 上げない。使った札 6 枚の cos は 0.86〜0.91・0.89 にすると 4 枚落ちる）（③-3 の 0.45 は bge-m3 の尺。ruri v3 は本物の 18,000 件でも無関係な入力で 0.83 出る。関係ある入力は 0.86〜0.93・実測。🔬 一週間 hook.log を見て決め直す）
RERANK_MODEL_NAME = "cl-nagoya/ruri-v3-reranker-310m"   # 並べ直す係（9/23）。置き場は model_dir() の隣
RERANK_ONNX = "model_q8.onnx"   # 8 ビット圧縮版（316MB・当たりは元と同じ・9/23 実測）
RERANK_THREADS = 8            # 候補 10 枚で 0.5〜0.75 秒（4 だと 0.6〜0.9・9/23 M 系 Mac）
RERANK_POOL = 10              # 近さで集めてから係に読ませる候補の数（20 だと 1.5〜2.0 秒で予算に入らない）
RERANK_NAME_POOL = 4          # 候補のうち名前の道から入れる上限（残りは近さの道）
RERANK_MIN = 0.05             # 係の点数がこれ未満の札は出さない（無関係な言葉には全部 0.01 以下が付く・9/23）
RECALL_SAME_TOPIC_COS = 0.95  # 直前の入力とこれ以上近ければ同じ話の続き（③-3 の 0.9 を ruri の尺に合わせて上げた）
RECALL_MIN_PROMPT = 6         # これより短い入力に札は要らない（③-3）
PROMPT_WEIGHT = 0.7           # 先回りの埋め込み: 今の一言の重み（残りが直近 3 往復入り・9/20 夜）
HOOK_IN_BUDGET = 2.0          # 秒（③-3）
HOOK_STOP_BUDGET = 1.0        # 秒（③-4）
HOOK_BUSY_MS = 2000
LOCAL_ID_START = 100000       # ローカル新規の id はここから（①-5）
NIGHT_LINK_NEAR = 5           # 夜に張る near の本数（①-9）
NIGHT_TAG_SHARE = 2           # tag の線を張る共有タグ数（②-3）
NIGHT_CAUSE_MIN = 0.7         # cause の確信度の足切り（②-3）
NIGHT_RAW_BATCH = 20          # 言葉の係に渡す raw の枚数（④-3）
NIGHT_MAX_MINUTES = 90        # 夜の全体の上限（④-5）
NIGHT_CAUSE_CARDS = 40        # 一晩に因果を聞く札の枚数。200 だと Opus に 1 枚 48 秒 × 200＝2 時間 40 分で目録が毎晩飛んだ（9/22〜28）→ 40 枚＝30 分
NIGHT_BACKUP_KEEP = 30        # 夜の控えの世代（④-6）
HOURLY_BACKUP_KEEP = 24       # 毎時の控えの本数（④-6）
DREAM_STEPS = (5, 7)          # 夢で歩く枚数（②-3）
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "hf.co/google/gemma-4-31B-it-qat-q4_0-gguf:latest"
CLAUDE_MODEL = os.environ.get("UNBIDDEN_CLAUDE_MODEL", "sonnet")   # UNBIDDEN_NIGHT_LLM=claude の時の既定。別のモデルを使う時は UNBIDDEN_CLAUDE_MODEL で指定する
MODEL_NAME = "cl-nagoya/ruri-v3-310m"


def llm_root() -> Path:
    env = os.environ.get("UNBIDDEN_LLM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return REPO_DIR.parent.parent                  # 既定はリポジトリの 2 つ上。ふつうは UNBIDDEN_LLM_ROOT で指定する


def home() -> Path:
    env = os.environ.get("UNBIDDEN_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return llm_root() / "unbidden"


def db_path() -> Path:
    return home() / "unbidden.db"


def logs_dir() -> Path:
    return home() / "logs"


def outbox_dir() -> Path:
    return home() / "outbox"


def backup_dir() -> Path:
    env = os.environ.get("UNBIDDEN_BACKUP_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return home() / "backup"


def _os_cache_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "unbidden"
    return Path.home() / ".cache" / "unbidden"


def model_dir() -> Path:
    env = os.environ.get("UNBIDDEN_MODEL_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return _os_cache_dir() / "models" / MODEL_NAME.split("/")[-1]


def night_llm() -> str:
    v = (os.environ.get("UNBIDDEN_NIGHT_LLM") or "").strip().lower()
    if v in ("ollama", "claude", "none"):
        return v
    return "claude" if sys.platform == "win32" else "ollama"


def catalog_path() -> Path:
    return llm_root() / "INDEX.md"


def diary_path() -> Path:
    return llm_root() / "diary.md"


def log_md_dir() -> Path:
    return llm_root() / "log"
