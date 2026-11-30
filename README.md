# Unbidden

> 思い出そうとする前に、もう思い出している。

Claude Code（と、MCP が使えるクライアント）のための、手元で動く記憶です。記憶は SQLite のファイル 1 つに置きます。

- **先回り**: 入力のたびに、関係のありそうな記憶の見出しを数枚、先に添えます（`UserPromptSubmit` フック）。アシスタントが検索しようと思う前に、見出しが目の前にあります。
- **使われた記憶が残る**: アシスタントが返事の末尾に `[used: id, id]` と書くと、その記憶の温度が上がります（`Stop` フック）。使われない記憶は、少しずつ冷えて沈みます。
- **夜の処理**: 1 日 1 回、会話ログから出来事の札を作り、札と札の間に線を引き、温度の高い順に目録（`INDEX.md`）を組み直します。

## 今の状態

1 人の環境（macOS・Python 3.12）で毎日動いている物から、個人の中身を外して置いた写しです。

**この写しで確かめた事**
- `tests/smoke.py` が通る（本体の出し入れと検索・フック 2 つ・言葉の係なしの夜の処理）
- `python -m unbidden night --dry-run` が、Cloudflare・会話ログ・言葉の係のどれも無い状態で、各工程を理由つきで飛ばして終わる

**確かめていない事**
- `pip install` からの新しい導入
- Windows
- この写しでの、言葉の係（Ollama・`claude -p`）を使う夜の工程と、Cloudflare D1 との同期

**入っていない物**
- **会話ログから発言を切り出す部分。** 会話ログの形は人によって違うので、各自で用意します。要る関数は `unbidden/ingest.py` の頭に書いてあります。無い時、夜の処理は取り込みの工程だけを飛ばします
- **仕様書。** 個人の経緯と一緒に書いてあるので、書き直してから足します。コードのコメントにある「①-2」「③-3」のような番号は、その仕様書の節の番号です

## 何があるか

| 場所 | 中身 |
|---|---|
| `unbidden/` | 本体（Python パッケージ） |
| `hooks/hook_in.py` | 先回りのフック（`UserPromptSubmit`） |
| `hooks/hook_stop.py` | 使った記憶の申告を受けるフック（`Stop`） |
| `schemas/` | 夜の言葉の係が返す JSON の型 |
| `tests/smoke.py` | 通しの試験（仮の置き場で動く・pytest 不要） |

| 部品 | ファイル | 一行で |
|---|---|---|
| 置き場・初期値 | `config.py` | 環境変数と数値の初期値。数値は「まず動かして測る」ための値 |
| DB | `db.py` | SQLite（WAL）・全文検索（FTS5 trigram）・sqlite-vec |
| 埋め込み | `embedding.py` | ruri-v3-310m を onnxruntime と tokenizers で動かす（torch なし） |
| 出し入れ | `store.py` | save／open／update／archive／restore／purge／link。変更は全部 `events` に 1 行残る |
| 引く | `search.py` | hybrid（全文検索＋ベクトル＋RRF＋時間による減衰）／grep／recent／random／recall（先回り） |
| 並べ直す | `rerank.py` | ruri-v3-reranker-310m で候補を採点し直す（任意。無ければ近さだけで動く） |
| MCP | `server.py` | search_memory・grep_memory・save_memory・open_memory・get_index など。delete は消さずにしまう（archive） |
| 夜 | `night.py` `llm.py` `ingest.py` `d1.py` | backup → sync_in → ingest → events → retitle → links → conflicts → catalog → dream → sync_out |
| 追記箱 | `outbox.py` | 正本に書けない日（写しの上で動かす日）の保存を JSONL にためて、後で取り込む |

## 先回りの仕組み（`hooks/hook_in.py`）

1. **名前の道**: 入力に新しく出た名前（カタカナ 3 字以上・英数 3 字以上・「」の中・漢字 2 字以上）が、記憶のタグか見出しに字面で当たれば、候補にします。名前かどうかは珍しさで決めます（全体の本文で 150 枚以下にしか出ない言葉・`NAME_MAX_DOCS`）
2. **近さの道**: 今の一言 7 割＋直近 3 往復 3 割で埋め込みを作り（`PROMPT_WEIGHT`）、近い記憶を候補にします
3. **並べ直す係**: 候補 10 枚を読ませて採点し、0.05 以上を上から 4 枚だけ出します（`RERANK_MIN`・`RECALL_TOP`）。関係のない入力には全部 0.01 以下が付くので、「出さない」が言えます
4. 同じ話の続き・短すぎる入力・目録に既にある記憶・その会話で 1 度出した記憶は、出しません

近さ（cos）だけでは、当たりと外れを分けられませんでした。ruri v3 は、関係のない文どうしでも cos が 0.75〜0.83 出ます。それで 3 の係を足しています。

## 要る物

- Python 3.12 以上と、`pyproject.toml` の依存（mcp・sqlite-vec・numpy・onnxruntime・tokenizers・jsonschema）
- 埋め込みのモデル [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) の ONNX（約 1.2 GB）。`python -m unbidden model --python <optimum の入った python>` で書き出します
- 並べ直す係のモデル [cl-nagoya/ruri-v3-reranker-310m](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m) の ONNX（8 ビット版で約 310 MB）は任意です。`python -m unbidden model --rerank --python …`
- 夜の言葉の係（出来事の札・見出し・因果の線）は、Ollama か `claude -p` のどちらか。無ければ、その工程だけを飛ばします

## 環境変数

| 名前 | 何 | 既定 |
|---|---|---|
| `UNBIDDEN_LLM_ROOT` | 会話ログ（`log/*.md`）・目録（`INDEX.md`）の置き場。**自分の置き場を指定して使う** | このリポジトリの 2 つ上 |
| `UNBIDDEN_HOME` | 記憶の正本（`unbidden.db`）・`logs/`・`outbox/`・`backup/` の置き場 | `<UNBIDDEN_LLM_ROOT>/unbidden` |
| `UNBIDDEN_MODEL_DIR` | モデルの ONNX の置き場 | OS のキャッシュ |
| `UNBIDDEN_BACKUP_DIR` | 夜の控えの置き場 | `<UNBIDDEN_HOME>/backup` |
| `UNBIDDEN_NIGHT_LLM` | 夜の言葉の係。`ollama`／`claude`／`none` | `ollama` |
| `UNBIDDEN_CLAUDE_MODEL` | `claude -p` に渡すモデル名 | `sonnet` |
| `UNBIDDEN_USER_LABEL`・`UNBIDDEN_AI_LABEL` | 生ログに付ける話者の名前 | 利用者・アシスタント |
| `UNBIDDEN_D1_NAME`・`UNBIDDEN_D1_WORKER_DIR` | Cloudflare D1 と同期する時だけ。両方ある時に同期する | 無し（同期しない） |
| `UNBIDDEN_DREAM` | `1` で夜の「夢」の工程を動かす | 動かさない |
| `UNBIDDEN_MIRROR` | `1` で「写しの上」として動く（保存は DB に書かず追記箱へ）。`0` で正本として動く | 指定が無ければ、置き場に `.mirror` というファイルがある時だけ写し |
| `UNBIDDEN_WAKE_PREFIX` | 決まった時刻に自動で送る入力の、頭に付ける文字列。これで始まる入力には記憶を添えない | `[night shift prompt]` |
| `UNBIDDEN_HOOKS_OFF` | `1` でフックを黙らせる（夜の係が `claude -p` を呼ぶ時に使う） | 無し |

## 命令

```
python -m unbidden stats                    # 件数・層・ベクトル・線・台帳
python -m unbidden serve                    # MCP サーバー（stdio）
python -m unbidden night                    # 夜の処理（全工程）
python -m unbidden night --steps events --date 2026-09-19   # ある日の、ある工程だけ
python -m unbidden night --dry-run          # 何をするかだけ
python -m unbidden catalog                  # 目録を今すぐ組む
python -m unbidden warm <id> <id> …         # 手で選んだ記憶を温める（最初の目録を手で作る時）
python -m unbidden reingest                 # 生ログを会話ログから切り直す（今の生ログは全部しまう）
python -m unbidden backup [--hourly]        # 控えを 1 本取る
python -m unbidden import-outbox            # 追記箱を取り込む
python -m unbidden purge <id> --i-mean-it   # 物理削除（戻せない。台帳に id と時刻だけ残る）
python -m unbidden model [--rerank] --python <python>   # モデルの ONNX を書き出す
python -m unbidden hooks-config             # settings.json に足す JSON を表示
python -m unbidden mcp-config               # MCP の設定に足す JSON を表示
```

通しの試験:

```
python tests/smoke.py        # 一時フォルダを作って、その中だけで動く
```

## Claude Code への登録

1. **MCP**: `python -m unbidden mcp-config` の出力を、`~/.claude.json` の `mcpServers` に足す
2. **フック**: `python -m unbidden hooks-config` の出力を、`~/.claude/settings.json` の `hooks` に足す
3. **目録**: `CLAUDE.md` に「最初に `INDEX.md` を読む」と 1 行。あわせて、使った記憶を返事の末尾に `[used: id, id]` と書くよう頼む（これが無いと、温度が上がりません）
4. **夜**: 1 日 1 回 `python -m unbidden night` を動かす（launchd・cron・タスク スケジューラなど）

## 戻し方

- フック: `settings.json` に足した 2 つを消す
- MCP: `~/.claude.json` から `unbidden` を消す
- 記憶そのもの: `backup/` の控えを `unbidden.db` に戻す

## 決め直す数（`config.py`）

どれも、1 人分の記憶（約 18,000 件）で測って置いた初期値です。記憶の量や書き方が違えば、変わります。

- `RECALL_MIN_COS=0.845`・`RECALL_SAME_TOPIC_COS=0.95`: ruri v3 は、関係のない入力でも cos が 0.83 ほど出ました。関係のある入力は 0.86〜0.93 でした
- `RERANK_MIN=0.05`・`RECALL_TOP=4`: 並べ直す係の点数と、1 度に添える枚数
- `HEAT_DECAY=0.995`: 温度の冷め方
- 目録は、温度順 80 枚＋約束 10 枚

## ライセンス

MIT。モデル（ruri-v3-310m・ruri-v3-reranker-310m）は、それぞれのモデルカードのライセンス（Apache-2.0）に従います。
