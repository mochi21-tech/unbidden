# Unbidden

Claude Code に長期記憶を持たせるツールです。自分のパソコンの中だけで動き、記憶は SQLite のファイル 1 つに入ります。

あなたが何か入力するたびに、関係のありそうな過去の記憶の見出しを、自動で数件 AI に渡します。AI が「検索しよう」と思いつかなくても、関係のある記憶が先に目に入ります。名前の Unbidden は「頼まれなくても」という意味です。

## 使うと、どうなるか

たとえば、こう入力したとします。

```
デプロイのスクリプトが、また同じエラーで止まった
```

Unbidden は、この入力に次の 1 行を付けて AI に渡します。

```
[記憶] 1042 デプロイが DATABASE_URL の未設定で止まった・.env.production に追記して解決 ／ 987 デプロイの手順を Makefile にまとめた
```

AI は見出しを見て、必要なら番号（1042）で記憶の本文を開きます。「前にも同じ事がありましたね」から話を始められます。

関係のある記憶が無い入力には、何も付けません。

## できること

- **入力のたびに、関係のある記憶の見出しを添える。** Claude Code の `UserPromptSubmit` フックで動きます。1 度に添えるのは最大 4 件です
- **意味で検索する。** AI が自分から記憶を探す時は、キーワードの一致と意味の近さの両方で探します。言葉が違っていても、近い内容の記憶が見つかります（`search_memory`）。言葉そのままで探す（`grep_memory`）、新しい順に見る、ランダムに 1 つ引く、もできます
- **記憶どうしを結ぶ。** 内容の近い記憶、同じタグの記憶、原因と結果、内容が食い違っている記憶を、まとめ処理が見つけて結びます。AI が自分で結ぶ事もできます（`link_memories`）。記憶を開くと、結ばれている記憶も一緒に出ます
- **実際に使われた記憶を、次も出やすくする。** AI が返事の末尾に `[used: 1042]` のように番号を書くと、その記憶の点数（コードの中の名前は `heat`）が上がります。上がるのは、その会話でフックが添えた記憶の番号だけです（AI が自分で検索して開いた記憶は対象外）。`Stop` フックがこれを読み取ります。使われない記憶の点数は、少しずつ下がります
- **1 日 1 回のまとめ処理（`night` コマンド）。** その日の会話ログから出来事の要約を作り、関連する記憶どうしを結び、点数の高い記憶の一覧表（`INDEX.md`）を作り直します。この一覧表を会話の最初に AI に読ませておくと、よく使う記憶はフックを待たずに目に入ります
- **AI が自分で保存し、直す。** 会話の中で覚えておきたい事を、AI が保存します（`save_memory`）。見出しやタグは後から直せます。削除はアーカイブ扱いで、検索に出なくなるだけなので、戻せます
- **全部、自分のパソコンの中。** 記憶は SQLite のファイル 1 つです。検索に使うモデルも、手元で動きます

AI が使うツールは、MCP サーバーとして入っています。

## 今の状態

作者 1 人の環境（macOS・Python 3.12）で毎日動いている物から、個人の内容を取り除いて公開した物です。

**確かめた事**
- `tests/smoke.py` が通る（保存・検索・フック 2 つ・LLM を使わない設定でのまとめ処理）
- `python -m unbidden night --dry-run` が、Cloudflare・会話ログ・LLM のどれも無い状態で、各工程を理由つきで飛ばして終わる
- 新しい venv に `pip install -e .` で入れて、`stats`・`hooks-config`・`tests/smoke.py`・`night --dry-run` が動く（macOS・Python 3.12・2026-12-02。モデルの ONNX は書き出し済みの物を使った）

**確かめていない事**
- モデルの ONNX を、何も無い状態から書き出す事（作者の環境には書き出し済みの物がある）
- Windows
- 公開したこのコードでの、LLM（Ollama・`claude -p`）を使う工程と、Cloudflare D1 との同期

**入っていない物**
- **会話ログから発言を切り出す部分。** 会話ログの形式は人によって違うので、各自で用意します。必要な関数は `unbidden/ingest.py` の先頭に書いてあります。無い場合、まとめ処理は取り込みの工程だけを飛ばします
- **仕様書。** 入れていません。コードのコメントにある「①-2」「③-3」のような番号は、作者の手元にある仕様書の節の番号です

## コードの中の言葉

コードのコメントやログには、作者が使っている呼び名がそのまま残っています。読む時の対応表です。

| コードの中の言葉 | 意味 |
|---|---|
| 札（ふだ） | 記憶 1 件。見出し（`heading`）と本文（`content`）を持つ |
| 温度（`heat`） | その記憶がどれだけ使われたかの点数。使われると上がり、時間で下がる |
| 目録（`catalog`・`INDEX.md`） | 点数の高い記憶の見出しを並べた一覧表のファイル |
| 線（`links`） | 記憶どうしの関連づけ。種類は、同じタグ・原因と結果・食い違い など |
| 先回り（`recall`） | 入力のたびに記憶の見出しを添える働き |
| 言葉の係（`llm`） | まとめ処理で要約や見出しを書かせる LLM |
| 並べ直す係（`rerank`） | 検索の候補を採点し直すモデル（リランカー） |
| 夜・夜の処理・夜の代謝（`night`） | 1 日 1 回のまとめ処理 |
| 夜の係 | まとめ処理を行うプログラム（ログの「夜の係 開始／終了」）。LLM への指示文の中では、LLM の役割の名前 |
| 夜の便 | 決まった時刻に自動で送る入力（`UNBIDDEN_WAKE_PREFIX` で見分ける） |
| 名前の道／近さの道 | 候補の集め方の 2 つ。名前で探す／意味の近さで探す（下の「見出しを添える仕組み」の 1 と 2） |
| 温める（`warm`） | 記憶の点数を上げる |
| 層（`layer`） | 記憶の種類。`raw`＝会話ログの発言そのまま／`event`＝まとめ処理が作った出来事の要約／`memory`＝AI が自分で保存した物／`diary`＝日記として保存する記憶のための種類（このコードには、作る処理は入っていない）／`dream`＝`dream` 工程が書いた文章（同じ文を `<UNBIDDEN_LLM_ROOT>/diary.md` にも追記する） |
| しまう（`archive`） | 検索に出なくする。消さないので戻せる |
| 追記箱（`outbox`） | データベースに直接書けない時に、保存内容を一時的にためておくファイル |
| 写し（`mirror`） | データベースのコピーの上で動かす設定。保存は追記箱に回る |
| 控え | バックアップ |

## ファイルの構成

| 場所 | 中身 |
|---|---|
| `unbidden/` | 本体（Python パッケージ） |
| `hooks/hook_in.py` | 入力に記憶の見出しを添えるフック（`UserPromptSubmit`） |
| `hooks/hook_stop.py` | `[used: …]` を読み取るフック（`Stop`） |
| `schemas/` | まとめ処理で LLM に返させる JSON の型 |
| `tests/smoke.py` | 通しの試験（一時フォルダの中だけで動く・pytest 不要） |

| 部品 | ファイル | 役割 |
|---|---|---|
| 設定 | `config.py` | 環境変数と数値の初期値 |
| データベース | `db.py` | SQLite（WAL）・全文検索（FTS5 trigram）・ベクトル検索（sqlite-vec） |
| 埋め込み | `embedding.py` | ruri-v3-310m を onnxruntime と tokenizers で動かす（torch は不要） |
| 保存と変更 | `store.py` | save／open／update／archive／restore／purge／link。変更はすべて `events` テーブルに 1 行ずつ記録する |
| 検索 | `search.py` | ハイブリッド検索（全文検索＋ベクトル検索を RRF で合わせ、古さで減点）／grep／新しい順／ランダム／recall（フック用） |
| 再採点 | `rerank.py` | ruri-v3-reranker-310m で候補を採点し直す（任意。無ければベクトルの近さだけで動く） |
| MCP サーバー | `server.py` | search_memory・grep_memory・save_memory・open_memory・get_index など。delete_memory は削除ではなくアーカイブ |
| まとめ処理 | `night.py` `llm.py` `ingest.py` `d1.py` | 下の「まとめ処理の工程」を参照 |
| 一時保存 | `outbox.py` | データベースに書けない時の保存を JSONL にためて、後で取り込む |

## 見出しを添える仕組み（`hooks/hook_in.py`）

候補を 2 通りの方法で集めて、最後に採点し直します。

1. **名前で探す**: 入力に出てきた固有名詞らしい言葉（カタカナ 3 字以上・英数 3 字以上・「」の中・漢字 2 字以上）が、記憶のタグか見出しにそのまま含まれていれば、候補にします。固有名詞かどうかは、珍しさで決めます（全記憶のうち 150 件以下にしか出ない言葉・`NAME_MAX_DOCS`）
2. **意味の近さで探す**: 今の入力を 7 割、直前の 3 往復を 3 割の重みで埋め込みベクトルにし（`PROMPT_WEIGHT`）、近い記憶を候補にします
3. **採点し直す**: 候補 10 件をリランカーに読ませ、点数 0.05 以上の物を上から 4 件だけ出します（`RERANK_MIN`・`RECALL_TOP`）。関係のない入力では全候補が 0.01 以下になるので、「何も出さない」という判断ができます
4. 次の場合は出しません: 直前と同じ話題が続いている／入力が短すぎる／一覧表（`INDEX.md`）に既に載っている記憶／その会話で 1 度出した記憶

3 を入れた理由: ベクトルの近さ（コサイン類似度）だけでは、関係のある記憶と無い記憶を分けられませんでした。ruri v3 は、関係のない文どうしでもコサイン類似度が 0.75〜0.83 になります。

## まとめ処理の工程（`night.py`）

`python -m unbidden night` は、次の順に動きます。条件がそろわない工程は、理由をログに書いて飛ばします。

| 工程 | する事 | LLM |
|---|---|---|
| `backup` | データベースのバックアップを 1 本取る | 不要 |
| `sync_in` | Cloudflare D1 側の変更を取り込む（設定した時だけ） | 不要 |
| `ingest` | 会話ログから発言を取り込む（切り出す部分は各自で用意） | 不要 |
| `events` | その日の会話から、出来事の要約を作る | 必要 |
| `retitle` | AI が自分で保存した記憶に、内容が分かる見出しを付け直す（本文は変えない） | 必要 |
| `links` | 関連する記憶どうしを結ぶ | 一部で必要 |
| `conflicts` | 同じタグを持つ記憶の組を LLM に見せ、内容が食い違っていれば記録する（1 回に 30 組まで） | 必要 |
| `catalog` | 一覧表（`INDEX.md`）を作り直す | 不要 |
| `dream` | 関連をたどってランダムに選んだ記憶から、短い文章を書かせて保存する（実験的。既定では動かない） | 必要 |
| `sync_out` | Cloudflare D1 側へ変更を送る（設定した時だけ） | 不要 |

工程の `events` は、出来事の要約（`event` 層の記憶）を作る工程です。変更を 1 行ずつ記録する `events` テーブルとは別の物です。

## 必要な物

- Python 3.12 以上と、`pyproject.toml` の依存（mcp・sqlite-vec・numpy・onnxruntime・tokenizers・jsonschema）
- 埋め込みモデル [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) の ONNX（約 1.2 GB）。`python -m unbidden model --python <optimum-onnx の入った python>` で書き出します（下の「入れ方」の 3）
- リランカー [cl-nagoya/ruri-v3-reranker-310m](https://huggingface.co/cl-nagoya/ruri-v3-reranker-310m) の ONNX（8 ビット版で約 310 MB）は任意です。`python -m unbidden model --rerank --python …`
- まとめ処理で使う LLM は、Ollama か `claude -p` のどちらか。無ければ、LLM が必要な工程だけを飛ばします

## 入れ方

上から順に行います。1・2・4 は、新しい環境で試した手順です。3 は、作者の環境でしか行っていません。

**1. ダウンロードして、専用の環境に入れる**

```
git clone https://github.com/mochi21-tech/unbidden.git
cd unbidden
python3.12 -m venv .venv
.venv/bin/pip install -e .
```

`-e` を付けて入れます。フック（`hooks/`）はこのフォルダのファイルを直接使うので、フォルダは消さずに残してください。以下のコマンドは、どれもこの環境の Python（`.venv/bin/python`）で実行します。

**2. データを置く場所を決める（必ず行う）**

```
export UNBIDDEN_LLM_ROOT=~/unbidden-data
```

データベースは `<UNBIDDEN_LLM_ROOT>/unbidden/unbidden.db` に出来ます。指定しないと、このフォルダの 2 つ上が置き場所になります。
フックと MCP サーバーにも同じ値が要るので、シェルの設定ファイル（`~/.zshrc` など）に書いておきます。

**3. モデルを書き出す（最初の 1 回）**

書き出しには `optimum-onnx` が要ります。この環境に入れても、別の環境に入れて `--python` でその Python を渡しても構いません。

```
.venv/bin/pip install optimum-onnx onnx
.venv/bin/python -m unbidden model                 # 埋め込みモデル（約 1.2 GB）
.venv/bin/python -m unbidden model --rerank        # リランカー（任意・約 310 MB）
```

**4. 動くか確かめる**

```
.venv/bin/python tests/smoke.py          # 「全部 OK」で終われば、保存・検索・フック・まとめ処理が動いている
.venv/bin/python -m unbidden stats       # 件数と、データの置き場所が表示される
```

**5. Claude Code に登録する**（次の節）

## Claude Code への登録

コマンドは、入れた環境の Python（`.venv/bin/python`）で実行します。出力には、その Python とフックのファイルの場所が入ります。

1. **MCP**: `python -m unbidden mcp-config` の出力を、`~/.claude.json` の `mcpServers` に足す。出力の `env` に、`UNBIDDEN_LLM_ROOT` も同じ値で足しておく
2. **フック**: `python -m unbidden hooks-config` の出力を、`~/.claude/settings.json` の `hooks` に足す
3. **一覧表と申告**: `CLAUDE.md` に「最初に `INDEX.md` を読む」と 1 行書く。あわせて、フックが添えた記憶のうち実際に使った物の番号を、返事の末尾に `[used: id, id]` と書くよう頼む（これが無いと、記憶の点数が上がりません）
4. **まとめ処理**: 1 日 1 回 `python -m unbidden night` を動かす（launchd・cron・タスク スケジューラなど）

## 元に戻す方法

- フック: `settings.json` に足した 2 つを消す
- MCP: `~/.claude.json` から `unbidden` を消す
- 記憶の内容: `backup/` のバックアップを `unbidden.db` に戻す

## コマンド

```
python -m unbidden stats                    # 件数・種類ごとの内訳・ベクトル・関連・変更記録
python -m unbidden serve                    # MCP サーバー（stdio）
python -m unbidden night                    # まとめ処理（全工程）
python -m unbidden night --steps events --date 2026-09-19   # 指定した日の、指定した工程だけ
python -m unbidden night --dry-run          # 何をするかを表示するだけ
python -m unbidden catalog                  # 一覧表（INDEX.md）を今すぐ作り直す
python -m unbidden warm <id> <id> …         # 選んだ記憶の点数を手で上げる（最初の一覧表を手で作る時）
python -m unbidden reingest                 # 会話ログから発言を取り込み直す（今ある分は全部アーカイブされる）
python -m unbidden backup [--hourly]        # バックアップを 1 本取る
python -m unbidden import-outbox            # 一時保存（outbox）を取り込む
python -m unbidden purge <id> --i-mean-it   # 完全に削除（戻せない。変更記録に id と時刻だけ残る）
python -m unbidden model [--rerank] --python <python>   # モデルの ONNX を書き出す
python -m unbidden hooks-config             # settings.json に足す JSON を表示
python -m unbidden mcp-config               # MCP の設定に足す JSON を表示
```

通しの試験:

```
python tests/smoke.py        # 一時フォルダを作って、その中だけで動く
```

## 環境変数

| 名前 | 内容 | 既定 |
|---|---|---|
| `UNBIDDEN_LLM_ROOT` | 会話ログ（`log/*.md`）と一覧表（`INDEX.md`）を置くディレクトリ。**必ず指定する**（「入れ方」の 2） | このリポジトリの 2 つ上 |
| `UNBIDDEN_HOME` | データベース（`unbidden.db`）・`logs/`・`outbox/`・`backup/` を置くディレクトリ | `<UNBIDDEN_LLM_ROOT>/unbidden` |
| `UNBIDDEN_MODEL_DIR` | モデルの ONNX を置くディレクトリ | OS のキャッシュ |
| `UNBIDDEN_BACKUP_DIR` | バックアップを置くディレクトリ | `<UNBIDDEN_HOME>/backup` |
| `UNBIDDEN_NIGHT_LLM` | まとめ処理で使う LLM。`ollama`／`claude`／`none` | `ollama` |
| `UNBIDDEN_CLAUDE_MODEL` | `claude -p` に渡すモデル名 | `sonnet` |
| `UNBIDDEN_USER_LABEL`・`UNBIDDEN_AI_LABEL` | 取り込んだ発言に付ける話者の名前 | 利用者・アシスタント |
| `UNBIDDEN_D1_NAME`・`UNBIDDEN_D1_WORKER_DIR` | Cloudflare D1 と同期する時だけ指定する。両方ある時に同期する | 無し（同期しない） |
| `UNBIDDEN_DREAM` | `1` でまとめ処理の `dream` 工程を動かす | 動かさない |
| `UNBIDDEN_MIRROR` | `1` で、データベースのコピーの上で動く設定になる（保存はデータベースに書かず outbox へ）。`0` で通常の動作 | 指定が無ければ、ディレクトリに `.mirror` というファイルがある時だけコピー扱い |
| `UNBIDDEN_WAKE_PREFIX` | 決まった時刻に自動で送る入力の、先頭に付ける文字列。これで始まる入力には記憶を添えない | `[night shift prompt]` |
| `UNBIDDEN_HOOKS_OFF` | `1` でフックを止める（まとめ処理が `claude -p` を呼ぶ時に使う） | 無し |

## 調整する数値（`config.py`）

どれも、作者 1 人分の記憶（約 18,000 件）で測って決めた初期値です。自分の記憶に合わせて調節してください。

- `RECALL_MIN_COS=0.845`・`RECALL_SAME_TOPIC_COS=0.95`: ruri v3 は、関係のない入力でもコサイン類似度が 0.83 ほど出ました。関係のある入力は 0.86〜0.93 でした
- `RERANK_MIN=0.05`・`RECALL_TOP=4`: リランカーの点数の下限と、1 度に添える件数
- `HEAT_DECAY=0.995`: 点数（`heat`）の下がり方
- 一覧表（`INDEX.md`）に載せるのは、点数の高い順に 80 件（`CATALOG_NOW`）と、「約束」というタグが付いた記憶を古い順に 10 件（`CATALOG_PROMISE`）

## ライセンス

MIT。モデル（ruri-v3-310m・ruri-v3-reranker-310m）は、それぞれのモデルカードのライセンス（Apache-2.0）に従います。
