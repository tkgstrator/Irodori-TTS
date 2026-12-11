# Irodori-TTS LoRA 学習ガイド

> [!WARNING]
> この文書と `docker/train/`・`scripts/train/` の学習ツールは v4 以前の学習器向けです。
> `train.py` は upstream の v5 学習器に置き換わり、これらが渡す `--metrics-backend` /
> `--metrics-run-name` / `--metrics-project` / `--warmup-ratio` / `--decay-ratio` /
> `--max-epochs` を受け付けません（atmos 連携・エポック指定・早期終了・学習中サンプル生成も
> v5 学習器にはありません）。v5 Small の LoRA は `configs/train_v5_small_lora.yaml` と
> [docs/training.md](training.md) の手順で学習し、`scripts/lora/export_lora_to_safetensors.py`
> で単一ファイルに書き出してください。

任意の話者について、Irodori-TTS-500M-v2 をベースに LoRA ファインチューニングするためのエンドツーエンド手順です。学習はコンテナ一発で回せるように設計されています。

---

## 1. データセットフォーマット

1 HuggingFace dataset repo = 全話者。repo 直下の `speakers/` に話者ごとの `tar.gz` アーカイブを並べます。

```
<repo root>/
└── speakers/
    ├── <speaker1>.tar.gz
    ├── <speaker2>.tar.gz
    └── ...
```

各アーカイブを展開するとローカル側に以下の構造ができます（`hf_download_dataset.py` / `entrypoint.sh` が自動で展開します）:

```
data/
├── <speaker1>/
│   ├── manifest.jsonl   # 必須: 学習マニフェスト
│   ├── config.yaml      # 話者メタデータ（前処理・config 生成が参照）
│   └── latents/         # 必須: DACVAE で事前エンコードした latents
│       ├── 00000000_00000000.pt
│       └── ...
├── <speaker2>/
│   ├── manifest.jsonl
│   ├── config.yaml
│   └── latents/
└── ...
```

### `manifest.jsonl`

1 行 1 サンプルの JSONL。必須キー:

| key          | type   | description                                                 |
|--------------|--------|-------------------------------------------------------------|
| `text`       | str    | 書き起こしテキスト                                          |
| `latent_path`| str    | 話者ディレクトリからの相対パス。例: `latents/00000000_00000000.pt` |
| `num_frames` | int    | latents のフレーム数(時間方向長さ)                        |

例:
```json
{"text": "こんにちは、お元気ですか。", "latent_path": "latents/00000000_00000000.pt", "num_frames": 120}
```

### `latents/*.pt`

- DACVAE (`Aratako/Semantic-DACVAE-Japanese-32dim`) のエンコーダ出力を `torch.save` したもの。
- shape は `(latent_dim=32, num_frames)` で、1 サンプル = 1 ファイル。
- 生 wav はアップロード不要(学習ループは latents だけ読みます)。

> **作り方**: `prepare_manifest.py` が HuggingFace dataset を入力に取り、DACVAE の latents (`latents/*.pt`) と `manifest.jsonl` を一度に生成します。実体は HF `datasets` 経由で audio/text カラムを読むので、ソースは HF repo でも `--data-files` を使ったローカル JSONL でも構いません。

```bash
uv run --no-sync python prepare_manifest.py \
  --dataset         myorg/my_dataset \
  --split           train \
  --audio-column    audio \
  --text-column     text \
  --output-manifest data/<speaker>/manifest.jsonl \
  --latent-dir      data/<speaker>/latents \
  --device          cuda
```

ローカルで wav + 書き起こしまで済ませたい場合は、前段として `tts-preprocess` スキル（`scripts/preprocess/`）で `data/<speaker>/{wavs/, metadata.jsonl}` を作り、それを HF repo に push してから上記コマンドを回すのが定番ルートです。

### 外部 HF parquet からの取り込み（`rebuild_speaker_dataset.py`）

「**多話者の HF parquet dataset から 1 話者だけ抜き出して `data/<speaker>/{wavs/, metadata.jsonl}` を作りたい**」ケース向けの単一エントリです。`tts-preprocess` の前段として使い、出力をそのまま `prepare_manifest.py` に渡せます。

#### 期待する parquet スキーマ

`scripts/dataset/rebuild_speaker_dataset.py` は `huggingface_hub.HfApi` で repo 直下を走査し、`--data-files` の glob にマッチした parquet シャードを 1 本ずつ pull して読みます。各行に以下のカラムを要求します:

| column          | type                              | description                                                              |
|-----------------|-----------------------------------|--------------------------------------------------------------------------|
| `speaker`       | str                               | 話者識別子。`--speaker` と完全一致する行だけ採用                         |
| `audio`         | struct `{ bytes: binary, ... }`   | 音声バイト列。`bytes` が WAV (RIFF) ヘッダ付きならそのまま、PCM16 raw なら `44100Hz / mono / 16bit` として WAV ヘッダを被せて扱う |
| `transcription` | str                               | 書き起こし。空文字 / whitespace のみは破棄                               |

HF `datasets` 標準の `Audio()` カラムが decode 前に持つ `{bytes, path}` 形式と互換です（`path` は使いません）。サンプリングレートが 44100Hz でない場合や stereo は、現行の raw 読み出しパスでは正しく扱えないので、parquet に格納する前に揃えておく必要があります。

#### 使い方

```bash
PYTHONPATH=. uv run python scripts/dataset/rebuild_speaker_dataset.py \
  --repo-id      ultemica/genshin-impact-voices \
  --data-files   'data/ja/train-*.parquet' \
  --speaker      '神里绫华' \
  --output-dir   data/ayaka \
  --min-seconds  1.5 \
  --max-seconds  30.0 \
  --silence-db   -40 \
  --normalize-lufs -23
```

各行を 1 パスで処理します:

1. parquet 行から `(audio bytes, transcription)` を取り出す
2. 一時 wav に書き出し → ffmpeg で前後の無音除去 + LUFS ラウドネス正規化（48000Hz / mono / pcm_s16le に統一）
3. ffprobe で長さを測り、`[--min-seconds, --max-seconds]` 外なら破棄
4. 採用行に **連番のファイル名** (`wavs/000000.wav`, `000001.wav`, ...) を振り、同じイテレーションで `metadata.jsonl` の対応行も書く

`metadata.jsonl` は `{audio, text, duration}` 3 キーの JSONL になります。

> **なぜ 1 パスで書くか**: 旧フロー (`extract_hf_speaker.py` → `preprocess_audio.py`) は最後に `preprocess_audio` が「生き残った順」で wav を `f"{seq:05d}.ogg"` に renumber する一方、`metadata.jsonl` のテキスト順を更新しないため、後段で `metadata.jsonl` と `wavs/<i>.wav` を **list 位置 / file_name で join するコードがテキストと音声をずらして読む** という事故が観測されました（cps が 0.4〜80 まで散る形で顕在化）。1 パス版はループ内で wav 採番とメタデータ書き出しを同期させるので、list 位置 join が常に正しくなります。

`HF_TOKEN` を環境変数に入れておけば private repo も pull できます（`--token` で明示指定も可）。

### `config.yaml`（話者メタデータ）

各話者ディレクトリに `config.yaml` を置いておくと、前処理（LLM クリーニング）と学習 config 生成（`scripts/train/make_speaker_config.py`）の両方がこれを読みます。ファイルはユーザーが自分で作成します — repo には含まれていません。

```yaml
speaker:
  id: <speaker>              # ディレクトリ名と一致させる短い識別子
  label: <display name>      # LoRA 配布ラベル（キャラ名 / 演者名 / 任意の識別子）

# cleaning ブロックはすべて任意。演者ベース学習など話者特性が 1 つに決められない
# データでは丸ごと省略して OK。
cleaning:
  first_person: <一人称>      # 例: 私, ボク, あたし
  addressing: chan           # chan / san / kun / yobisute のいずれか
  characters:                # データに登場するキャラクター一覧（primary name + aliases）
    - name: キャラA
      aliases: [Aたん, Aちゃん]
    - name: キャラB
      aliases: []

sample_texts:                # checkpoint A/B 試聴用の固定プロンプト
  - こんにちは、今日はいい天気ですね。
  - あのさ、ちょっと相談したいことがあるんだけど、今いい？
  - えっ、本当に？それって信じられないよ。
  - ごめんなさい、少し考える時間をもらえますか。
  - わかった、それじゃあ後で連絡するね。
```

- **`speaker.id`** — ディレクトリ名と一致させる短い識別子。
- **`speaker.label`** — LoRA として配布するときに使うラベル。1 キャラの学習ならそのキャラ名、1 演者で複数キャラ混在なら演者名、といった使い分け。`train.py` が `adapter_model.safetensors` の `speaker` メタデータキーに焼き、`scripts/lora/export_lora_to_safetensors.py` にもそのまま持ち回される。
- **`cleaning.first_person`** — 話者が使う規定の一人称（例: `私`, `ボク`, `あたし`）。LLM クリーニングの判断材料として読まれる。
- **`cleaning.addressing`** — 他者への呼びかけ形式。`chan` / `san` / `kun` / `yobisute` のいずれか。
- **`cleaning.characters`** — データに登場するキャラクターの辞書。`name` が primary、`aliases` はあだ名や別表記。LLM クリーニングが人名として認識すべき文字列の正解集合として使う。演者ベースで複数キャラが混ざるケースでは複数エントリを並べる。
- **`sample_texts`** — checkpoint A/B 試聴用の固定プロンプト。`make_speaker_config.py` が `sample_generation.prompts` に展開する。空だとエラー。

キャラベースで 1 キャラ固定なら `cleaning.characters` に 1 件だけ入れる。演者ベースで複数キャラを混ぜるなら `cleaning.first_person` / `cleaning.addressing` は 1 つに決められないので省略し、`cleaning.characters` だけ列挙する運用になります。

### HuggingFace へのアップロード

HF Hub には **話者ごとに 1 つの `tar.gz` アーカイブ**としてアップロードします。無圧縮で `latents/*.pt` を数千ファイル単位で上げると、ダウンロード側が HF の xet-read-token rate limit (1000 req / 5 min) に当たってまともに pull できないため、アーカイブ化は必須です。

二段構え:

```bash
# 1. 話者ごとに manifest + 参照された latents だけを tar.gz にまとめる
uv run --no-sync python scripts/dataset/make_speaker_archives.py \
  --speakers <speaker1>,<speaker2>

# 2. speakers/<speaker>.tar.gz として HF repo に push
uv run --no-sync python scripts/dataset/hf_upload_archives.py \
  --repo-id <org>/irodori-tts-voices
```

出力は `data/_archives/<speaker>.tar.gz`、repo 側では `speakers/<speaker>.tar.gz` に配置されます。学習コンテナの `entrypoint.sh` は `scripts/dataset/hf_download_dataset.py` 経由でアーカイブを 1 話者 1 リクエストで pull し、ローカルで展開します。

`HF_TOKEN` を環境変数 or `.env` に入れておけば自動で認証されます。wav・ログ・中間ファイルはアーカイブに含まれません。

---

## 2. 学習コンテナのビルド

```bash
docker build -f docker/train/Dockerfile -t irodori-tts-train .
# もしくは compose 経由
docker compose build train
```

ベースイメージは `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`、依存は `uv.lock` に完全にピン留めされています。ベースチェックポイント (約 1.9GB) はイメージに焼かず、初回起動時に HuggingFace から自動ダウンロードします(デフォルト: `Aratako/Irodori-TTS-500M-v2`)。

---

## 3. 学習の実行

### 3.1 環境変数

| 変数                      | 必須 | 説明                                                                                                 |
|---------------------------|------|------------------------------------------------------------------------------------------------------|
| `HF_TOKEN`                | △    | HF private dataset / private base checkpoint を pull するときに必要。`data/` をローカルマウントし、public なベースモデルを使うだけなら不要 |
| `HF_DATASET`              | △    | 学習前に pull する HF dataset repo ID(全話者入りの単一 repo)。未指定なら `data/` にあるものをそのまま使う |
| `SPEAKERS`                | 任意 | カンマ区切りの話者名。`HF_DATASET` と併用するとその話者だけ pull。学習時も `SPEAKERS` に列挙された話者だけが対象(未指定なら `data/` 配下の全話者) |
| `BASE_MODEL_REPO`         | 任意 | ベースチェックポイント repo。デフォルト: `Aratako/Irodori-TTS-500M-v2`                               |
| `BASE_CKPT`               | 任意 | ベースチェックポイントのコンテナ内パス                                                               |
| `NUM_GPUS`                | 任意 | 利用する GPU の数(整数)。指定すると index `0..NUM_GPUS-1` を自動割当                              |
| `GPUS`                    | 任意 | 利用する GPU index をスペース区切り(例: `"0 1 2 3"`)。`NUM_GPUS` より優先。未指定なら見えてる GPU 全部 |
| `NO_RESUME`               | 任意 | `true` で既存 checkpoint を無視して最初から学習。未指定なら `outputs/<speaker>_lora/checkpoint_*` から自動 resume |
| `METRICS_BACKEND`         | 任意 | メトリクスロギングのバックエンド。`none`(デフォルト)または `atmos`                                   |
| `METRICS_PROJECT`         | 任意 | メトリクスのプロジェクト名。yaml 側で `${METRICS_PROJECT}` として参照される(pyaml-env が展開)         |
| `ATMOS_TOKEN`             | 任意 | `METRICS_BACKEND=atmos` のときのみ使用。指定すると atmos に自動ログインされる                        |
| `ATMOS_BASE_URL`          | 任意 | `METRICS_BACKEND=atmos` のときのみ使用。atmos サーバの URL(例: `https://atmos-staging.qleap.jp`)  |
| `ATMOS_VISIBILITY`        | 任意 | `METRICS_BACKEND=atmos` のときのみ使用。atmos run の公開範囲                                        |

### 3.2 `docker/train/compose.yaml`

学習用の compose ファイルはリポジトリに同梱されています (`docker/train/compose.yaml`)。`.env` をリポジトリルートに置いて `HF_TOKEN` を入れるだけで回せます。atmos にメトリクスを送るときは `METRICS_BACKEND=atmos` と `ATMOS_TOKEN` を追加で入れてください。`build:` と `image:` の両方を持っているので `docker compose` がイメージを自動ビルドします(既にビルド済みなら pull)。

`.env`:
```
HF_TOKEN=hf_xxx
# atmos にメトリクスを送る場合
# METRICS_BACKEND=atmos
# ATMOS_TOKEN=xxxxxxxx
# (任意) デフォルトの staging サーバ以外を使う場合
# ATMOS_BASE_URL=<your-atmos-host>
```

起動:
```bash
docker compose -f docker/train/compose.yaml build
HF_DATASET=<org>/irodori-tts-voices NUM_GPUS=8 \
  docker compose -f docker/train/compose.yaml run --rm train
```

環境変数でオーバーライドできる主なもの:

- `HF_DATASET` — 必須。全話者入りの HF dataset repo。
- `SPEAKERS` — カンマ区切りで学習対象サブセット指定 (例: `<speaker1>,<speaker2>`)。未指定なら `data/` 配下の全話者が対象。
- `NUM_GPUS` — 使用 GPU 数。index `0..N-1` が使われる。
- `GPUS` — 明示的な GPU index 指定 (例: `"0 2 4 6"`)。
- `NO_RESUME` — `true` で resume を無効化。

`.dockerignore` は `docker/train/Dockerfile.dockerignore` (BuildKit の `<Dockerfile>.dockerignore` 規約) に置いています。

- **`venv` volume**: 初回起動時に `entrypoint.sh` が `uv sync --frozen --no-dev` を走らせて `/app/.venv` を構築します。named volume に載せておけば 2 回目以降は `uv sync` が数秒で終わり、即 training に入れます。イメージ自体は venv を焼き込まない軽量構成なので pull/push も速いです。
- **`hf_cache` volume**: tokenizer / Semantic-DACVAE codec など HF hub の取得物がキャッシュされるので、コンテナを作り直しても再ダウンロードが走りません。
- `./data` をマウントしておくと、次回以降は同じ latents を再ダウンロードせずに済みます。
- `./outputs` には話者ごとに `outputs/<speaker>_lora/{checkpoint_best_val_loss_*, train.log, samples/}` が出ます。
- `./models` にベースチェックポイントが落ちてくるので、マウントしておけば全話者・全コンテナ再実行で使い回せます。
- `HF_DATASET` を外せばダウンロードをスキップし、既にマウント済みの `data/<speaker>/` をそのまま学習します。`SPEAKERS` も空なら `data/` 配下の全話者が対象です。
- `NUM_GPUS` を指定すると index `0..N-1` が使われます。話者は **LPT (Longest Processing Time first) 貪欲法**で `manifest.jsonl` の行数に基づき GPU に割り当てられ、総データ件数がおおむね均等になるようバランスされます(例: 2GPU で `100/100/100/500` → `(500)` と `(100,100,100)` に分割)。特定の index を明示したい場合は `GPUS` を使ってください。

---

## 4. コンテナ内部の処理フロー

`docker/train/entrypoint.sh` が以下を順に実行します。

1. ベースチェックポイントを HF から pull(既に存在すればスキップ)
2. `HF_DATASET` から dataset repo を pull(`SPEAKERS` 指定時はそれに該当するサブディレクトリだけを `allow_patterns` で pull)
3. 学習対象話者を決定(`SPEAKERS` → 未指定なら `data/` を自動スキャン)
4. 各話者の `manifest.jsonl` と `latents/` の存在をチェック
5. 話者ごとの config `configs/train_500m_v2_<speaker>_lora.yaml` を必要に応じて生成 (`scripts/train/make_speaker_config.py`)
6. `scripts/train/train_multi_speaker.sh` で GPU 並列起動(LPT 貪欲法で各 GPU に話者を負荷分散、manifest の行数に基づきおおむね均等になるよう割り当てる)

各 GPU は `CUDA_VISIBLE_DEVICES` で 1 話者に pin され、stdout/stderr は `outputs/<speaker>_lora/train.log` に追記されます。

---

## 5. ハイパラとスケジューラ

デフォルトは `configs/train_500m_v2/lora/default.yaml`。主要値:

| 項目                        | 値                                        |
|-----------------------------|-------------------------------------------|
| `max_epochs`                | 200(早期停止前提の上限)                |
| `batch_size`                | 8                                         |
| `gradient_accumulation_steps`| 4                                        |
| `learning_rate`             | 1e-4                                      |
| `lora_r` / `lora_alpha`     | 32 / 64                                   |
| `speaker_condition_dropout` | 1.0(テキストのみで学習、inference で話者指定不要) |
| `lr_scheduler`              | WSD                                       |
| `warmup_ratio`              | 0.02                                      |
| `decay_ratio`               | 0.10                                      |
| `valid_ratio`               | 0.05(`[50, 100]` 件に clamp)            |
| `valid_every`               | 50 ステップ                               |
| `early_stop_enabled`        | `true`                                    |
| `early_stop_min_step`       | 1000                                      |
| `early_stop_patience`       | 20(val eval 回数)                      |
| `early_stop_min_delta`      | 1e-3                                      |
| `early_stop_regression_ratio`| 0.10                                     |

`warmup_ratio` / `decay_ratio` を指定すると、`max_epochs × ステップ/epoch` から導出された `max_steps` に比例して warmup / stable / decay の step 数が自動計算されます(公式の base 学習と同じ 2% / 88% / 10% が初期値)。データ件数を変えても再チューニング不要です。

### 環境変数でハイパラを上書き

テンプレートをいじらず、環境変数だけで主要ハイパラを上書きできます(設定した値が `train.py` の CLI フラグに変換されて全話者の run に適用)。

| 環境変数                         | 対応 CLI フラグ                    |
|----------------------------------|------------------------------------|
| `MAX_EPOCHS`                     | `--max-epochs`                     |
| `BATCH_SIZE`                     | `--batch-size`                     |
| `GRADIENT_ACCUMULATION_STEPS`    | `--gradient-accumulation-steps`    |
| `LEARNING_RATE`                  | `--lr`                             |
| `WEIGHT_DECAY`                   | `--weight-decay`                   |
| `WARMUP_RATIO`                   | `--warmup-ratio`                   |
| `DECAY_RATIO`                    | `--decay-ratio`                    |
| `MIN_LR_SCALE`                   | `--min-lr-scale`                   |
| `LORA_R`                         | `--lora-r`                         |
| `LORA_ALPHA`                     | `--lora-alpha`                     |
| `LORA_DROPOUT`                   | `--lora-dropout`                   |
| `TEXT_CONDITION_DROPOUT`         | `--text-condition-dropout`         |
| `SPEAKER_CONDITION_DROPOUT`      | `--speaker-condition-dropout`      |
| `VALID_EVERY`                    | `--valid-every`                    |
| `SAVE_EVERY`                     | `--save-every`                     |
| `CHECKPOINT_BEST_N`              | `--checkpoint-best-n`              |
| `SEED`                           | `--seed`                           |
| `EXTRA_TRAIN_ARGS`               | 上記以外の任意フラグを素通しで追加(例: `"--some-flag 42"`) |

compose の `environment:` で指定する例:
```yaml
environment:
  HF_DATASET: <org>/irodori-tts-voices
  NUM_GPUS: 8
  MAX_EPOCHS: 100          # template の 200 から短縮
  LEARNING_RATE: 5e-5      # 1e-4 -> 5e-5 に下げる
  LORA_R: 64               # rank を上げる
  LORA_ALPHA: 128
```

環境変数で指定された値は config テンプレートより優先されます。一切指定しなければ `configs/train_500m_v2/lora/default.yaml` のデフォルトがそのまま使われます。

### 早期停止 (Early Stopping)

`max_epochs=200` を上限として、`val_loss` を監視する保守的な早期停止が組み込まれています。`train.py` は各 validation eval の直後に以下を判定します:

1. **patience**: `val_loss` が `best_val_loss - early_stop_min_delta` を `early_stop_patience` 回連続で更新できなければ停止
2. **regression**: `val_loss > best_val_loss × (1 + early_stop_regression_ratio)` になった時点で即停止
3. どちらも `step >= early_stop_min_step` の条件を満たしている時にだけ発火(初期の不安定期で誤発火しない floor)

atmos には `es/no_improve` / `es/best_val` が各 eval ごとに記録されるので、発火の兆候を事後確認できます。

パラメータ設定のメモ:

- **保守寄りの既定値**(`patience=20`, `regression_ratio=0.10`): flow matching の `val_loss` は t サンプリング分散でノイジーなので、短い patience / 小さい regression_ratio は誤発火しやすい。明確に過学習しているランだけ regression で捕捉し、継続改善中のランは最後まで走らせる挙動を狙った値。
- **val 側の下支え**: `valid_ratio=0.05` + clamp `[50, 100]` で最低 50 件の検証セットを確保。件数が少なすぎると `val_loss` がノイズに引きずられ ES が機能しなくなるため、この clamp は必須。
- **最良 ckpt の選択**: `val_loss` ≠ 聴感品質なので、ES は「発散検知による無駄打ち打ち切り」が主目的。最終的な ckpt 選択は `outputs/<speaker>_lora/samples/` の per-step サンプルを耳で A/B して決めるのが既定運用。

環境変数 `EXTRA_TRAIN_ARGS` で個別に無効化・チューニングすることも可能です(例: `EXTRA_TRAIN_ARGS="--no-early-stop"` 相当のフラグは未実装なので現状 YAML を書き換えるのが確実)。

---

## 6. 成果物

学習完了後、`outputs/<speaker>_lora/` 配下:

```
outputs/<speaker>_lora/
├── best_val_loss.pt       # best n 個まで
├── last.pt                # 最終ステップ
├── train.log
└── samples/               # sample_generation.prompts に従って生成された音声
    ├── step00000200_short.wav
    ├── step00000200_long.wav
    └── ...
```

`samples/` を聴いて checkpoint を決定 → `scripts/lora/export_lora_to_safetensors.py` で単一 `.safetensors` に書き出し → `models/LoRA/` に置いて推論サーバを再起動、という流れになります。サーバ側の詳細は `docs/SERVER.md` を参照。

### `adapter_model.safetensors` に埋め込まれる metadata

`train.py` は checkpoint を保存するたびに `adapter_model.safetensors` の `__metadata__` に学習時情報をフラットに注入します。safetensors は str→str 辞書しか持てないので値はすべて文字列です:

| key                   | 内容 |
|-----------------------|------|
| `uuid`                | 学習 run の UUID。resume 時は既存 `.safetensors` から読み戻して同一を維持 |
| `model_name`          | W&B run name / output dir 名 |
| `speaker`             | `data/<speaker>/config.yaml` の `speaker.name`（無ければ `id`） |
| `base_model`          | `--init-checkpoint` で指定したベースモデルのパス |
| `step`                | 保存時の optimizer step |
| `epoch`               | `step / optim_steps_per_epoch` の整数値 |
| `val_loss`            | best ckpt のときのみ（小数 6 桁） |
| `created_at`          | ISO8601（UTC） |
| `lora_r`              | `train_cfg.lora_r` |
| `lora_alpha`          | `train_cfg.lora_alpha` |
| `lora_dropout`        | `train_cfg.lora_dropout`（小数 6 桁） |
| `lora_target_modules` | `train_cfg.lora_target_modules`（例: `diffusion_attn`） |

加えて PEFT が自動で書く `format: "pt"` も保持されます。確認:

```python
from safetensors import safe_open

with safe_open(
    "outputs/<speaker>_lora/checkpoint_0004000/adapter_model.safetensors", framework="pt"
) as f:
    print(f.metadata())
```

この metadata は `scripts/lora/export_lora_to_safetensors.py` で単一 `.safetensors` に書き出すときもそのまま持ち回されるので、サーバに配信するファイル 1 個から「いつ・どのベースから・どの speaker で・何 epoch 回したか」が復元できます。配信向けの `name` / `uuid` / `defaults` / `adapter_config` は export スクリプトが別途上書き / 追加します（`docs/SERVER.md` §3 参照）。

---

## 7. トラブルシュート

| 症状                                             | 対処                                                                                     |
|--------------------------------------------------|------------------------------------------------------------------------------------------|
| `no speakers to train` で即終了                  | `HF_DATASET` を指定するか、`data/` を正しくマウントする                                   |
| `missing config configs/train_500m_v2_<s>_lora.yaml` | 通常は自動生成されるはず。それでも出る場合はベーステンプレートが壊れていないか確認     |
| atmos にログが飛ばない                           | `METRICS_BACKEND=atmos` と `ATMOS_TOKEN` を `.env` に入れて再実行                        |
| GPU が見えない                                   | `docker run --gpus all` または compose の `deploy.resources` 指定を確認                  |
| ベースチェックポイントが pull できない           | `HF_TOKEN` をセット、もしくは `BASE_MODEL_REPO` を自前のミラーに変更                      |
