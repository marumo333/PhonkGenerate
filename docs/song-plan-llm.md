# 曲プラン LLM

2027-01-02 の決定。日本語の依頼から、`pipeline/song_plan_schema.json` に合う曲プラン JSON を出す。作り方は LoRA。土台は A/B で選ぶ。本番の生成と学習は、費用見積もりを見てから利用者が開始する。

## コード名

スキーマのキーはシャープだけ（`A#`）。`Bb` と `B♭` は拒否する。生成器もシャープだけを出す。以前のスキーマはコード名を空でない文字列として通していた。箱の評価で `Bb` が問題になったので、スキーマ側を狭めた。`B♭` の依頼はキー `A#` になる。

箱の試験セットは BPM 70、80、90 を含む。スキーマの BPM 下限は 70 にした。スタイルには `brazilian-funk`、`lofi`、`drift-phonk` を足した。楽器には `piano` を足した。

## モデルとライセンス

| 役割 | モデル | ライセンス | 確認 |
|---|---|---|---|
| 教師の既定 | DeepSeek V4.1 Flash。Grok Build の別エージェント | 重みは MIT | 利用条件は Cursor ToS 2026-09-03 §1.5(v)。指示は [llm-teacher-brief.md](llm-teacher-brief.md) |
| 教師の控え | `llm-jp/llm-jp-3-13b-instruct3` または `sbintuitions/sarashina2.2-3b-instruct-v0.1` | Apache 2.0 または MIT | 既定では動かさない |
| LoRA 候補 A | `llm-jp/llm-jp-3-980m-instruct3` | Apache 2.0 | モデルカード |
| LoRA 候補 B | `sbintuitions/sarashina2.2-0.5b-instruct-v0.1` | MIT | モデルカード |
| 基準 C | 980m をそのまま few-shot | Apache 2.0 | 学習しない |

PEFT は Hugging Face のライブラリで、ライセンスは Apache 2.0。出典は https://github.com/huggingface/peft/blob/main/LICENSE 。vLLM と outlines は使わない。端末の推論は Apple の MLX。

教師の出力を学習に使う。DeepSeek の重みは MIT。Cursor ToS の条件はマニフェストに残す。控えの Apache 2.0 と MIT も、出力の商用利用を禁じていない。

## 費用

この作業の上限は 15 ドル。投影が 12 ドルに達したら次を始めない。音声の 85 ドル上限とは別。見積もりの計算は `pipeline/llm/estimate.py`。tokens/s は未測定の仮定。

## 入口

```bash
modal run --detach pipeline/modal_app.py --action llm-dry
python3 -m pipeline.llm.plans --export 4000 --out /tmp/llm-plans.jsonl --seed 20270102
modal run pipeline/modal_app.py --action llm-ingest --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
modal run --detach pipeline/modal_app.py --action llm-gen
modal run --detach pipeline/modal_app.py --action llm-train-ab
modal run --detach pipeline/modal_app.py --action llm-eval
```

`llm-dry` は 20 プラン、依頼 2 つずつ、候補ごとに LoRA 10 ステップ、評価 10 件。乾式の依頼文は仮データ。本番の依頼文と歌詞は教師の JSONL を `llm-ingest` で取り込む。`llm-gen` はプランの書き出しで、LLM-jp の生成はしない。本番の学習は、利用者が開始するまで走らせない。

Modal の像は `add_local_python_source("pipeline")` で `.py` だけを載せる。実行時に読む `pipeline/song_plan_schema.json`、`pipeline/llm/testset_box30.json`、`pipeline/llm/testset_extra70.json`、`pipeline/llm/ng_words.json`、`pipeline/llm/blocklist_ngrams.json` は `add_local_file` で `/root/pipeline/...` に載せる。Lean の証明は手元の検査で使い、コンテナは読まない。

Mac では `scripts/mac_mlx_eval.sh`。
