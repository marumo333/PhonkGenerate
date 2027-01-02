# 曲プラン LLM

2027-01-02 の決定。日本語の依頼から、`pipeline/song_plan_schema.json` に合う曲プラン JSON を出す。作り方は LoRA。土台は A/B で選ぶ。本番の生成と学習は、費用の見積もりを示し、利用者の了承を得てから始める。

## コード名

スキーマのキーはシャープだけ（`A#`）。`Bb` と `B♭` は拒否する。生成器もシャープだけを出す。以前のスキーマはコード名を空でない文字列として通していた。箱の評価で `Bb` が問題になったので、スキーマ側を狭めた。`B♭` の依頼はキー `A#` になる。

箱の試験セットは BPM 70、80、90 を含む。スキーマの BPM 下限は 70 にした。スタイルには `brazilian-funk`、`lofi`、`drift-phonk` を足した。楽器には `piano` を足した。

## 構成と声

書き出すプランのセクションはスタイルで変える。モンタージュとブラジルファンクは、よく `intro`、`drop`、`verse`、`drop`、`outro`。フォンクは、よく `intro`、`hook`、`verse`、`hook`、`outro`。明るい J-POP は `intro`、`verse`、`pre-chorus`、`chorus`、`bridge`、`chorus`、`outro`。小節数と長さも変える。約 15% はインストで、歌詞は空、楽器に歌声を入れない。

出力の声はつくよみちゃんだけにする。依頼が男性ボーカルでも、プランの `vocal_style` は近い女性の声質へ寄せる。暗い系統は `female-dark`、それ以外は `female-bright`。箱の 15 番の期待も `female-bright` にする。男性の声は出さない、とここに書く。

書き出しのプランから仮の歌詞は外す。教師と学習の目標に、規則の仮歌詞を混ぜない。

## モデルとライセンス

| 役割 | モデル | ライセンス | 確認 |
|---|---|---|---|
| 教師 | DeepSeek V4.1 Flash。公式 API（`deepseek-flash`）か、モデルを固定した Grok Build で生成する | 重みは MIT。API の出力は規約 4.2 で学習に使える | 指示は [llm-teacher-brief.md](llm-teacher-brief.md)。公式 API の生成は `pipeline/llm/generate.py`、Grok Build の記録は `write_grok_build_record` |
| LoRA 候補 A | `llm-jp/llm-jp-3-980m-instruct3` | Apache 2.0 | モデルカード |
| LoRA 候補 B | `sbintuitions/sarashina2.2-0.5b-instruct-v0.1` | MIT | モデルカード |
| 基準 C | 980m をそのまま few-shot | Apache 2.0 | 学習しない |

PEFT は Hugging Face のライブラリで、ライセンスは Apache 2.0。出典は https://github.com/huggingface/peft/blob/main/LICENSE 。vLLM と outlines は使わない。端末の推論は Apple の MLX。

教師の出力を学習に使う。DeepSeek の重みは MIT。出所は、生成を呼び出した側が残す実行記録（モデル名、経路、JSONL の sha256）で確かめ、マニフェストに残す。公式 API と Grok Build の経路は、規約を確かめた日と URL を実行記録に書く。Claude、Gemini、Grok の出力は学習データに使わない。

## 費用

この作業の上限は 15 ドル。投影が 12 ドルに達したら次を始めない。音声の 85 ドル上限とは別。見積もりの計算は `pipeline/llm/estimate.py`。tokens/s は未測定の仮定。教師の生成を公式 API で行う場合、4000 件で、ピーク料金の約 4 ドルの見込み（未実測）。Grok Build で行う場合の料金は、LLM の台帳に入らない。生成は通算 6 ドルまでで、台帳の支出と合わせて 12 ドルを超える依頼は送らない。実際の支出は、次に LLM の操作をするときに台帳へ足し、12 ドルと 15 ドルの判定に入れる。自前ホストは H100 が 8 枚要り、1 時間約 34 ドルなので使わない。料金と必要な構成は 2027-01-01 に確かめた。

## 入口

```bash
modal run --detach pipeline/modal_app.py --action llm-dry
python3 -m pipeline.llm.plans --export 4000 --out /tmp/llm-plans.jsonl --seed 20270102
modal run pipeline/modal_app.py --action llm-dry --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
modal run pipeline/modal_app.py --action llm-ingest --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
modal run --detach pipeline/modal_app.py --action llm-gen
modal run --detach pipeline/modal_app.py --action llm-train-ab
modal run --detach pipeline/modal_app.py --action llm-eval
```

`llm-dry` は最初に、同じ像で候補 A/B のトークナイザを読み、日本語の一文を符号化する。`--teacher-dir` が無いときは 20 プラン、依頼 2 つずつの仮データ。`--teacher-dir` があるときは教師 JSONL を上げ、検査の通過と却下の件数と理由を出し、通過した対から小さな学習分割を作る。評価 100 件は学習に入れない。そのあと A と B に LoRA 10 ステップ、A、B、C の評価を GPU で 10 件ずつ。乾式の分割は `train-dry.jsonl` に書き、本番の `train.jsonl` は上書きしない。Hugging Face のモデルは、最初に使ったコミットに固定し、`/data/llm/revisions.json` に残す。請求は `/data/production/llm-ledger.json` に書く。遠隔呼び出しの前に制限時間いっぱいの費用を予約し、投影が 12 ドルに達するか 15 ドルを超えるなら始めない。`llm-gen`、`llm-ingest`、`llm-train-ab`、`llm-eval` も同じ台帳を通る。`llm-gen` はプランの書き出しで、LLM-jp の生成はしない。本番の学習は、利用者が開始するまで走らせない。

トークナイザは `use_fast=True` で読む。llm-jp は Hub の `tokenizer.json` を使う。Sarashina は `tokenizer.model` しか無いので、一度だけ速い `tokenizer.json` に変換して Volume に置く。`sentencepiece` は 0.2.2、`protobuf` は 6.33.5。0.2.3 は protobuf 7 の gencode で、Modal の実行時 protobuf 6 と合わない。

Modal の像は `add_local_python_source("pipeline")` で `.py` だけを載せる。実行時に読む `pipeline/song_plan_schema.json`、`pipeline/llm/testset_box30.json`、`pipeline/llm/testset_extra70.json`、`pipeline/llm/ng_words.json`、`pipeline/llm/blocklist_ngrams.json` は `add_local_file` で `/root/pipeline/...` に載せる。Lean の証明は手元の検査で使い、コンテナは読まない。

本番の学習は A と B を LoRA で 800 ステップ回す。同じプランの依頼は、学習と検証のどちらか一方に入れる。検証の損失が 4 回続けて下がらなければ止め、最良の重みを残す。C は学習せず、学習データの 3 対を例として前に置いて生成する。評価は 3 つとも、モデルが生成した JSON を採点する。Modal の評価は bf16 で、途中の確認に使う。

土台は、Mac で 4bit にした 3 候補を、学習に使っていない同じ 100 件で比べて決める。基準 C には、学習データの例を 3 つ渡す。入口は `scripts/mac_mlx_eval.sh` で、`pipeline/llm/mac_eval.py` が採点する。引数は手元のフォルダだけを受ける。基準 C は、Modal が固定したコミットを次で取ってから、そのフォルダを渡す。

```bash
modal volume get phonkgenerate-commercial llm/revisions.json /tmp/revisions.json
huggingface-cli download llm-jp/llm-jp-3-980m-instruct3 --revision <revisions.json のコミット> --local-dir /tmp/llm-jp-980m
```
