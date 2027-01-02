# 曲プラン教師への指示

この文書の「手順」より前は、教師モデルに渡す指示の本文。教師は DeepSeek V4.1 Flash で、重みのライセンスは MIT。

Claude、Gemini、Grok のモデルの出力は、LLM の学習データに使わない。各社の規約に触れる。コーディング用のエージェントに書かせるときは、モデルを DeepSeek V4.1 Flash に固定する。

入力は `plans.jsonl`。各行は `plan_id`、`plan`、`hint`。プランに仮の歌詞は入っていない。

## hint の使い方

`hint` は、その 1 件の書き方の指定。必ず従う。

- `scene`: 歌詞と依頼文の場面。歌詞は、この場所にある物と、この出来事の動きを言葉にする。`scene` の文をそのまま写さない。
- `casual`: `casual` の依頼の書き出し方。
- `voice`: `vague` と `detailed` の依頼の話し方。
- `detailed_start`: `detailed` の依頼を、何の話から始めるか。
- `hook`: サビ、フック、ドロップの繰り返しの置き方。

## 依頼文

各プランについて、自然な日本語の依頼を 2〜3 書く。種類は次のとおり。

- `casual`: くだけた言い方。短い。
- `vague`: あいまい。BPM やキーを全部は言わない。
- `detailed`: 詳しい。プランの BPM、キー、旋法、歌声の有無と矛盾しない。

依頼は、人がふだん打つ言い方にする。

- 調は「Cマイナー」「Aメジャー」の形で 1 回だけ言う。「キーはCマイナー、旋法はマイナー」のように重ねない。「調は D」「D の長調」の形は使わない。
- テンポを数で言うときは、「154BPM」「BPM154」「テンポ154」のように BPM かテンポを付ける。
- `detailed` を毎回同じ型にしない。「キーは〜、BPMは〜、歌声あり」の並びを続けず、項目ごとに語の順と言い回しを変える。テンポ、調、歌声、雰囲気、使いどころのうち、どこから話し始めるかも変える。

同じ形の依頼が並ぶと、モデルはその形しか読めなくなる。`vague` を毎回「〜みたいな、〜曲」にしない。`casual` を毎回「様式、テンポ。ひと言」にしない。`detailed` を毎回「調、BPM、歌声あり。〜で、〜して」の順にしない。BPM や調を書かない `detailed` があってもよい。`casual` はいつもくだけた言い方にする。

依頼文に書いた BPM は、プランの BPM と同じにする。書いていないなら、検査は BPM を見ない。

プランの `vocal` が偽なら、依頼のすべてに「インスト」か「ボーカルなし」を入れる。歌声ありのプランに、その言葉を入れない。男性ボーカルの依頼は書かない。出せる声はつくよみちゃんの女性声だけである。

## 歌詞

- すべて日本語。ラテン文字のアーティスト名、ブランド名、実在の固有名詞は入れない。
- プランの `sections` の名前をキーにし、そのセクションの行を配列で書く。
- 1 行のモーラは 4 以上 24 以下。小さい「ゃゅょ」は前のモーラに含め、単独では数えない。長音「ー」は 1 モーラ。漢字は 1 文字 1 モーラとして数える。
- 雰囲気はプランに合わせる。明るいプランに暗い歌詞だけを置かない。
- 歌詞はジャンルに合わせる。フォンクとドリフトは、短く、強く、暗く、フックを繰り返す。夜、速さ、緊張の像を使う。モンタージュとブラジルファンクは、掛け声のようにリズムを取り、短いフックを繰り返す。ローファイは穏やかで日常。明るい J-POP は前向きで、歌いやすいサビにする。日記のような平坦な散文は避ける。
- 暗いフォンクとドリフトの歌詞を、穏やかな日常だけにしない。ローファイに攻撃的な言葉を置かない。
- サビ、フック、ドロップでは、鍵になる一行か句を繰り返す。ローファイのサビも同じ。
- 繰り返しの置き方は `hint` の `hook` に従う。掛け声を「〜よ今」のような同じ形に揃えない。ただし、4 文字以上の同じ句を、別の 2 行以上に入れる。1 行の中だけの繰り返しや、3 文字以下の句だけの繰り返しにしない。
- モーラを足りさせるためだけの語を付けない。日本語として声に出して自然な行にする。
- 1 項目の中で、行のモーラに幅を持たせる。全部同じ長さにしない。
- 依頼か歌詞に、雰囲気の言葉を入れる。たとえば、明るい、暗い、激しい、静か、切ない、熱い、強い、踊る、跳ねる、揺れる。
- インストのプランは歌詞を空にする。セクションのキーは空の配列でよい。
- 既存の曲の歌詞、有名なフレーズ、他の項目からのコピーは禁止。
- 項目ごとに言い回しを変える。前のどれか 1 項目と同じ行が 4 行以上ある項目は取り込まない。
- 同じ依頼文を 2 度使わない。

## 出力の 1 行

```json
{"plan_id":"p20270102-00000","requests":[{"style":"casual","text":"..."},{"style":"vague","text":"..."},{"style":"detailed","text":"..."}],"lyrics":{"intro":["..."],"verse":["..."],"chorus":["..."],"outro":["..."]}}
```

`lyrics` のキーは、そのプランのセクション名と一致させる。欠けたセクションがある行は取り込まない。

## 手順

1. プランを書き出す。

```bash
python3 -m pipeline.llm.plans --export 4000 --out /tmp/llm-plans.jsonl --seed 20270102
```

2. 公式 API で生成する。手元で実行し、鍵は環境変数 `DEEPSEEK_API_KEY` からだけ読む。

始める前に 2 つ確かめる。

- [更新の記録](https://api-docs.deepseek.com/updates.md)と[料金表](https://api-docs.deepseek.com/quick_start/pricing.md)で、`deepseek-flash` が指す版。DeepSeek V4.1 Flash でなければ生成しない。版名を `--model-version` に渡す。料金が `generate.py` の値より高ければ、値を直してから使う。
- 曲プラン LLM の台帳。生成の直前に `modal volume get --force phonkgenerate-commercial production/llm-ledger.json /tmp/llm-ledger.json` で取り、`--llm-ledger` に渡す。台帳がまだ無いときだけ、代わりに `--no-llm-ledger` を付ける。

```bash
python3 -m pipeline.llm.generate --plans /tmp/llm-plans.jsonl --out /tmp/llm-teacher --llm-ledger /tmp/llm-ledger.json --model-version DeepSeek-V4.1-Flash-1214
```

`pipeline/llm/generate.py` は、この文書の「手順」より前を指示として渡し、プラン 5 件を 1 回で頼む。250 件ごとに JSONL を 1 つ書き、実行記録 `<ファイル名>.run.json` を隣に置く。途中で止まったら、同じコマンドで続きから作る。試作は `--limit 250` と、別の `--out` を使う。

費用はピーク料金で数える。生成費の通算は 6 ドルまでで、台帳の支出と合わせて 12 ドルを超える依頼は送らない。通算は `~/.phonkgenerate/teacher-spend.json` に残し、出力先を変えても引き継ぐ。このファイルは消さない。`llm-dry`、`llm-ingest` などの LLM の操作は、この記録を読んで生成費を台帳に足すので、生成した機械で実行する。

```json
{"model":"deepseek-flash","route":"deepseek-official-api","sha256":"<JSONL の sha256>","terms":{"checked_on":"2027-01-01","url":"https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html"},"version_at_check":"DeepSeek-V4.1-Flash-1214","response_models":["deepseek-flash"]}
```

公式 API は版を指定できず、`deepseek-flash` の名前で呼ぶ。この名前は公式 API の経路でだけ受け、生成の日に確かめた版名と、応答のモデル名も検査する。自前ホストの `route` は `modal-self-host` で、版名の入ったモデル名を書く。実行記録が無いか、sha256 が合わないファイルは取り込まない。教師の出力の中の自己申告は、出所の証拠にしない。

公式 API の代わりに、Grok Build でモデルの選択を DeepSeek V4.1 Flash に固定して書かせてもよい。API の鍵は要らない。この場合の決まりは次のとおり。

- モデルの選択を自動にしない。別のモデルに任せる下請けも使わない。
- この文書の「手順」より前を読ませ、`plans.jsonl` の順に 5 件ずつ書かせる。定型文を組み合わせるスクリプトで作らせない。
- ファイル名は `teacher-00000-250.jsonl` の形にする。書き終えたら、選んだモデル名を渡して実行記録を残す。

```bash
python3 -c 'import sys; from pathlib import Path; from pipeline.llm.ingest import write_grok_build_record; write_grok_build_record(Path(sys.argv[1]).expanduser(), sys.argv[2])' "<JSONL>" "<選んだモデル名>"
```

この経路の出所は、モデルを選んだ人の申告に頼る。生成の費用は Grok Build の料金で、LLM の台帳には入らない。

3. 取り込む。乾式で教師データを使うときは次。

```bash
modal run pipeline/modal_app.py --action llm-dry --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
modal run pipeline/modal_app.py --action llm-ingest --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
```
