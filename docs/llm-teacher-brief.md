# 曲プラン教師への指示

この文書は、教師エージェントが従う指示の本文。教師は DeepSeek V4.1 Flash。Modal では動かさない。重みのライセンスは MIT。利用条件は Cursor ToS 2026-09-03 §1.5(v) で、Service と競合するモデルの学習に使わないこと。

入力は `plans.jsonl`。各行は `plan_id` と `plan`。出力は JSONL。1 ファイルあたりプラン 250 件。

## 依頼文

各プランについて、自然な日本語の依頼を 2〜3 書く。種類は次のとおり。

- `casual`: くだけた言い方。短い。
- `vague`: あいまい。BPM やキーを全部は言わない。
- `detailed`: 詳しい。プランの BPM、キー、旋法、歌声の有無と矛盾しない。

依頼文に書いた BPM は、プランの BPM と同じにする。書いていないなら、検査は BPM を見ない。

## 歌詞

- すべて日本語。ラテン文字のアーティスト名、ブランド名、実在の固有名詞は入れない。
- プランの `sections` の名前をキーにし、そのセクションの行を配列で書く。
- 1 行のモーラは 4 以上 24 以下。小さい「ゃゅょ」は前のモーラに含め、単独では数えない。長音「ー」は 1 モーラ。漢字は 1 文字 1 モーラとして数える。
- 雰囲気はプランに合わせる。明るいプランに暗い歌詞だけを置かない。
- 既存の曲の歌詞、有名なフレーズ、他の項目からのコピーは禁止。
- 項目ごとに言い回しを変える。

## 出力の 1 行

```json
{"plan_id":"p20270102-00000","requests":[{"style":"casual","text":"..."},{"style":"vague","text":"..."},{"style":"detailed","text":"..."}],"lyrics":{"intro":["..."],"verse":["..."],"chorus":["..."],"outro":["..."]},"teacher":{"model":"deepseek-v41-flash-1017 via Grok Build","weights_license":"MIT","terms":"Cursor ToS 2026-09-03 §1.5(v): no training of models competitive with the Service"}}
```

`lyrics` のキーは、そのプランのセクション名と一致させる。欠けたセクションがある行は取り込まない。

## 手順

1. プランを書き出す。

```bash
python3 -m pipeline.llm.plans --export 4000 --out /tmp/llm-plans.jsonl --seed 20270102
```

2. 250 件ずつ教師に渡し、出力 JSONL を 1 ディレクトリに置く。
3. 取り込む。乾式で教師データを使うときは次。

```bash
modal run pipeline/modal_app.py --action llm-dry --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
modal run pipeline/modal_app.py --action llm-ingest --plans /tmp/llm-plans.jsonl --teacher-dir /tmp/llm-teacher
```
