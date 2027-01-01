# 運用

進め方と、`main` への入れ方。原則の本文は [design-principles.md](design-principles.md)。

## 進め方

この節が、作業の進め方の正本である。

- コードを実行する前に、セキュリティとコードのレビューを、指摘がゼロになるまで回す。それまで Modal は動かさない。
- 順番は、レビュー、安い予行演習（`run-curriculum-dry` と `llm-dry`）、本番。
- 本番の音声学習（`run-curriculum`）は、オーナーが「開始」と言ってから始める。
- `llm-train-ab` は、事前の見積もりを示し、オーナーの了承を得てから始める。
- 費用の上限と、権利の線引きを変えるときも、オーナーの了承を得る。
- 実装とレビューは別の担当が行う。指摘は直すか、理由を書いて受け入れる。
- 段階 3〜4 は、数値の合格で次の段階へ進む。公開の前に人が聴いて確かめ、結果を記録する。記録が無ければ公開しない。

## `main` への入れ方

- `main` に push するのは、書き手 1 人（単一の merge-queue エージェント）だけ。
- `main` に直接 push する。プルリクエストは作らない。
- push の前に、必ず `./scripts/check.sh` を通す。
- 変更は小さな単位で入れる。
- コミットメッセージの 1 行目は、`feat:`、`fix:`、`docs:`、`test:`、`refactor:`、`ci:`、`chore:` のどれかで始める。本文は日本語で書く。`scripts/check_japanese.py` が、これから push するコミットを検査する。
- force push は禁止。ブランチ削除と force push の拒否は、リポジトリ設定の ruleset が行う。
- `main` の検査が落ちたら、すぐに直すか revert する。
- 検査は `./scripts/check.sh`。GitHub Actions は `main` への push と手動実行で同じ検査を走らせる。すべての Markdown、Python のコメントと docstring、これから push するコミットメッセージに、英語の散文が無いかも見る。ほかの言語のコメントとログの文言は自動では見ないので、レビューで確かめる。
- `./scripts/install-hooks.sh` を一度実行すると、push の前に検査が自動で走る。

## Modal での学習

学習の計画は [training-plan.md](training-plan.md)。

- ワークスペースは `marumo333-42766`。起動の前に、つながっている先がここかを確かめる。いまのコードは自動では確かめない。
- Modal の鍵は、環境変数 `MODAL_TOKEN_ID` と `MODAL_TOKEN_SECRET` からだけ読む。リポジトリ、ログ、台帳に書かない。
- 学習を走らせる前に、Modal の予算上限を設定する。
- 商用の Volume には、商用利用できるデータだけを上げる。つくよみちゃん UTAU のレンダリングに使うメロディも、権利がはっきりしたものに限る。
- 非商用のデータとチェックポイントは、別の Volume に置く。PDMX の J-POP 候補サブセットは非商用 Volume に置く。
- 他人のカバー動画は学習データとして上げない。
- 本番の GPU は H100。`bench-gpus` の結果から `production/gpu.json` に書いた値を読む。比較の対象は A100 40GB、A100 80GB、H100、L40S、A10。費用は [training-plan.md](training-plan.md) の「現行の決定」。
- 本学習の合計費用は 85 ドルで止める。途中の重みは Volume にチェックポイントとして残す。塊の前は、台帳の合計に「Modal の請求が台帳を上回った分」を足して見て、投影が 80 ドルに達したら次を始めない。この差額は下げず、音声の枠に足す。曲プラン LLM の枠には、LLM の実行中に増えた分だけを足す。課金する外側（`run-curriculum`、`audio_job`、`bench-gpus`、`llm_job`、`llm-dry`）は、音声と曲プラン LLM を合わせて同時に 1 つだけ動かす。別の外側の予約が生きている間は、次の予約を断る。
- 曲プラン LLM は音声と別の台帳で、合計 15 ドルで止め、投影が 12 ドルに達したら次を始めない。詳細は [song-plan-llm.md](song-plan-llm.md)。
- つくよみちゃんだけで学習したモデルを評価するまで、微調整は始めない。可否は研究ログに残す。
- consistency distillation は、M4 Air の遅延を測り、評価するまで始めない。費用は 85 ドル以内。可否は研究ログに残す。
- 段階 1 の手元手順と Modal の入口は [training-pipeline.md](training-pipeline.md)。
- Freesound を取るときは、鍵を環境変数 `FREESOUND_API_KEY` からだけ読む。Modal では Secret `freesound` を使う。鍵はリポジトリに書かない。
- 教師データを作るときは、DeepSeek の鍵を手元の環境変数 `DEEPSEEK_API_KEY` からだけ読む。Modal には置かない。リポジトリ、ログ、実行記録に書かない。
- 形式検査は [formal-verification.md](formal-verification.md)。`lake` があるとき `scripts/check.sh` が走らせる。
- 実行環境は Python 3.13。CI、Modal、手元で同じにする。
- 依存の版は `requirements.txt` に `==` で固定する。直接の依存も、librosa が引く numba、scikit-learn、soundfile、soxr なども対象。pytest-bdd 9.0.1 と gherkin-official、その依存も対象。
- CI は `requirements.lock` を `--require-hashes --no-deps` で入れたあと、`torch==2.16.0` の CPU 版を入れて `pip check` を走らせる。`requirements.txt` を変えたら、次で `requirements.lock` を作り直す。
  `uv pip compile requirements.txt --generate-hashes --no-deps --python-version 3.13 --universal -o requirements.lock`
- CI は `scripts/pip_audit.sh`（pip-audit）と CodeQL（Python）も走らせる。
- pip-audit で受け入れている指摘は、`transformers` 4.57.6 の 7 件だけである。修正版は 5 系で、曲プラン LLM のトークナイザと読み込みを Modal で確かめ直す必要がある。ここで読むモデルは名指しの公開元のものに限り、`Trainer`、`trust_remote_code`、`custom_generate`、`transformers serve` は使わない。5 系への移行は、曲プラン LLM の予行演習とまとめて行う。
- Modal の像は、`requirements-torch.lock`（torch 2.16.0 と CUDA の依存）を入れたあと、同じ `requirements.lock` を入れる。どちらも `--require-hashes --no-deps`。torch の lock は、`torch==2.16.0` の 1 行を書いた `torch.in` から次で作り直す。
  `uv pip compile torch.in --constraint requirements.txt --generate-hashes --universal --python-version 3.13 -o requirements-torch.lock`
- pip-audit は `requirements-audit.lock` から入れる。`pip-audit==2.10.1` の 1 行を書いた `audit.in` から、同じ引数で作り直す。
- CI の torch の CPU 版だけは、ハッシュを照合しない。配布元は PyTorch の index で、その CI のジョブは鍵を持たず、権限は読み取りだけなので受け入れる。
- 手元では次で入れる。

```bash
python3.13 -m pip install --require-hashes --no-deps -r requirements-torch.lock
python3.13 -m pip install --require-hashes --no-deps -r requirements.lock
```

- 評価の既知解答試験は、この固定版が無いと `scripts/check.sh` が失敗する。
- 曲プランの意図検査は `python3 -m pytest pipeline/tests/test_song_plan_bdd.py`。CI は偽バックエンドを使う。
- 端末は MacBook Air（Apple M4、10コア CPU、ユニファイドメモリ 16GB）。GPU コア数は 8 か 10 か未確認。ファンレス。16GB の制限は推論にだけ掛かる。学習と微調整は Modal で行う。
- 公開するモデルは Hugging Face に置く。商用利用は可。学習に使う音源は、商用利用と、その音源で学習したモデルの配布の両方を許すものに限る。
- 公開するモデルは、つくよみちゃんの声を出す。ライセンス欄は `other`。モデルカードの先頭に、公式のクレジット任意テンプレートを置く。こちらによるつくよみちゃんのクレジットは必須。曲を作る利用者のクレジットは任意。声の出典は、実際に使ったつくよみちゃん UTAU 音源だけを書く。伴奏に使う PDMX（CC BY 4.0）の出典も載せる。名前に、ちゃん無しの「つくよみ」は入れない。製品名とモデル名は `PhonkGenerate-JP`。詳細は [rights.md](rights.md)。事前相談はしない。
- 各カリキュラム段階は、その段階の合格線を満たすまで学習して止める。全体の費用は 85 ドルで止める。この上限は 2027-01-01 16:27 JST に確定した。
