# 学習パイプライン

実装の置き場と、いま動く範囲。原則は [design-principles.md](design-principles.md)、構成は [architecture.md](architecture.md)、費用は [training-plan.md](training-plan.md)。形式検査は [formal-verification.md](formal-verification.md)。評価は [evaluation.md](evaluation.md)。

## いま動くもの

段階 1 の入口は動く。

- `python3 -m pipeline download-stage1 --root data` は、取れる CC0 を商用側へ置き、台帳に URL、ライセンス、SHA-256、長さを書く。同じファイルがあれば取り直さない。
- `python3 -m pipeline train-stage1 --root data` は、台帳で段階 1 かつ商用かつ取得済みの音声だけを 16 ステップの格子にし、次のステップを当てる小さなモデルを学習する。
- `python3 -m pipeline smoke-stage1` は、自作の短いループで学習と再開を確かめる。
- `python3 -m pipeline download-lem-meta --root data` は、Lem の LICENSE と RIGHTS.md だけを取る。

FMA の HoliznaCC0 アルバム 5 曲は、直リンクで取れる。曲は CC0。ドラムだけのループではない。2027-01-01 に取り直した長さは、235.032、242.736、192.432、169.488、145.560 秒。合計 985.248 秒。同じ 5 曲で CPU 8 ステップ学習し、損失は 0.696 から 0.594。煙試験であり、段階 1 の合格測定ではない。

## Freesound

APIv2 は鍵が要る。鍵は環境変数 `FREESOUND_API_KEY` からだけ読む。リクエストには `Authorization: Token <key>` を付ける。鍵を URL、ログ、台帳に出さない。Modal では Secret 名 `freesound` の同じキーを読む。鍵が無いときは、下の 2 件を台帳に `blocked` と書き、学習には使わない。鍵があるときは、phonk、drift phonk、brazilian phonk、funk carioca、baile funk、montagem、cowbell loop、808 loop などを CC0 かつ長さ 1〜32 秒で検索する。重複を除き、商用の Freesound は最大 300 件。生成 AI の設定で拒む音は入れない。

鍵があるときは、各音のライセンスと `gen_ai_preference` を読む。台帳には id、username、license、`gen_ai_preference` を書く。

| 設定 | 扱い |
|---|---|
| `no-additional-preferences` | CC0 なら商用側へ入れる |
| `open-source-models` | 非商用側へ入れる。公開するモデルは独自の利用条件で、オープンソースではない（2027-01-01 の利用者の決定） |
| `noncommercial-open-source-models` | 非商用側へ入れる。商用の学習には使わない |
| `no-gen-ai` | 取らない |
| 設定が無い、または知らない値 | 取らない |

原音の WAV は OAuth2 が要る。コールバック URL はまだ登録していない。原音の取得はフラグの奥に置き、いまは取らない。API キーだけで取れるのは HQ プレビュー（mp3）である。プレビューは 44.1 kHz の WAV に直して置く。台帳には `quality: preview-hq-mp3` と書く。

検索と取得は、1 分 60 回の制限に合わせて待ち、429 と 5xx はやり直す。

次の 2 件は必ず試す。残りは上の検索で取る。

- https://freesound.org/people/uesdmy/sounds/884930/
- https://freesound.org/people/h3rb4/sounds/684852/

## 取れない段階 1 の音源

| 音源 | 理由 |
|---|---|
| Signature Sounds Trap Vault Drum Loops | CC0 の無料商品。商品 JSON に zip 名はあるが、公開の直リンクは 404 または 403。取得には無料の購入手続きが要る。手続きは自動化していない |

取れなかったものは台帳に `blocked` と理由を残す。

文書に無い配布元は足していない。Bauchamp の Loop Mania は FMA で CC0 のドラムループだが、Phonk でも Brazilian funk でもなく、[research/phonk-sources.md](research/phonk-sources.md) にも無い。

## 実装の状態

実装済みで、本番の測定はまだのもの。

- PDMX の商用の曲から、発音の位置だけを取る処理。書庫は非商用の場所にだけ置く。
- つくよみちゃんのレンダリング。自作の楽譜 400 本と、評価用の 60 文。
- 音響モデルとボコーダの学習、段階の評価、費用の台帳、再開。
- 曲プランの意図検査。`pipeline/features/song_plan.feature` を pytest-bdd で走らせる。CI は偽バックエンド。

未実装のもの。設計の方針としては残す。

- Lem の音声本体と話し声での学習。Lem は権利文書だけ取った。いまの段階 3 と 4 は、どちらもつくよみちゃんのレンダリングだけを学ぶ。
- 連続 F0 の入力、スタイル条件トークン、前段階のデータを混ぜる処理。
- 歌詞の途中のゲート、段階 5 の CLAP と FAD。
- MLX の推論と、曲プランの MLX バックエンド。

## つくよみちゃんのレンダリング

経路は Python。UST と oto.ini を読み、音源の WAV を librosa で音高と長さを変え、重ねてつなぐ。OpenUtau と .NET は使わない。librosa のずらしで足りたので、WORLD 用の依存は足していない。

権利がはっきりしない楽譜は拒否する。品質ゲートに落ちた WAV は学習に入れない。各バッチから約 10 本を人が聴く。この作業ではその聴取はしていない。

音源の zip は https://tyc.rei-yumesaki.net/files/voice/tyc-utau.zip にある。2027-01-01 に取得した大きさは 382,922,630 バイト。SHA-256 は `50dfc445c8fb65c441c56f47c038c54d48ce6aeacd5d0b783b854ed10c3701b3`。zip のファイル名は Shift_JIS。

再配布は、公式の配布が止まり連絡も半年取れない場合を除き、メール相談が要る。音源はリポジトリに入れない。実行時に取る。台帳には規約 URL と `redistribution: forbidden` を書く。公開するモデルの条件は [rights.md](rights.md)。

```bash
python3 -m pipeline download-tsukuyomi --root data
python3 -m pipeline render-tsukuyomi --root data --score-kind self-made
```

既定の楽譜は `pipeline/fixtures/tsukuyomi-smoke.ust`。4 小節、日本語、音高は 64 から 71。WAV と同じ場所に `.labels.json` を書く。2027-01-01 の測定では、pYIN の最大誤差は 60 cent、中央値は 25 cent。

## Modal での段階 1

トークンがある手元でだけ実行する。レビューの指摘がゼロになるまで起動しない。

```bash
modal run pipeline/modal_app.py --action prepare-stage1
modal run --detach pipeline/modal_app.py --action bench-a100
```

Freesound も取るときは、Modal の Secret `freesound` に `FREESOUND_API_KEY` を置く。手元で取るときだけ、環境変数に置く。

```bash
modal run pipeline/modal_app.py --action prepare-stage1
modal run pipeline/modal_app.py --action stage1-train --steps 20
```

煙試験だけなら次で足りる。

```bash
modal run pipeline/modal_app.py --action stage1-smoke
```

商用 Volume の名前は `phonkgenerate-commercial`。非商用 Volume の名前は `phonkgenerate-noncommercial`。段階 1 の商用学習は商用 Volume だけを使う。

非商用に限る Freesound の音と、PDMX の書庫は、非商用 Volume に置く。手元では `data-noncommercial/` になる。PDMX から商用側へ書くのは、商用の曲の発音の位置の格子（`commercial/stage2/pdmx-grids.npz`）だけである。書庫は展開せずに読む。`PDMX.csv` に矛盾、重複、ライセンス、MIDI の場所の列が無ければ止める。作曲者は `pipeline/pd_composers.py` の許可リストで通す。J-POP 候補の一覧は持たないので、題名やタグに日本語の文字か `pipeline/pdmx.py` の語がある曲は、すべて候補とみなす。取り直しでライセンスが商用でなくなった音は、商用側の原音から消す。

合格判定の歌詞は、`pipeline/eval_phrases.json` の自作 60 文である。学習の楽譜には入れない。つくよみちゃんで `commercial/eval-renders` にレンダリングし、50 文以上で CER を見る。

本学習の段階 1 は CPU で学習し、起動の前に Lean と既知解答の試験を通す。参照テンポは、Freesound の名前とタグの BPM を、長さが 4/4 の整数小節かで確かめたものだけ台帳の `ref_bpm` と `ref_beats` に書く。`ac_tempo` は取れたときだけ突き合わせる。FMA の曲は参照が無いので、学習だけに使う。自作ループは BPM と拍が分かっている。段階 1 の合格は、モデルが生成した音声で見る。Freesound の参照素材はテンポだけを見て、拍の位相は見ない。拍の F 値は、拍の格子が分かっている自作ループだけで見る。参照素材の確認は、判定器の校正であり、段階の合格ではない。パターンモデルが生成した格子を 100、120、140 BPM で音にし、どのテンポでも合格線を満たしたら合格にする。

学習は内側と外側に分ける。GPU の内側は、格子を読んで学習するだけにする。参照素材の校正と、拍の判定は CPU で一度行う。費用の台帳は、ステップ時間ではなく、GPU と CPU の全コンテナについて、呼び出し側が測った待ち時間と縮小待ちの秒で書く。台帳を書くのは外側の CPU だけで、遠隔呼び出しの前に制限時間いっぱいの費用を予約し、終わったら実際の秒に直す。各コンテナはメモリの上限を予約の 2 倍に置き、予約もその上限で見積もる。学習の進み具合は、本番が `train/progress.json`、乾式が `train-dry/progress.json` に分けて書く。重みとキャッシュも同じく分ける。拍検出の前に、音声を hop 512 の倍数まで無音で伸ばす。平滑窓がオンセット包絡より長いときも、末尾を伸ばす。1 件の失敗は報告にエラーとして残し、判定全体は止めない。

通しの実行は、データを揃えてからボコーダを学習し、そのあと段階 1〜5 を順に回す。歌声の判定にボコーダが要るためである。段階 4 は段階 3 と同じ重みと判定なので、先に評価し、通れば学習しない。ボコーダは、学習に使わない歌声のメル損失が 2 区間続けて 2% 以上下がらず、30,000 ステップ以上なら早期に止める。数値の合格で次の段階へ進み、公開の前に聴いて確かめて記録する。記録が無ければ公開しない。乾式は各段階 2 ステップで、データの用意、学習、評価、進行、85 ドル上限を確かめる。伴奏の段階 1、2、5 は CPU で学習し、歌唱の段階 3、4 とボコーダは GPU で学習する。本番は、合格した段階とボコーダの完了を `train/passed.json` に残し、再実行は続きから始める。外側は 22 時間で自分から区切る。そのあと同じコマンドをもう一度実行する。

本番の GPU の学習は、1 コンテナがおよそ 45 分の区間を回し、モデルとコンパイル済みのグラフを区間のあいだ保持する。評価は区間のあいだに CPU で行う。`TORCHINDUCTOR_CACHE_DIR` と `TRITON_CACHE_DIR` は Volume の `production/compile-cache` に置く。音響の入力は、音素数を少数の固定長へ揃え、フレーム数は乾式 32、本番 689 にする。ボコーダの区間とメルは先に Volume へ書き、区間長は 4096、8192、16384 の順に伸ばす。バッチは 16、学習は一から。チェックポイントは 2000 ステップごと。

GPU の比較は次で測る。

```bash
modal run --detach pipeline/modal_app.py --action bench-gpus
```

結果は Volume の `production/bench-gpus.json`。本番の GPU は、メモリに収まるもののうち、音響 50 万ステップとボコーダ 11 万ステップの合計が最も安いものを `production/gpu.json` に書く。いまの本番は H100。ファイルが無いときの既定は A100 40GB。5 つの GPU は並列に測る。各関数の制限は 1800 秒。計測のステップは 30 で止める。コンパイルキャッシュは GPU の計算能力ごとに Volume へ置く。報告には見積もり費用を書く。

```bash
modal run --detach pipeline/modal_app.py --action run-curriculum-dry
modal run --detach pipeline/modal_app.py --action run-curriculum
```

`run-curriculum` は、レビューの指摘がゼロになり、乾式が済み、オーナーが「開始」と言ってから実行する。進め方は [operations.md](operations.md)。

請求は、GPU の学習コンテナと CPU の用意・評価・外側のコンテナをすべて数える。外側は遠隔呼び出しの待ち時間を測るので、画像の取得と起動が入る。各関数の `scaledown_window` は下限の 2 秒で、その秒も台帳に足す。塊の前に Modal の請求報告を読み、台帳の合計に、報告が台帳を上回った分（下げない）を足して使う。次の塊の投影が 80 ドルに達したら始めない。上限そのものは 85 ドルのまま。乾式のあと、台帳と報告を `production/billing-reconcile.json` に並べる。報告は時間単位で、反映まで数分かかることがある。手元の `modal run --detach` が切れても読めるよう、外側の要約は Volume の `production/run-summary.json` に書く。

## 手元の段階 1

```bash
python3 -m pipeline download-stage1 --root data
python3 -m pipeline train-stage1 --root data --steps 8
```

`data/` は git に入れない。
