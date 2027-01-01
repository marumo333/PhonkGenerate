# 構成

決まっていることと、まだ決めていないことを分ける。推測で穴を埋めない。原則は [design-principles.md](design-principles.md)、測り方は [project-goals.md](project-goals.md)、実験は [empirical-research.md](empirical-research.md)。

## リポジトリの現状

現行の `main` には、楽譜（JSON）を検査して WAV にするツールが入っている。

```
楽譜 (JSON) → 検査 → .track → smallBANG → WAV
                 ↑
        声の録音（macOS の say、または利用者が置いた WAV）
```

- 実装の説明は [README.md](../README.md) の使い方と、既存の [design.md](../design.md)。
- 現行ツールの声は話し声で、メロディは歌えない。
- 自前の音楽生成モデルの重みは、まだ無い。
- 現行ツールを残すか、置き換えるか、併記するかは **未決定**。

GitHub の説明は「日本語の歌詞でPhonk musicを作れるOSS」。以降の節は、自前の音楽モデル側の構成である。

## 目標とする生成

音楽の知識がない利用者が自然言語のプロンプトを書くと、明るいモンタージェム調で、日本語の女性ボーカルが入った曲を出す。利用者は音高も BPM も指定しない。日本語は必須で、英語の歌は目標にしない。

参照曲は DJ RIO FUNK「Montagem Natsu」（2026、136 BPM、調はホ短調の可能性）。ジャンルの特徴だけを参照し、メロディ、歌詞、音声は使わない。

スタイルは 2 つ持つ。

- 既定: 明るい J-POP 調のモンタージェム。ギターのストローク、ドラムキット、ベース、途切れない女性ボーカル。
- 別条件: Phonk（モンタージェム／暗い Memphis-drift）。スタイル条件トークンで分ける。

スタイル条件トークンは未実装。いまのパターンモデルは、スタイルの入力を持たない。

Phonk 条件の要素は必須とする。

- 歪んだ 808
- Memphis 系のカウベル
- drift phonk
- lo-fi のテープ質感

## 決まっている流れ

```
自然言語
  → 小さな日本語 LLM（0.5〜1B 級、4-bit、およそ 1GB 以内）
  → 曲プラン JSON（BPM、キー、セクション、コード、歌詞、ボーカルスタイル）
  → (a) 記号のパターン／メロディ生成（MIDI）
        → サンプル／DSP レンダラ（808、カウベル、ドラム、ギター）
  → (b) 歌唱の音響モデル（楽譜 + 歌詞 → メル）
        → ボコーダ（量子化しない）
  → ミックス
```

補足。

- 利用者は音高も BPM も書かない。それらは曲プラン JSON が持つ。
- 音高は 12 平均律に揃えた MIDI ノート番号として明示的に学習する。声の段階では、12 平均律からのずれを連続 F0 としても持つ。連続 F0 は未実装で、いまの入力は MIDI の音高だけ。
- 書記素から音素への変換は、曲プランの歌詞に対して行う。pyopenjtalk / OpenJTalk などを候補とする。どれを使うかは **未決定**。
- 利用者が歌詞の読みとアクセントを直せる辞書上書きを持つ。
- ドラム、808、カウベルの音色はモデルに学習させない。サンプル／DSP レンダラが鳴らす。出典は [research/samples.md](research/samples.md)。
- 伴奏と歌声は別経路である。伴奏を歌声と同じモデルで出す案は採らない。
- 他モデルの MoE エキスパートは、構造が一致し再学習しない限り差し込めない。MoE は優先しない。
- 「少し速く」のような修正は、保存した曲プランを直してから作り直す。

パターンモデルの種類は **未決定**。曲プラン用 LLM は 3 つの候補を比べている。詳細は [song-plan-llm.md](song-plan-llm.md)。歌唱の音響モデルは拡散型（DiffSinger 型）。2027-01-01 16:51 JST に確定。推論は同日 16:53 JST に浅い拡散と確定。歌唱のメルとボコーダは 44.1 kHz、128 ビン、hop 512。商用系統のボコーダは BigVGAN-base 44.1 kHz 改変（MIT）を一から学習する。詳細は [training-plan.md](training-plan.md)。

## 学習

伴奏のパターンモデルと歌唱モデルは別モデルである。調査結果は [research/datasets.md](research/datasets.md) と [research/pdmx-jpop.md](research/pdmx-jpop.md)。2027-01-01 15:13 JST に、カリキュラムの順を次のとおり差し替えた。段階 1、2、5 は主に伴奏のパターンモデルを学習する。段階 3〜4 は歌唱モデルを学習する。

次の一覧は設計の方針である。いまの実装との差は、一覧のあとに書く。

既定のスタイルは、明るい J-POP 寄りのモンタージェムとする。参照は Montagem Natsu のジャンル特徴だけにする。暗い Phonk（モンタージェム／暗い Memphis-drift）はスタイル条件トークンとして残す。

1. **ループの骨格**: CC0 の Phonk ドラムループと Brazilian funk ループを最初の骨格にする。出典は FMA の HoliznaCC0「phonk」アルバム（CC0）、Signature Sounds Trap Vault Drum Loops（CC0）、Freesound の Brazilian Funk Drum Loop と Dark cowbell melody loop（CC0。学習前に投稿者の生成 AI 設定を確認する）。詳細は [research/samples.md](research/samples.md)。
2. **譜割りと J-POP 調の型**: PDMX の商用利用できる曲のリズムと、テンポを変えて作る自作の J-POP 調ループで、伴奏のパターンを学ぶ。PDMX から商用側に入れるのは、`license_conflict` がなく、重複を除き、パブリックドメイン表示か CC0 で、作曲者の著作権切れを確かめられ、J-POP 候補でない曲の、発音の位置だけである。条件は [rights.md](rights.md)。音の高さ、曲名、元のファイルは入れない。PDMX の J-POP 候補サブセットは、非商用の実験だけに使う。
3. **声の基礎**: Lem と話し声を使う。MIDI ノートに加え、ビブラートやしゃくりを残すため、12 平均律からのずれを連続 F0 として持たせる。
4. **歌詞とメロディの対応**: 商用利用できる楽譜を、つくよみちゃん UTAU 音源でレンダリングし、歌詞とメロディが揃った日本語歌声を作る。音源は https://tyc.rei-yumesaki.net/material/utau/ 。音源も、公式の歌 UST／カラオケも商用利用できる。使うメロディは、自作の楽譜と公式のつくよみちゃん UST に限る。いまの学習は、音源にある仮名を網羅するように、プログラムで作った自作の楽譜を使う。他人のカバー動画は学習データにしない。トレードオフとして、モデルは UTAU のやや機械的な音色を拾う。これはボーカロイド系 Phonk の方向に合う。非商用の実験なら、きりたん、おふとんP、GTSinger 日本語版、No.7 の音声、RWC、PDMX の J-POP 候補を追加できる。その場合は別モデルとして分ける。
5. **自作伴奏**: 自作の Phonk 伴奏を足す。明るい J-POP 寄りのモンタージェム伴奏（ギターのストローク、ドラム、ベース）も含める。スタイル条件トークンで分ける。MIDI、ステム、BPM、キーも一緒に保存する。ドラム、808、カウベルはサンプル／DSP で鳴らし、音色そのものは学習させない。権利を持つ自作曲、または学習利用を明示的に許可された音源を使う。

いまの実装との差は次のとおり。

- 段階 3 の Lem と話し声は未実装。段階 3 と 4 は、どちらもつくよみちゃんのレンダリングだけを学ぶ。Lem を使うときは、CC BY 4.0 の出典を [rights.md](rights.md) に足す。
- 連続 F0 の入力は未実装。
- スタイル条件トークンは未実装。
- 前段階のデータを混ぜる処理は未実装。段階 1、2、5 の重みは、段階ごとに最初から学ぶ。
- 段階 1 の前に、ボコーダを学習する。歌声の判定にボコーダが要るためである。

方針では、各段階で前段階のデータを一定割合混ぜ、忘却を抑える。評価用の曲は最初に分けておく。混ぜる割合は **TBD**。各段階のステップ数は固定しない。その段階の合格線を満たしたら止め、次の段階へ進む。全体は 85 ドルで止める。生成時に、曲プラン JSON へメロディ、伴奏、女性歌声を合わせる。

微調整の判断ゲートは次のとおり。詳細は [training-plan.md](training-plan.md)。

1. つくよみちゃん UTAU のレンダリングだけで学習する。
2. 出力を聴いて評価する。
3. 自作の J-POP 調楽譜での微調整と、つくよみちゃんを土台にしたその先の声・ボコーダの微調整について、するかどうかを決める。
4. 決定を [empirical-research.md](empirical-research.md) に残す。

このゲートはまだ通していない。

データが少ない間は、全体の重みを更新するより、低い学習率または追加アダプタで進め、前段階のデータを一部混ぜて忘却を抑える。

データセットごとのライセンスを記録する。非商用データを混ぜた実験モデルと、公開・商用候補のモデルは分ける。非商用の実験系統の重みを、商用候補の初期値にしない。PJS は CC BY-SA 4.0 なので、データとして再配布する場合はその条件を守る。学習済みモデルへの CC BY-SA の適用範囲は、調査でも明確とは限らない、とされている。

学習に使うのは、ライセンスがはっきりしたデータセットと自作音声だけ。参照曲の解析用音声は学習に入れない。

公開するモデルは、つくよみちゃんの声を出す。製品名とモデル名は `PhonkGenerate-JP`。Hugging Face のライセンス欄は `other`。モデルカード先頭に、公式のクレジット任意テンプレートを置く。こちらによるつくよみちゃんのクレジットは必須。曲を作る利用者のクレジットは任意。利用者は、出力が AI で生成されたことを偽ってはならない。成人向け表現はゾーニングすれば使える。詳細は [rights.md](rights.md)。

学習は Modal 上の PyTorch で行う。本番の GPU は H100。計画、料金、見積もりは [training-plan.md](training-plan.md)。調査の「Mac」欄は保存と短い前処理の見積もりで、実機測定ではない。手元での学習と微調整は対象外。学習、ボコーダの一からの学習、判断ゲート後の声の微調整は、すべて Modal で行う。以前の「A100 よりおよそ 3〜10 倍遅い」は M5 の数字に基づく見積もりで、M4 Air では測り直す。Mac は推論と、MLX 変換の確認に使う。

いまの方針は、自前の小さな日本語特化モデル（歌唱データを時間単位で使う規模）と、J-POP 調および Phonk のカリキュラム。ACE-Step 規模で一から学習する案は、資源の面で実行できないとして外している。LoRA による微調整（曲 10〜100、GPU 16GB 以上）は予備および基準として残す。

学習は Modal の PyTorch で行う。重みは safetensors で書き出し、同じ構造を MLX で実装し直して載せる。推論は MLX。段階 3〜4 の歌唱モデルも、この前提で進める。段階 1 の入口は [training-pipeline.md](training-pipeline.md)。パターンモデルの最終的な種類は **未決定**。段階 1 の煙試験は、格子の次ステップを当てる小さなモデルで行った。本学習の対象は、77,450,114 パラメータの浅い拡散の音響モデルと、BigVGAN-base 44.1 kHz 改変の一からの学習である。設計の不変条件は [formal-verification.md](formal-verification.md) の Lean で確かめる。

音響モデルは拡散型（DiffSinger 型）。2027-01-01 16:51 JST に確定。回帰（FastSpeech2 型）は、メルが平滑になりやすいので、音響モデル本体としては採らない。2027-01-01 16:53 JST に、推論は DiffSinger の浅い拡散にする、と確定した。補助の FastSpeech2 型デコーダが下書きのメルを出し、拡散デコーダは浅いステップ k から数ステップだけ雑音を除く。2027-01-01 22:46 JST に、学習の順を DiffSinger の論文どおりにした。先に補助デコーダだけを、損失が平坦になるかステップ予算まで学習する。そのあと補助デコーダを凍結し、凍結した下書きを条件に拡散デコーダだけを学習する。段階 3〜4 の台帳は、相ごとのステップとチェックポイントを持つ。拡散は下書きが終わるまで始めない。k とステップ数の実装の既定は [training-plan.md](training-plan.md) の「現行の決定」。実装のあとで M4 Air の遅延を測る。遅すぎる場合の控えは、CoMoSpeech 型の consistency distillation による 1 ステップのサンプリング。費用は 85 ドル以内。するかどうかは、評価のあとのゲートで決める。学習の最適化手法は、実装の既定が AdamW。量子化の段階は下の推論の節。推論は MacBook Air（Apple M4、10コア CPU、ユニファイドメモリ 16GB）で動く前提で、大きさと演算を最初から決める。GPU コア数は 8 か 10 か未確認。ファンが無いので、続く推論は熱で遅くなり得る。

## 推論

- 必須環境: MacBook Air、Apple M4、10コア CPU、ユニファイドメモリ 16GB。GPU コア数は 8 または 10 で、未確認。ファンレス。
- 本線のエンジン: Apple の MLX。2027-01-01 に決定。記録は [empirical-research.md](empirical-research.md)。
- C++（ggml / audio.cpp 系）は後の最適化段階。入口条件は下の節。
- エンジンの実装は、重みができてから始める。
- 生成は一度に 1 本。複数の利用者が来たら待ち行列に入れる。本当の同時実行は、サーバ／クラウドへ移してから行う。

MLX はユニファイドメモリ上の配列を、演算ごとに CPU か GPU で実行する。配列を装置間でコピーする前提ではない。出典: [Unified Memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)。

### 16GB に収める最小構成

下の配置と予算は目標であり、測定値ではない。部品ごとのパラメータ数は **TBD**。

| 部品 | 実行場所 | メモリ予算（目標、未測定） | 精度の目標 |
|---|---|---|---|
| macOS とアプリ | OS | およそ 6GB | 対象外 |
| G2P 前端と辞書上書き | CPU。ニューラル重みは持たない想定。実装は未決定 | 辞書と規則。ニューラルにする場合の大きさは TBD | 対象外 |
| 曲プラン用の日本語 LLM | MLX | およそ 1GB 以内（0.5〜1B 級、4-bit） | 4-bit を目標。品質ゲートは [project-goals.md](project-goals.md) |
| パターン／メロディ生成 | MLX | 0.5GB 以下 | 音響モデルと同じ段階計画。個別の例外は TBD |
| 音響モデル | MLX | およそ 0.5〜1GB | まず fp16。そのあと 8-bit を確かめる |
| ボコーダ | MLX | およそ 0.2GB | 量子化しない。fp16 または bf16 を保つ |
| 作業メモリ | MLX | 1〜2GB。チャンク生成と `mx.set_cache_limit` | 対象外 |
| 余り | — | およそ 4GB | 対象外 |
| サンプル／DSP レンダラ | CPU 想定。実装は未決定 | TBD | 対象外 |

同時に載せる組み合わせは、計測するまで **TBD**。ピークを下げるため、使わない部品は外してから次を載せる。予算の合計が 16GB に収まるかは、測定するまで確定しない。この内訳は推論のための目標であり、変えていない。生成は一度に 1 本。学習と微調整は Modal で行い、この 16GB の制限は推論にだけ掛かる。

重みの大きさは、測定ではなく次の計算で見る。MLX の `float16` と `bfloat16` は 1 要素 2 バイト、`float32` は 4 バイト（[Data Types](https://ml-explore.github.io/mlx/build/html/python/data_types.html)）。

- 参照精度の重みバイト数 ≈ パラメータ数 × 2
- 量子化した重みは、パックした整数に加え、`mlx.core.quantize` が返す scales と、affine なら biases を持つ。合計バイト数の式の係数は、実装後に数える。今は TBD

16GB のうち macOS に残す余裕の合格線は **TBD**。上表の余りおよそ 4GB は目標であり、測定値ではない。ピークメモリの合格線も TBD。上限として、推論中の使用量が 16GB を超えないことだけが決まっている。

### 遅延の目標（未測定）

| 区間 | 目標 |
|---|---|
| プロンプトから曲プラン | 3 秒未満 |
| パターン生成 | 2 秒未満 |
| 先頭 15 秒が聴けるまで | およそ 10 秒 |
| 90 秒の曲全体 | 60 秒未満 |

### セッション記憶

セッションの記憶は、GPU メモリではなくディスク上の SQLite に置く。

- 利用者ごとの好み
- 会話の要約
- 生成した曲ごと: プロンプト、曲プラン JSON、seed、音声のパス

「少し速く」のような修正は、保存したプランを直してから再生成する。SQLite のスキーマ細部は **TBD**。

### 量子化の段階

参照は fp16 または bf16。どちらを参照にするかは、最初の測定の前に決める。**TBD**。音響モデルの目標は、まず fp16、そのあと 8-bit を確かめること。

そのあと、部品ごとに次の順で下げる。ボコーダは下げない。

1. 8-bit
2. 4-bit

当面の方式は `affine`。`mlx.core.quantize` の affine は bits 1, 2, 3, 4, 5, 6, 8 と group size 32, 64, 128 に対応し、未指定時の既定は bits 4、group size 64。`mlx.nn.quantize` は `to_quantized()` を持つ層を置き換え、既定では `Linear` と `Embedding` が対象。`class_predicate` で層を選べる。出典: [mlx.core.quantize](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)、[mlx.nn.quantize](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html)。

このプロジェクトの group size は、最初の量子化の前に 32 / 64 / 128 から決める。**TBD**。`mxfp8`、`mxfp4`、`nvfp4` を使うかは **TBD**。ボコーダは、目標指標を落とさないと測れるまで高い精度のまま残す。曲プラン用 LLM は 4-bit を目標とする。

各段階の入口は、直前の段階と比べて [project-goals.md](project-goals.md) の日本語の発音誤り率、セントずれ、声の同一性が落ちないこと。数値の許容幅は TBD。落ちたらその段階は採用しない。

### メモリの扱い

- 部品は順に載せ、終わったら外す。
- 生成は一度に 1 本。
- MLX は遅延評価である。計算は `eval()` まで走らない。部品の読み込み後、チャンクの出力後、学習なら反復の区切りで `mx.eval` する。出典: [Lazy Evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)。
- キャッシュ上限は `mx.set_cache_limit`。0 でキャッシュを止める。メモリ上限の目安は `mx.set_memory_limit`。解放は `mx.clear_cache`。ピークは `mx.reset_peak_memory` のあと `mx.get_peak_memory`。出典: [Memory Management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html)。設定するバイト数は TBD。作業メモリ 1〜2GB は目標であり、この設定値そのものではない。
- 長い曲はチャンクに分けて生成する。チャンク長は TBD。
- ピークメモリは Mac 上のベンチで測る。GitHub Actions の Linux 検査では Mac のピークは測れない。
- セッション記憶は SQLite に置き、GPU メモリには置かない。

### C++ は後の最適化

C++（ggml / audio.cpp 系）には、次を両方満たしてから入る。

1. MLX 版が [project-goals.md](project-goals.md) の目標を満たす。
2. 計測で、MLX 版にボトルネックがあると分かる。

満たすまでは、C++ エンジンを本線にしない。

## 評価

定義する指標は次のとおり。数値の合格線は、決まっていないものを TBD とする。詳細は [project-goals.md](project-goals.md)。

- 自然言語だけで曲が出せること
- 日本語の発音誤り率（音声認識を使う方法など）
- 目標 MIDI からの音高ずれ（セント）
- 声の同一性
- 明るいモンタージェムらしさ（人が聴く。分類器は TBD）
- Phonk らしさ（Phonk 条件のとき人が聴く。分類器は TBD）
- プロンプトとの一致
- Mac での推論時間とピークメモリ

評価項目として、日本語の発音、12 平均律からの音程のずれ、女性声の一貫性、メロディの明るさ、プロンプトとの一致を置く。使う道具は [evaluation.md](evaluation.md)。形式検査は Lean 4 に限り、手続きの正しさだけを見る。曲プランの意図は Gherkin と pytest-bdd で見る。音声の正しさは既知解答の試験で見る。数値の合格で次の段階へ進む。公開の前に聴いて確かめ、記録する。記録が無ければ公開しない。

曲プラン JSON の必須項目は、BPM、キー、旋法、スタイル、セクション、コード、歌詞、歌詞の言語、歌声の有無、ボーカルスタイル、長さ、楽器。スタイルの値は `montagem`、`bright-jpop`、`dark-phonk`、`brazilian-funk`、`lofi`、`drift-phonk`。形はスキーマ拘束の復号が保証する。スキーマは `pipeline/song_plan_schema.json`。

## 未決定の一覧

| 項目 | 状態 |
|---|---|
| 現行の楽譜ツールと自前モデルの関係 | 未決定 |
| カリキュラムの段階 | 2027-01-01 15:13 JST の 5 段階を採用。段階 1、2、5 は伴奏パターン、段階 3〜4 は歌唱。各段階の合格線は [training-plan.md](training-plan.md)。前段階データを混ぜる割合は TBD |
| 使うデータセット、ライセンス、商用条件、規模 | [research/datasets.md](research/datasets.md) に記録。unverified および未確認の項目は未確認のまま |
| 公開モデルの権利条件 | つくよみちゃんの声を出す。ライセンス欄は `other`。公式のクレジット任意テンプレートを使う。モデルカード先頭のクレジットは必須。利用者のクレジットは任意。AI 生成であることの偽称は禁止。本文は [rights.md](rights.md)。製品名とモデル名は `PhonkGenerate-JP`。GitHub は `marumo333/PhonkGenerate-JP`。改名は利用者が行った。Hugging Face の ID は `marumo333/PhonkGenerate-JP`  |
| 評価用に先に分ける曲の一覧 | 未決定 |
| 自作 Phonk 伴奏、および明るい J-POP／モンタージェム伴奏の曲数と作り方の細部 | 未決定 |
| 仕上げ用の女性歌手録音 | 依頼しない。2027-01-01 16:12 JST に利用者が決めた |
| つくよみちゃんレンダリングの曲数と手順の細部 | レンダリング経路は Python。曲数は未決定 |
| 微調整の可否 | つくよみちゃんのみのモデルを評価してから決める。未実施 |
| consistency distillation の可否 | M4 Air の遅延を測り、評価してから決める。費用は 85 ドル以内。未実施 |
| 音響モデルのステップ数 | 段階ごとに固定しない。その段階の合格線で止め、全体は 85 ドルで止める。音高の線は確定。リズムとテンポの線は確定。歌詞の CER は確定 |
| 本学習の費用上限 | 85 ドル。2027-01-01 16:27 JST に確定。超えたら止め、チェックポイントを Volume に残す |
| 書記素→音素の実装 | 未決定（候補: pyopenjtalk / OpenJTalk） |
| 辞書上書きのファイル形式 | 未決定 |
| 曲プラン用 LLM の具体名 | LLM-jp-3-980M + LoRA、Sarashina2.2-0.5B + LoRA、LLM-jp-3-980M そのまま、の 3 つを比較中。[song-plan-llm.md](song-plan-llm.md) |
| 曲プラン JSON のスキーマ細部 | 必須項目は決めた。BPM、キー、旋法、スタイル、セクション、コード、歌詞、歌詞の言語、歌声の有無、ボーカルスタイル、長さ、楽器。細部のスキーマは `pipeline/song_plan_schema.json` |
| 曲プランの意図検査 | pytest-bdd 9.0.1。CI は偽バックエンド。MLX バックエンドは TODO |
| 音響モデルの種類と大きさ | 2027-01-01 16:51 JST に確定。拡散型（DiffSinger 型）。実装は 77,450,114 パラメータ（決定のときの代わりのモデルは 49,688,706）。回帰は不採用。同日 16:53 JST に浅い拡散を確定。k とステップ数は実装の既定だけがある。consistency distillation は、M4 Air の遅延が遅すぎると測れたあとのゲート。メモリ目標はおよそ 0.5〜1GB |
| パターンモデルの種類 | 未決定（メモリ目標は 0.5GB 以下） |
| ボコーダの種類 | 2027-01-01 16:38 JST に確定。BigVGAN-base 44.1 kHz 改変（MIT）。44.1 kHz、128 ビン、hop 512。実装の生成器は 14,158,274 パラメータ（決定のときの代わりのモデルは 13,907,826）。公式重みは使わず一から学習する。最大 110,000 ステップ。量子化しない。OpenVPI の NSF-HiFiGAN は非商用のため商用系統では使わない |
| サンプル／DSP レンダラの実装 | 未決定。出典は [research/samples.md](research/samples.md) |
| 歌詞エンコーダ用 LLM を別に使うか | 未決定。曲プラン用 LLM を使うことは決定 |
| 量子化 | 段階は決定。参照を fp16 にするか bf16 にするか、group size、部品ごとの適用は TBD。音響は fp16 のあと 8-bit を確かめる。ボコーダは量子化しない。LLM は 4-bit が目標 |
| 推論エンジン | MLX が本線。C++ は後の最適化 |
| 部品ごとのパラメータ予算 | TBD。メモリ予算の目標は上表（未測定） |
| macOS に残すメモリ余裕 | TBD。目標の余りはおよそ 4GB（未測定） |
| 同時実行 | 手元では 1 本ずつ。サーバ／クラウドへ移す条件の細部は TBD |
| SQLite のスキーマ | TBD |
| クラウド学習の重みを MLX へ移す手順 | safetensors を書き出し、同じ構造を MLX で実装して載せる。数値一致の許容は TBD。詳細は [training-plan.md](training-plan.md) |
| 学習のクラウドと GPU | Modal、PyTorch、本番は H100（`production/gpu.json`）。見込みは約 34 ドル |
| Modal の予算上限と Volume 名 | 85 ドルで止め、投影 80 ドルで次を始めない。実行前に Modal の予算上限を設定する。Volume は `phonkgenerate-commercial` と `phonkgenerate-noncommercial` |
| 生成のチャンク長 | TBD |
| 各指標の数値合格線 | 音高は確定。リズムとテンポは確定。歌詞の CER は確定。ほかは TBD |
| 遅延目標の測定 | 未測定 |
| 明るいモンタージェムらしさ、Phonk らしさの分類器 | TBD |
| 声の同一性の正式な測り方 | TBD |
| 英語および日英混在 | 目標にしない |
| 参照曲の調（ホ短調） | 可能性。未確定 |

## 出典

- ACE-Step 1.5: https://github.com/ace-step/ACE-Step-1.5
- ACE-Step の論文: https://arxiv.org/abs/2506.00045
- ACE-Step 1.5 の技術報告: https://arxiv.org/abs/2602.00744
- LoRA チュートリアル: https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/ja/LoRA_Training_Tutorial.md
- Phonk LoRA: https://huggingface.co/ryanontheinside/phonk-acestep1.5-v1
- データセット調査: [research/datasets.md](research/datasets.md)
- サンプル調査: [research/samples.md](research/samples.md)
- Phonk 素材の権利: [research/phonk-sources.md](research/phonk-sources.md)
- PDMX の J-POP 候補調査: [research/pdmx-jpop.md](research/pdmx-jpop.md)
- つくよみちゃん UTAU 音源: https://tyc.rei-yumesaki.net/material/utau/
- つくよみちゃん UTAU 音源の利用規約: https://tyc.rei-yumesaki.net/material/utau/terms/
- 学習計画: [training-plan.md](training-plan.md)
- Modal の料金: https://modal.com/pricing
- MLX `mlx.nn.quantize`: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html
- MLX `mlx.core.quantize`: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html
- MLX のメモリ管理: https://ml-explore.github.io/mlx/build/html/python/memory_management.html
- MLX の遅延評価: https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html
- MLX のユニファイドメモリ: https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html
- MLX のデータ型: https://ml-explore.github.io/mlx/build/html/python/data_types.html
- 著作権法第 30 条の 4、および文化庁「AI と著作権に関する考え方について」（2024-03）
