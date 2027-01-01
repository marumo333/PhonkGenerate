# 実証研究ログ

新しい案は、原則と目標に照らして測る。採用の根拠は測定値にする。数値の合格線が TBD の項目でも、測った値は残す。

原則: [design-principles.md](design-principles.md)  
目標: [project-goals.md](project-goals.md)  
データセット調査: [research/datasets.md](research/datasets.md)

## 手順

1. 問いを 1 文で書く。
2. 効く原則と、動く目標指標を書く。
3. いちばん安い反証を先にやる。
4. 条件、件数、測り方、限界を書く。
5. 判定は **採用 / 修正して採用 / 却下 / 保留** のどれか 1 つ。
6. 原則や目標を変える必要が出たら、測ったあとに文書を直す。

## 記録の型

```
### YYYY-MM-DD 題
- 問い:
- 原則:
- 指標:
- 条件:
- 結果:
- 限界:
- 判定:
```

---

## ログ

### 2026-12 以前 現行ツールの声

- 問い: 楽譜と macOS の `say` で、日本語の Phonk 歌声になるか。
- 原則: 日本語の歌声で Phonk を出す。測ってから決める。
- 指標: 発音、張り、（当時の）声の高さ。
- 条件: リポジトリの `bench/`。日英 × 男女 × 高低 × 強弱。詳細は [design.md](../design.md)。
- 結果: 声は話し声で、メロディは歌えない。`soft` と `shout` の差は 8 条件中 0。発音の採点は、文字起こしモデルを入れるまで未測定、と既存設計に書いてある。
- 限界: 現行の楽譜ツールについての記録。
- 判定: 保留。現行ツールは楽譜から WAV を作る実装として残っている。自前モデルの目標は、歌える日本語ボーカルである。

### 日付未記録 ACE-Step 1.5 base を Mac で試した

- 問い: 既存の ACE-Step 1.5 で、日本語歌詞の Phonk 歌声が足りるか。足りない原因は重みか、参照音声か。
- 原則: 測ってから決める。借り物は条件が合うときだけ使う。最初から推論できる大きさにする。
- 指標: 声の同一性、日本語の発音誤り率。Phonk らしさの数値化はしていない。
- 条件:
  - モデル: ACE-Step 1.5 base。約 5B パラメータ（曲計画 LM 1.85B、24 層 DiT 1.58B、キャプションエンコーダ 0.6B、歌詞エンコーダ 0.4B）。MoE なし。デノイズ 50 ステップ。
  - 実行: Mac 上の audio.cpp。
  - 参照音声を 3 通り。声の入れ替わりは音色差の簡易判定。
- 結果:
  - 単語ごとの Qwen3 TTS をつないだ参照: 8 本中 5 本で、曲の途中に声の同一性が入れ替わった。
  - 連続した 1 人の歌手参照: 6 本中 1 本。
  - 参照なし: 3 本中 0 本。
  - 作り直した男声の日本語発音誤り率: およそ 17〜30%。
- 限界: 入れ替わりの件数は簡易判定で、取りこぼしがあり得る。発音誤り率は幅で記録されており、曲ごとの内訳はこのログに無い。試行日とプロンプト全文は未記録。
- 判定: 採用（原因の切り分けとして）。参照音声が主因、という結論を記録する。ACE-Step を最終形にする判定は保留。

出典:

- ACE-Step 1.5: https://github.com/ace-step/ACE-Step-1.5
- ACE-Step の論文: https://arxiv.org/abs/2506.00045
- ACE-Step 1.5 の技術報告: https://arxiv.org/abs/2602.00744

### 日付未記録 学習方針の比較

- 問い: 日本語 Phonk 歌声のために、どの学習の大きさが現実的か。
- 原則: 最初から推論できる大きさにする。借り物は条件が合うときだけ使う。使えるデータだけで学習する。
- 指標: 学習が実行できること。その後の品質指標は、まだ測っていない。
- 条件: 机上の比較。新しい学習はまだ走らせていない。
- 結果:
  - A. ACE-Step 規模で一から学習する。元の ACE-Step は音楽およそ 10 万時間、A100 を 120 基、およそ 264 時間。このプロジェクトでは実行できない。
  - B. LoRA で微調整する。曲 10〜100、GPU 16GB 以上。ACE-Step 1.5 の LoRA 手順は公式チュートリアルにある。
  - C. 小さな歌唱モデルを一から作る。歌唱データは時間単位。
- 限界: B と C の品質は未測定。当時はデータセット調査が未完了だった。調査結果は [research/datasets.md](research/datasets.md)。
- 判定: 採用（方針として）。当面は C に近い、自前の小さな日本語特化モデルと Phonk のカリキュラム。B は予備および基準として残す。A は却下。

出典:

- ACE-Step 論文（学習規模）: https://arxiv.org/abs/2506.00045
- LoRA チュートリアル: https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/ja/LoRA_Training_Tutorial.md
- Phonk LoRA の例: https://huggingface.co/ryanontheinside/phonk-acestep1.5-v1

### 2027-01-01 データセット調査

- 問い: 日本語の歌声と Phonk／メロディの学習に使えるデータは何か。商用も残すなら、どの順で学ぶか。
- 原則: 使えるデータだけで学習する。カリキュラムの順を守る。
- 指標: ライセンス、商用利用の可否、規模が記録されていること。品質指標はまだ測っていない。
- 条件: 公開情報と配布ページの調査。一次資料で確認できなかった項目は unverified のまま残した。全文は [research/datasets.md](research/datasets.md)。
- 結果: Phonk 専用データで、権利が明確かつ MIDI や音素ラベル付きのものは見つからなかった。商用も残すなら、日本語歌声は PJS と Lem、音程は PDMX と VocalSet を中心にし、Phonk は自作曲を足す。推奨カリキュラムは 5 段階（音程とリズム、声の音程、日本語の歌、Phonk 伴奏、統合）。非商用データを混ぜた実験モデルと、公開・商用候補のモデルは分ける。
- 限界: 「Mac」欄は保存と短い前処理の見積もりで、実機測定ではない。16GB での本格学習可否は示していない。品質は未測定。unverified の項目は未確認。
- 判定: 採用（データの候補とカリキュラムの順として）。各段階の品質合格線は TBD。

### 2027-01-01 推論エンジンを MLX にする

- 問い: 16GB ユニファイドメモリの Mac（M5）で、推論エンジンの本線を何にするか。
- 原則: 最初から推論できる大きさにする。測ってから決める。
- 指標: Mac での推論時間、ピークメモリ。品質の合格線は [project-goals.md](project-goals.md)。
- 条件: 利用者の決定。MLX と C++ の実測比較はまだしていない。
- 結果: 本線は Apple の MLX。C++（ggml / audio.cpp 系）は後の最適化段階とし、MLX 版が目標を満たし、計測でボトルネックが出てから入る。構成、量子化の段階、メモリ方針は [architecture.md](architecture.md)。
- 限界: この決定は測定値ではない。パラメータ数、ピークメモリ、推論時間は未測定。MLX の対応範囲は 2027-01-01 時点の MLX 0.33.0 文書による。
- 判定: 採用。

出典:

- MLX: https://ml-explore.github.io/mlx/build/html/index.html
- `mlx.nn.quantize`: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html
- `mlx.core.quantize`: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html
- Memory Management: https://ml-explore.github.io/mlx/build/html/python/memory_management.html
- Lazy Evaluation: https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html
- Unified Memory: https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html
- Data Types: https://ml-explore.github.io/mlx/build/html/python/data_types.html

### 未着手 推論エンジンの比較

- 問い: Mac 16GB で、MLX と C++（ggml / audio.cpp 系）のどちらが目標を満たすか。
- 原則: 最初から推論できる大きさにする。測ってから決める。
- 指標: Mac での推論時間、ピークメモリ。
- 条件: 2027-01-01 に本線を MLX と決めた。C++ との比較は、後の最適化段階の入口条件を満たしてから行う。
- 結果: 未測定。
- 判定: 保留。

### 未着手 自前モデルの初回測定

- 問い: 小さな日本語特化モデルが、目標の指標でどこまで届くか。
- 原則: 日本語の歌声で Phonk を出す。歌詞の読みと音高を明示する。
- 指標: [project-goals.md](project-goals.md) の全体指標。
- 条件: 重みはまだ無い。
- 結果: 未測定。合格線も TBD。
- 判定: 保留。
