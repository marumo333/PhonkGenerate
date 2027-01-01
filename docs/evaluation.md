# 生成曲の評価

使う道具の決定。決定日は 2027-01-01 15:45 JST。既知解答の試験は 2027-01-01 15:58 JST。測り方の合格線は [project-goals.md](project-goals.md) の TBD のまま。原則は [design-principles.md](design-principles.md)。

評価の環境は Python 3.13。CI も Python 3.13 で、`librosa==1.1.0` と `mir_eval==0.8.2` を入れてから既知解答の試験を走らせる。この 2 つが無いときは飛ばさない。

## 規則

大きな組織が運用または支援するライブラリだけを使う。残すのは次のとおり。

| ライブラリ | 根拠 |
|---|---|
| Transformers | Hugging Face |
| PyTorch | PyTorch Foundation / Linux Foundation |
| NumPy、SciPy | NumFOCUS の財政支援 |

例外として、利用者が承認したものだけを足す。

| ライブラリ | 固定版 | 条件 |
|---|---|---|
| librosa | 1.1.0 | Python 3.13.18 で動作確認済み。依存は NumPy と SciPy に限る、というのが承認時の条件 |
| mir_eval | 0.8.2 | 同上 |

これ以外の音声・MIR ライブラリは使わない。

2027-01-01 に Python 3.13.18 へ入れたところ、librosa 1.1.0 の宣言依存は NumPy と SciPy だけではなかった。numba、scikit-learn、soundfile、soxr などが付いた。固定版の承認は維持する。付いた依存を、評価の呼び出し先にはしない。測定は [empirical-research.md](empirical-research.md)。

## 役割

| 測ること | 道具 |
|---|---|
| テンポと拍の検出、pYIN による音高、調推定用のクロマ | librosa |
| 生成した拍や音符を目標と突き合わせる採点 | mir_eval |
| CLAP のテキストと音声の一致、FAD 用の埋め込み | Transformers の `ClapModel`。`laion/clap-htsat-unfused`。Python 3.13、transformers 5.27.1、torch 2.16.0 で動作確認済み |
| 日本語歌詞の聞き取り（CER） | Transformers 経由の Whisper |
| 調の推定、音階とリズムの指標、FAD の計算 | リポジトリ内の小さな NumPy コード |
| 声の自然さ | Whisper の聞き取りと、人の聴取。MOS モデルは使わない |

最終判断は聴取で行う。

## 使わないもの

| 道具 | 理由 |
|---|---|
| madmom | PyPI の最終リリースが 2018 年 |
| MusPy | 最終リリースが 2022 年 |
| UTMOS / SpeechMOS | 2023〜24 年から更新が止まっている |
| Essentia | 採用しない |
| fadtk | Python が 3.13 以下という制約と、追加の依存がある |
| laion-clap パッケージ | Python 3.13 で入らない。numpy 1.26.4 を要求し、そのビルドが失敗する |
| openai-whisper パッケージ | Transformers で置き換える |

## 段階ごと

| 段階 | 使うもの |
|---|---|
| 1〜2 | librosa、mir_eval、自前の指標 |
| 3〜4 | librosa の pYIN、mir_eval、Whisper |
| 5 | CLAP、自前の FAD、librosa |
| 最終 | 聴取 |

実装は `pipeline/evaluate.py`。

## 既知解答の試験

Lean では、音声が音楽として正しいことを証明しない。理由は [formal-verification.md](formal-verification.md)。代わりに、答えが分かっている WAV を合成し、道具がその答えを取り戻すかを見る。試験は `pipeline/tests/test_eval_known.py`。

| 入力 | 見ること |
|---|---|
| クリック 90、120、136、140 BPM | librosa のテンポ、拍。mir_eval の拍の F 値。自前のリズムのばらつき |
| 正弦波 220、440、880 Hz | librosa の pYIN |
| 440 Hz のあと 880 Hz | mir_eval の音符の F 値。自前の音階一致 |
| C の長三和音 | librosa のクロマと、自前の主音候補 |
| 無音、0.2 秒のクリック | 拍が空、pYIN が無声 |

許容は、同じ環境で測った差に余裕を足した値である。生成曲の合格線ではない。

| 項目 | 許容 |
|---|---|
| テンポ | 既知の BPM から 5 以内 |
| 拍の F 値 | 0.85 以上 |
| 音高 | 既知の Hz から 1 Hz 以内 |
| 音符の F 値 | 0.99 以上 |

利用者の記録では、Python 3.13.18 で 136 BPM のクリックは 136、440 Hz は 439.7 Hz だった。この作業の再測定は研究ログに書く。
