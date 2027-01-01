# 生成曲の評価

使う道具の決定。決定日は 2027-01-01 15:45 JST。測り方の合格線は [project-goals.md](project-goals.md) の TBD のまま。原則は [design-principles.md](design-principles.md)。

評価の環境は Python 3.13。利用者が Python 3.13.18 で動作を確認した、という記録である。このリポジトリの CI は Python 3.12 のままとする。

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
| librosa | 1.1.0 | Python 3.13.18 で動作確認済み。依存は NumPy と SciPy に限る |
| mir_eval | 0.8.2 | 同上 |

これ以外の音声・MIR ライブラリは使わない。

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

実装は `pipeline/evaluate.py`。librosa と mir_eval が無い環境では、自前の NumPy 指標だけを返す。
