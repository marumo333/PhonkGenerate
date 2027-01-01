# 形式検査

設計の手続きが正しいことだけを、Lean 4 で確かめる。決定日は 2027-01-01 15:58 JST。TLA+ は採らない。

対象は次の 7 つに限る。

| 性質 | 置き場 |
|---|---|
| 段階は 1 から 5 の順にだけ進む | [formal/PhonkGenerate/Curriculum.lean](../formal/PhonkGenerate/Curriculum.lean) |
| 音響の拡散は、下書きが終わってから始める | [formal/PhonkGenerate/AcousticPhase.lean](../formal/PhonkGenerate/AcousticPhase.lean) |
| 曲プラン LLM の評価セットは学習と交わらず、LoRA はデータ生成と検査のあと | [formal/PhonkGenerate/LlmOrder.lean](../formal/PhonkGenerate/LlmOrder.lean) |
| 非商用の項目は商用の学習と Volume に届かない。J-POP 候補は非商用 | [formal/PhonkGenerate/Rights.lean](../formal/PhonkGenerate/Rights.lean) |
| 費用が 85 ドルを超える支出は始めない。上限は 2027-01-01 16:27 JST に確定 | [formal/PhonkGenerate/Cost.lean](../formal/PhonkGenerate/Cost.lean) |
| 微調整は、つくよみちゃんのみの学習と評価と go のあと | [formal/PhonkGenerate/Gate.lean](../formal/PhonkGenerate/Gate.lean) |
| consistency distillation は、M4 Air の遅延測定と評価と go と、85 ドル以内の費用のあと | [formal/PhonkGenerate/Gate.lean](../formal/PhonkGenerate/Gate.lean) |

現行の楽譜検査の置き換えではない。楽譜の検査は TypeScript のままとする。音声が音楽として正しいことは、ここでは証明しない。既知の答えがある合成音で、評価の道具が答えを取り戻せるかを見る。手順は [evaluation.md](evaluation.md)。

役割は分ける。Lean 4 は手続きの正しさだけを見る。対象は段階の順、音響の下書きと拡散の順、曲プラン LLM の順と評価セットの分離、権利、85 ドル上限、微調整ゲート、蒸留ゲート。Gherkin と pytest-bdd は、LLM が出す曲プランの意図だけを見る。既知解答の試験は音声の DSP を見る。最終判断は聴取で行う。

## 採らなかったこと

librosa の DSP（FFT、pYIN、拍の追跡）を Lean で書き直す案は検討し、却下した。

- Rocq での FFT の証明だけでも、およそ 11,000 行ある（Théry, INRIA, [arXiv 2210.05225](https://arxiv.org/abs/2210.05225)）。
- Lean 4 には、Flocq や VCFloat のような成熟した浮動小数点誤差のライブラリが無い。
- 音高検出と拍検出は経験則であり、形式仕様が無い。証明しても「それが音楽である」ことは示せない。

Lean は `formal/` に閉じ、学習コードからは import しない。Lean 側は、外部の DSP・信号処理ライブラリを使わない。LeanMathSigProc、gen740/fft、Faust の形式化、lean-ffmpeg は参考として見ただけで、依存にはしていない。

Python 側の同じ判定は `pipeline/rights.py`、`pipeline/cost.py`、`pipeline/curriculum.py` にあり、`pipeline/tests/test_pipeline.py` が検査する。Lean は、その判定の骨格を証明する。Python の実装全体を Lean から抽出してはいない。

## 走らせ方

```bash
cd formal && lake build
```

`scripts/check.sh` は、`lake` があるときだけこのビルドを走らせる。CI は elan を入れてから同じ検査を走らせる。
