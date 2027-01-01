# 形式検査

設計の不変条件を確かめる。2027-01-01 時点では Lean 4 で書いている。Lean 4 と TLA+ のどちらを本線にするかは、まだ利用者と相談中である。そのため Lean は `formal/` に閉じ、学習コードからは import しない。TLA+ に替えるときは `formal/` と、`scripts/check.sh` の `lake build` だけを差し替える。

対象は学習パイプラインの順序と権利と費用であり、現行の楽譜検査の置き換えではない。楽譜の検査は TypeScript のままとする。

## 確かめること

| 性質 | 置き場 |
|---|---|
| 段階は 1 から 5 の順にだけ進む | [formal/PhonkGenerate/Curriculum.lean](../formal/PhonkGenerate/Curriculum.lean) |
| 非商用の項目は商用側に入れない。未確認の J-POP 候補は非商用 | [formal/PhonkGenerate/Rights.lean](../formal/PhonkGenerate/Rights.lean) |
| 費用が 85 ドルを超える支出は始めない | [formal/PhonkGenerate/Cost.lean](../formal/PhonkGenerate/Cost.lean) |
| 微調整は、つくよみちゃんのみの学習と評価と go のあと | [formal/PhonkGenerate/Gate.lean](../formal/PhonkGenerate/Gate.lean) |

Python 側の同じ判定は `pipeline/rights.py`、`pipeline/cost.py`、`pipeline/curriculum.py` にあり、`pipeline/tests/test_pipeline.py` が検査する。Lean は、その判定の骨格を証明する。Python の実装全体を Lean から抽出してはいない。

## 走らせ方

```bash
cd formal && lake build
```

`scripts/check.sh` は、`lake` があるときだけこのビルドを走らせる。CI は elan を入れてから同じ検査を走らせる。
