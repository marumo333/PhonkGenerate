# 運用

`main` への入れ方。原則の本文は [design-principles.md](design-principles.md)。

- `main` に push するのは、書き手 1 人（単一の merge-queue エージェント）だけ。
- 変更は小さな単位で入れる。
- force push は禁止。ブランチ削除と force push の拒否は、リポジトリ設定の ruleset が行う。
- `main` の検査が落ちたら、すぐに直すか revert する。
- 検査は `./scripts/check.sh`。GitHub Actions は `main` への push と手動実行で同じ検査を走らせる。
- push 前にも走らせたいときは、任意で `./scripts/install-hooks.sh` を実行する。

## Modal での学習

学習の計画は [training-plan.md](training-plan.md)。

- 学習を走らせる前に、Modal の予算上限を設定する。
- 商用の Volume には、商用利用できるデータだけを上げる。つくよみちゃん UTAU のレンダリングに使うメロディも、権利がはっきりしたものに限る。
- 非商用のデータとチェックポイントは、別の Volume に置く。PDMX の J-POP 候補サブセットは非商用 Volume に置く。
- 他人のカバー動画は学習データとして上げない。
- 本学習の前に、A100、H100、L4 で 10 分ずつの試行をする。試行は月額無料クレジット 30 ドルの範囲に収める。
- 本学習の合計費用は 85 ドルで止める。途中の重みは Volume にチェックポイントとして残す。
- つくよみちゃんだけで学習したモデルを評価するまで、微調整は始めない。可否は研究ログに残す。
- 段階 1 の手元手順と Modal の入口は [training-pipeline.md](training-pipeline.md)。
- Freesound を取るときは、利用者が `FREESOUND_API_KEY` を環境変数に置く。鍵はリポジトリに書かない。
- 形式検査は [formal-verification.md](formal-verification.md)。`lake` があるとき `scripts/check.sh` が走らせる。
- 評価の既知解答試験は Python 3.13 と、`librosa==1.1.0`、`mir_eval==0.8.2` が要る。`scripts/check.sh` は、この 2 つが無いと失敗する。
