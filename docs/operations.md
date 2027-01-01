# 運用

`main` への入れ方。原則の本文は [design-principles.md](design-principles.md)。

- `main` に push するのは、書き手 1 人（単一の merge-queue エージェント）だけ。
- 変更は小さな単位で入れる。
- force push は禁止。ブランチ削除と force push の拒否は、リポジトリ設定の ruleset が行う。
- `main` の検査が落ちたら、すぐに直すか revert する。
- 検査は `./scripts/check.sh`。GitHub Actions は `main` への push と手動実行で同じ検査を走らせる。
- push 前にも走らせたいときは、任意で `./scripts/install-hooks.sh` を実行する。
