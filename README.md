# PhonkGenerate-JP

日本語の歌詞で Phonk を作れる OSS。

目指すのは、日本語歌詞の歌声が入った Phonk を、手元の Mac で生成できるオリジナルの音楽モデルです。日本語は必須で、英語の歌は目標にしません。公開先は Hugging Face の `marumo333/PhonkGenerate-JP` で、商用利用できる形にします。条件は [docs/rights.md](docs/rights.md) にあります。モデルの重みはまだありません。判断の規則、成功の測り方、実験の記録は次の文書にあります。

| 文書 | 内容 |
|---|---|
| [docs/design-principles.md](docs/design-principles.md) | 判断に使う原則 |
| [docs/rights.md](docs/rights.md) | 公開するモデルと音源の権利条件 |
| [docs/model-card.md](docs/model-card.md) | Hugging Face のモデルカードの下書き |
| [docs/project-goals.md](docs/project-goals.md) | プロジェクト全体と各部の成功の測り方 |
| [docs/empirical-research.md](docs/empirical-research.md) | 案を測って残す研究ログ |
| [docs/architecture.md](docs/architecture.md) | 決まっている構成と未決定事項 |
| [docs/research/datasets.md](docs/research/datasets.md) | 日本語歌声と Phonk 学習データの調査 |
| [docs/operations.md](docs/operations.md) | 進め方、`main` への入れ方、検査 |
| [docs/training-plan.md](docs/training-plan.md) | 学習の GPU、費用、合格線 |
| [docs/song-plan-llm.md](docs/song-plan-llm.md) | 曲プラン LLM の候補、費用、入口 |
| [docs/llm-teacher-brief.md](docs/llm-teacher-brief.md) | 曲プラン LLM の教師モデルへの指示 |
| [docs/training-pipeline.md](docs/training-pipeline.md) | 学習パイプラインの動かし方 |
| [docs/formal-verification.md](docs/formal-verification.md) | Lean 4 で確かめる手続きの不変条件 |
| [docs/evaluation.md](docs/evaluation.md) | 生成曲の評価に使う道具。曲プランの意図検査も含む |

エージェント向けに、原則、目標、研究ログ、運用を [.cursor/skills/](.cursor/skills/) からも辿れます。

いま `main` で動くのは、楽譜（JSON）から WAV を作るツールです。音楽生成モデルは使いません。声は話し声で、メロディは歌えません。このツールの設計は [design.md](design.md) にあります。楽譜ツールと自前モデルをどう並べるかは未決定です。

## 使い方（現行の楽譜ツール）

必要なもの: macOS（声の生成に `say` を使うため）、[Deno](https://deno.com/) 2

```bash
git clone --recurse-submodules https://github.com/marumo333/PhonkGenerate-JP.git
```

```bash
cd PhonkGenerate-JP && deno task phonk render songs/midnight-run.json out/midnight-run.wav
```

| コマンド | すること |
|---|---|
| `deno task phonk check 曲.json` | 楽譜だけを検査 |
| `deno task phonk render 曲.json out/曲.wav` | 声を用意して WAV と `.track` を書き出す |
| `deno task phonk schema` | LLM に渡す JSON Schema を表示 |
| `deno task test` | テスト |

## 楽譜

全体の例は [songs/midnight-run.json](songs/midnight-run.json)、すべての項目は [src/schema.ts](src/schema.ts) にあります。

```json
"voices": {
  "tomaranai": {
    "language": "japanese", "text": "もう止まらない", "reading": "もうとまらない",
    "gender": "male", "pitch": "low", "effort": "shout", "volume": 0.9, "drive": 0.5
  }
}
```

```json
"shouts": [{ "voice": "tomaranai", "bar": 1, "step": 1, "every": 4, "stutter": 3, "shift": -3 }]
```

これで、1 小節目から 4 小節ごとに、頭を 3 回刻み、3 半音下げて鳴ります。

間違いは、場所を示して止まります。

```
誤り  sections.1.shouts.0.voice: 「tomarana」という声はない
```

自分の声や音声モデルの声を使うには、16bit の WAV を `out/voices/tomaranai.wav` のように、声の名前で置きます。

## 検査

Deno 2 と Python 3.13 が必要です。Python の版は `requirements.txt` に固定してあります。torch は 2.16.0 です。smallBANG の取得も必要です。

```bash
git submodule update --init --recursive
./scripts/check.sh
```

push の前に、必ずこの検査を通します。次を一度実行すると、push のたびに自動で走ります。

```bash
./scripts/install-hooks.sh
```

## 声のベンチマーク

numpy と scipy が入った Python 3 と、`swiftc` が必要です。

```bash
python3 bench/bench.py say
```

## 利用上の注意

- 音源の [smallBANG](https://github.com/mshafiey/smallbang) は MIT ライセンスです。
- macOS 内蔵の声で作った曲を公開したり商用に使ったりする前に、Apple の利用条件を確認してください。
- 他人の歌詞や録音を使う場合は、権利者の許可が必要です。
