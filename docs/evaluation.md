# 生成曲の評価

使う道具の決定。決定日は 2027-01-01 15:45 JST。既知解答の試験は同日 15:58 JST。依存の固定は同日 16:08 JST。曲プランの意図検査は同日 16:19 JST。リズムとテンポの合格線は同日 16:40 JST に確定。測り方の合格線は [project-goals.md](project-goals.md)。原則は [design-principles.md](design-principles.md)。

## 最終の構成

評価の道具は、次だけにする。

- librosa 1.1.0（承認した例外）
- mir_eval 0.8.2（承認した例外）
- Transformers（CLAP と Whisper）
- PyTorch
- 土台は NumPy と SciPy
- pytest-bdd 9.0.1（承認した例外。曲プランの意図検査だけに使う）

これ以外の音楽情報検索・音声解析のライブラリは、依存に足さない。音高は librosa の pYIN で取る。torchcrepe と crepe は使わない。pytest-bdd は pytest-dev の共同体の道具で、企業の後ろ盾は無い。2026-10 の 9.0.1 が Python 3.13 に対応する。gherkin-official とその依存も `requirements.txt` に固定する。

Python 3.13 が、CI、Modal、手元の共通の実行環境である。再現は、直接の依存も推移的な依存も、版を `==` で固定して行う。正本は [requirements.txt](../requirements.txt)。torch は CPU と CUDA で wheel が違うので、どちらも 2.16.0 に揃える。入れ方は [operations.md](operations.md)。

librosa 1.1.0 は、numba、scikit-learn、soundfile、soxr など、NumPy と SciPy 以外も引く。2027-01-01 16:08 JST に、これらを固定版つきで受け入れると決めた。以前の「依存は NumPy と SciPy に限る」は、この決定で置き換えた。付いた依存を、評価の呼び出し先にはしない。

CI は Python 3.13 で `requirements.txt` を入れ、既知解答の試験を走らせる。librosa と mir_eval が無いときは飛ばさない。

## 役割の分担

| 見ること | 道具 |
|---|---|
| 段階の順、権利、85 ドル上限、微調整ゲート | Lean 4。手続きの正しさだけ |
| 自然言語から曲プラン JSON への意図 | Gherkin と pytest-bdd |
| 曲プランの形 | JSON Schema。スキーマ拘束の復号が保証する。Gherkin は形を見ない |
| 音声の DSP | 既知解答の試験 |
| 最終判断 | 聴取 |

| 測ること | 道具 |
|---|---|
| テンポと拍の検出、pYIN による音高、調推定用のクロマ | librosa |
| 生成した拍や音符を目標と突き合わせる採点 | mir_eval |
| CLAP のテキストと音声の一致、FAD 用の埋め込み | Transformers の `ClapModel`。`laion/clap-htsat-unfused` |
| 日本語歌詞の聞き取り（CER） | Transformers 経由の Whisper |
| 調の推定、音階とリズムの指標、FAD の計算 | リポジトリ内の小さな NumPy コード |
| 声の自然さ | Whisper の聞き取りと、人の聴取。MOS モデルは使わない |
| 曲プランの意図 | pytest-bdd。代表プロンプトの期待する性質 |

最終判断は聴取で行う。

## 曲プランの意図検査

スキーマは `pipeline/song_plan_schema.json`。必須は BPM、キー、旋法、スタイル、セクション、コード、歌詞、歌詞の言語、歌声の有無、ボーカルスタイル、長さ、楽器。スタイルの値は `montagem`、`bright-jpop`、`dark-phonk`。

機能ファイルは `pipeline/features/song_plan.feature`。例は次のとおり。

| プロンプト | 期待する性質 |
|---|---|
| 夏っぽい明るい曲 | BPM 130〜136、長調、日本語の歌詞 |
| ダークなフォンク | 短調、カウベル |
| なんかいい感じの曲 | 既定が安全な範囲に入る |

LLM の具体名は未決定。CI は決定的な規則の偽バックエンドと、スキーマ検査を走らせる。本物の MLX バックエンドは同じ interface の TODO で、temperature 0 と固定 seed で走らせる。歌詞の内容を見るゲートは置かない。成人向け表現の可否は [rights.md](rights.md) のゾーニングの条件であり、曲プランの意図検査ではない。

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
| torchcrepe、crepe | 音高は librosa の pYIN で取る |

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

この試験の許容は、道具が答えを取り戻せるかを見るための値であり、学習を止める合格線ではない。学習を止める線は [training-plan.md](training-plan.md)。音高の線は 2027-01-01 16:21 JST に確定。リズムとテンポの線は同日 16:40 JST に確定。拍の F 値は 0.90 以上（窓 70 ms）、テンポ誤差は 1 BPM 以内。歌詞の CER は TBD。

## つくよみちゃんのレンダリング検査

追加の枠組みは使わない。見るのは次だけ。

- pYIN の音高と楽譜の差
- クリップが無いこと
- 無音でないこと
- ラベルと長さが合うこと

落ちたレンダリングは学習に入れない。各バッチから無作為に約 10 本を、人が耳で確かめる。この作業では、その聴取はまだしていない。
