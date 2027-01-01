# 生成曲の評価

使う道具の決定。決定日は 2027-01-01 15:45 JST。既知解答の試験は同日 15:58 JST。依存の固定は同日 16:08 JST。曲プランの意図検査は同日 16:19 JST。リズムとテンポの合格線は同日 16:40 JST に確定。歌詞の CER の合格線は同日 16:50 JST に確定。測り方の合格線は [project-goals.md](project-goals.md)。原則は [design-principles.md](design-principles.md)。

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

CI は Python 3.13 で `requirements.lock` を入れ、既知解答の試験を走らせる。librosa と mir_eval が無いときは飛ばさない。

## 役割の分担

| 見ること | 道具 |
|---|---|
| 段階の順、権利、85 ドル上限、微調整ゲート、蒸留ゲート | Lean 4。手続きの正しさだけ |
| 自然言語から曲プラン JSON への意図 | Gherkin と pytest-bdd |
| 曲プランの形 | JSON Schema。スキーマ拘束の復号が保証する。Gherkin は形を見ない |
| 音声の DSP | 既知解答の試験 |
| 最終判断 | 聴取 |

| 測ること | 道具 |
|---|---|
| テンポと拍の検出、pYIN による音高、調推定用のクロマ | librosa |
| 生成した拍や音符を目標と突き合わせる採点 | mir_eval |
| CLAP のテキストと音声の一致、FAD 用の埋め込み | Transformers の `ClapModel`。`laion/clap-htsat-unfused` |
| 日本語歌詞の聞き取り（CER） | Transformers 経由の Whisper large-v3-turbo。`openai/whisper-large-v3-turbo`。リビジョンは `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |
| 調の推定、音階とリズムの指標、FAD の計算 | リポジトリ内の小さな NumPy コード |
| 声の自然さ | Whisper の聞き取りと、人の聴取。MOS モデルは使わない |
| 曲プランの意図 | pytest-bdd。代表プロンプトの期待する性質 |

最終判断は聴取で行う。数値の合格で次の段階へ進み、公開の前に人が聴いて確かめ、記録する。記録が無ければ公開しない。

## 曲プランの意図検査

スキーマは `pipeline/song_plan_schema.json`。必須は BPM、キー、旋法、スタイル、セクション、コード、歌詞、歌詞の言語、歌声の有無、ボーカルスタイル、長さ、楽器。スタイルの値は `montagem`、`bright-jpop`、`dark-phonk`、`brazilian-funk`、`lofi`、`drift-phonk`。

機能ファイルは `pipeline/features/song_plan.feature`。例は次のとおり。

| プロンプト | 期待する性質 |
|---|---|
| 夏っぽい明るい曲 | BPM 130〜136、長調、日本語の歌詞 |
| ダークなフォンク | 短調、カウベル |
| なんかいい感じの曲 | 既定が安全な範囲に入る |

曲プラン LLM の学習手順は [song-plan-llm.md](song-plan-llm.md)。CI は決定的な規則の偽バックエンドと、スキーマ検査を走らせる。本物の MLX バックエンドは同じ interface の TODO で、temperature 0 と固定 seed で走らせる。歌詞の内容を見るゲートは置かない。成人向け表現の可否は [rights.md](rights.md) のゾーニングの条件であり、曲プランの意図検査ではない。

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
| 5 | librosa、mir_eval。CLAP と自前の FAD は方針で、判定には未実装 |
| 最終 | 聴取 |

道具の呼び出しは `pipeline/evaluate.py`、段階の合格線と CER の計算は `pipeline/stage_eval.py`。

## 既知解答の試験

Lean では、音声が音楽として正しいことを証明しない。理由は [formal-verification.md](formal-verification.md)。代わりに、答えが分かっている WAV を合成し、道具がその答えを取り戻すかを見る。試験は `pipeline/tests/test_eval_known.py`。

| 入力 | 見ること |
|---|---|
| クリック 90、120、136、140 BPM | librosa のテンポ、拍。mir_eval の拍の F 値。自前のリズムのばらつき |
| 正弦波 220、440、880 Hz | librosa の pYIN |
| 440 Hz のあと 880 Hz | mir_eval の音符の F 値。自前の音階一致 |
| C の長三和音 | librosa のクロマと、自前の主音候補 |
| 無音、0.2 秒のクリック | 拍が空、pYIN が無声 |
| 奇数長の短い音声 | 拍検出が落ちない。試験は `pipeline/tests/test_beat_align.py` |

この試験の許容は、道具が答えを取り戻せるかを見るための値であり、学習を止める合格線ではない。学習を止める線は [training-plan.md](training-plan.md)。音高の線は 2027-01-01 16:21 JST に確定。リズムとテンポの線は同日 16:40 JST に確定。拍の F 値は 0.90 以上（窓 70 ms）、テンポ誤差は 1 BPM 以内。歌詞の CER は同日 16:50 JST に確定。

2027-01-01 20:20 JST の決定。段階の合格は、モデルが生成した音声で見る。Freesound の参照ループはテンポ誤差 1 BPM 以内だけを見る。拍の F 値は、拍の格子が分かっている自作ループだけで見る。参照素材の確認は判定器の校正であり、段階の合格には使わない。モデルの音声を作れないときは、合格にしない。パターンモデルの段階 1、2、5 は、生成した格子を 100、120、140 BPM で音にして見る。低域がほとんど鳴らない出力や、全ステップが同じ出力は、拍が合っても合格にしない。

段階 3〜4 の合格は、音響モデルとボコーダが出した乾いた歌声で見る。音高は pYIN で、50 cent 以内が 90% 以上。CER は whisper-large-v3-turbo で、`min(同じ楽譜のつくよみちゃん UTAU 参照の CER + 10 ポイント, 20%)` 以下。つくよみちゃんのレンダリングは参照 CER にだけ使う。段階 1、2、5 のリズムも、パターンモデルが生成した音声で見る。

## 歌詞の聞き取り

2027-01-01 16:50 JST の決定。判定器は Whisper large-v3-turbo。Hugging Face の Transformers で `openai/whisper-large-v3-turbo` を読み、リビジョンは `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` に固定する。`language=ja`。復号は貪欲法、temperature 0。

測るのは、歪んだ 808 などを混ぜる前の、乾いた歌声ステム。指標は CER。

合格は次をすべて満たすこと。上の 2 つは自動で判定し、次の段階へ進む条件にする。聴取は公開の前に行い、記録する。記録が無ければ公開しない。

- 生成の CER が、`min(同じ楽譜のつくよみちゃん UTAU 参照の CER + 10 ポイント, 20%)` 以下
- フレーズの 80% 以上が、CER 30% 以下
- 聴取に合格すること

参照は、同じ楽譜のつくよみちゃん UTAU レンダリング。学習に使っていない held-out のフレーズを 50 以上測る。

学習の途中のゲートは、参照の CER に 15 ポイントを足し、上限を 30% とする。つまり `min(参照の CER + 15 ポイント, 30%)`。この途中のゲートは未実装。

いまの仮の参照は、自然な歌詞の 18 フレーズ、CPU。turbo は 1.59%。この値での合格線はおよそ 11.6%。同じ条件の small は 8.99%。正式な参照は、50 フレーズ以上を測ってから置き換える。

CER の前に、正解と認識結果を同じ規則で正規化する。

1. Unicode NFKC で揃える。
2. 空白を除く。
3. 句読点と記号を除く。長音の「ー」は残す。
4. カタカナはひらがなにする。
5. 漢字は読みに開かない。正解も認識結果も、このあとの文字列で比べる。漢字を読みへ開く変換は、書記素から音素への実装が決まってから、別の確認として足す。合格線には使わない。

比較のための公開値。どれも、このプロジェクトの歌声測定ではない。

| 値 | 出典 |
|---|---|
| JSUT。Whisper large-v3 は 7.1%、small は 14.2% | https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0 |
| ReazonSpeech k2 v2。JSUT は 6.45 | https://research.reazon.jp/blog/2024-08-01-ReazonSpeech.html |
| Parakeet ja。JSUT basic5000 の TDT は 6.4% | https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja |
| IdolSongsJp。Whisper large、lead vocal は 39.7% | https://arxiv.org/html/2507.01349v1 |

CER の計算と合格線の定数は `pipeline/stage_eval.py` にある。Transformers は 4.57.6 を `requirements.txt` に固定している。

## つくよみちゃんのレンダリング検査

追加の枠組みは使わない。見るのは次だけ。

- pYIN の音高と楽譜の差
- クリップが無いこと
- 無音でないこと
- ラベルと長さが合うこと

落ちたレンダリングは学習に入れない。各バッチから無作為に約 10 本を、人が耳で確かめる。この作業では、その聴取はまだしていない。
