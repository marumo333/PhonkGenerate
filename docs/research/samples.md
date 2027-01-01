# サンプル音源

ドラム、808、カウベルの音色はモデルに学習させない。サンプル、または自作の DSP で鳴らす。構成は [architecture.md](../architecture.md)。権利の原則は [design-principles.md](../design-principles.md)。Phonk 素材の配布元については [phonk-sources.md](phonk-sources.md)。

調査・決定日: 2027-01-01（JST）。

## 方針

CC0、または自作の DSP を優先する。自作 DSP なら、ライセンスなしで学習用の変化を量産できる。

Freesound は 2026 年 7 月から、投稿者が生成 AI の学習可否を設定できる。学習に使う前に、その音の設定を確認する。

## 使う候補

| 音源 | 条件 | URL |
|---|---|---|
| Signature Sounds Trap Vault 808's | CC0 | https://signaturesounds.org/store/p/trap-vault-808s |
| Signature Sounds Cowbell One-Shots & FX | CC0 | https://signaturesounds.org/store/p/cowbell-one-shots-fx-free-download-cc0-wav-sample-pack- |
| Freesound Uberproduktion「Filthy Drums 808 Analog Drum Hits」 | CC0。学習前に生成 AI の学習設定を確認する | https://freesound.org/people/Uberproduktion/packs/25700/ |
| Freesound CAT-FOX_ALEX「808 Cowbell 2 B」 | この音だけを使う。同じパックの他の音は商用サンプルに基づく | https://freesound.org/people/CAT-FOX_ALEX/sounds/846656/ |
| iO-808 | MIT | https://github.com/vincentriemer/io-808 |

CAT-FOX_ALEX のパック全体は使わない。使うのは「808 Cowbell 2 B」だけにする。

## 段階 1 のループ

カリキュラムの最初の骨格。詳細は [phonk-sources.md](phonk-sources.md)。

| 音源 | 条件 | URL |
|---|---|---|
| FMA HoliznaCC0「phonk」アルバム | CC0 | https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/ |
| Signature Sounds Trap Vault Drum Loops | CC0。2027-01-01 の確認では配布 zip の直リンクが無い | https://signaturesounds.org/store/p/trap-vault-drum-loops-free-download-cc0-wav-sample-pack- |
| Freesound Brazilian Funk Drum Loop | CC0。学習前に生成 AI の学習設定を確認する。取得は `FREESOUND_API_KEY` | https://freesound.org/people/uesdmy/sounds/884930/ |
| Freesound Dark cowbell melody loop | CC0。学習前に生成 AI の学習設定を確認する。取得は `FREESOUND_API_KEY` | https://freesound.org/people/h3rb4/sounds/684852/ |

## 再配布・学習に使わないもの

| 配布元 | 理由 |
|---|---|
| Splice | AI 学習と再配布が禁止 |
| 99Sounds | 再配布および学習には使わない |
| BPB Cassette 808 | 再配布および学習には使わない |
| Samples From Mars | 生データの再配布不可 |
| NCS、Pixabay、LANDR、BandLab Sounds、Looperman | AI 学習および／または生データの再配布が禁止。詳細は [phonk-sources.md](phonk-sources.md) |

権利処理が済んでいない 90 年代の Memphis ボーカルサンプルは使わない。

## 自作 DSP

| 音 | 作り方 |
|---|---|
| TR-808 カウベル | 公称 540 Hz と 800 Hz の矩形波 2 本。減衰エンベロープをかけ、バンドパスを通す |
| 808 ベース | 正弦波。下降するピッチスイープ、減衰、歪み |

カウベルの回路寄りのモデルは、CCRMA の論文を参照する。https://ccrma.stanford.edu/papers/more-cowbell-physically-informed-circuit-bendable-digital-model-of-tr-808-cowbell

明るいモンタージェム／J-POP 調の伴奏では、ギターのストローク、ドラムキット、ベースもサンプル／DSP で鳴らす。これらの具体的な CC0 パックは、この決定では指定されていない。**未決定**。

## 学習データとの関係

- 解析のために取得した参照曲の音声は、学習データに入れない。
- サンプルを学習のレンダリングに使うときは、上の条件を満たすものだけにする。
- 再配布する場合も、上の「使わないもの」は含めない。
