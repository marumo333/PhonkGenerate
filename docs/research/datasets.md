# 日本語歌声・Phonk学習データ調査

Phonk専用のデータはいくつかあるが、権利が明確でMIDIや音素ラベルも付いたものは見つからなかった。当初の調査では、商用も視野に入れるなら、日本語歌声はPJSとLem、音程はPDMXとVocalSetを中心にし、Phonkは自作曲を足す構成が最も安全、とした。2027-01-01 15:13 JST 以降、VocalSet は現行カリキュラムから外している。表中の「unverified」は一次資料で確認できなかった項目。「Mac」欄は保存・数秒単位の前処理についての見積もりで、実機での測定ではない。16GBでの本格的な学習可否を示すものではない。

2027-01-01 に、J-POP・アニソン・日本語ポップスの追加調査を末尾へ足した。同日 15:13 JST にカリキュラムの順を差し替えた。現行段階は下の「推奨カリキュラム」である。サンプル音源は [samples.md](samples.md)。Phonk 素材の権利は [phonk-sources.md](phonk-sources.md)。PDMX の J-POP 候補調査は [pdmx-jpop.md](pdmx-jpop.md)。

## 1. 日本語歌声

| データ | 内容 | 量 | 容量 | ライセンス・商用利用 | Mac |
|---|---|---|---|---|---|
| [PJS](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) | 歌声、同じ文の読み上げ、MIDI、MusicXML、音素ラベル | 男性1人。短い歌100曲（27.2分）、読み上げ100発話 | 0.26GB | **CC BY-SA 4.0、商用可**。「Free for non-commercial and commercial use」。表示と同一ライセンス継承が条件 | 余裕 |
| [Lem singing corpus](https://huggingface.co/datasets/wik-wav/lem-singing-corpus) | UTAU用の録音、手動確認済み音素、音符名と長さ（`note_seq`、`note_dur`） | 1人・3声色、9,089件、10.01時間。日本語は約2.06時間で、単語ではなく音節の連続 | 音声parquet約3.03GB | **CC BY 4.0、商用可**。帰属表示が必要。キャラクター名は別条件。別配布の合成拡張版はCC BY-NC-SA | 余裕 |
| [ACV-001](https://github.com/Archivoice/ACV-001) | 男声、音素ラベル、分割版にF0・音符。ハミングも含む | 1人。全言語で約6時間25分（Re:AIM集計）。日本語の時間はunverified。日本語は非母語話者 | 全長版1.05GB | **CC BY-SA 4.0**。作者は、補助データとして使う場合は学習モデルが独自ライセンスを選べるとも記載 | 余裕 |
| [波音リツ](https://drive.google.com/drive/folders/1XA2cm3UyRpAk_BJb1LTytOWrhjsZKbSN) | 生歌の女声、MusicXML、MIDI、音素ラベル | 配布README旧版で107原曲、有音区間261分（約4.4時間） | Ver2.0.2は1.21GB | **商用・非商用とも無償**。「商用・非商用を問わず」と明記。公開モデルを声質の残らないベースモデルや転移学習に使うことは原則禁止。MIDIの流用も禁止 | 余裕 |
| [東北きりたん](https://zunko.jp/kiridev/login.php) | アカペラ女声、MIDIラベル、MusicXML、音素ラベル | 1人、50曲の抜粋、約57分 | unverified（ログイン制） | **非商用のみ**。「本件音声データを使った成果物については商用目的で利用しないこと」 | 保存容量は未確認だが、57分なので容易と推定 |
| [おふとんP](https://sites.google.com/view/oftn-utagoedb/) | 著作権切れ楽曲の男声、MusicXML、音素ラベル、UST。使用したMIDIファイル等は別サイトで配布との記載あり | 46原曲、49メロディ、57音声。音素区間約46分30秒 | unverified | **商用は事前問い合わせ**。法人による発表、モデル配布も事前問い合わせが必要。公開時は『DB制作:おふとんP』 | 曲時間が短く容易と推定 |
| [JVS-MuSiC](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_music) | 童謡の歌声、Melodyneファイル、キー・テンポ等。MIDI・音素ラベルは記載なし | 100人×2曲、約137分（2.3時間） | 0.6GB | **音声は非商用・個人利用等のみ**。商用は問い合わせ。タグのみCC BY-SA 4.0 | 余裕 |
| [JSUT-song](https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song) | 童謡の女声。ダウンロード欄に「HTS-style full context label with duration」、説明欄に歌詞・時間情報は「currently」未収録とあり | 1人、27曲、約25分 | 0.1GB | **非商用・個人利用等のみ**。商用は問い合わせ | 余裕 |
| [GTSinger](https://huggingface.co/datasets/GTSinger/GTSinger) | 歌声、手動音素境界、MusicXML、歌唱技法 | 全体80.59時間、20人、9言語。日本語フォルダは2歌手。日本語のみの時間はunverified | リポジトリ保存量58.4GB | **CC BY-NC-SA 4.0、商用不可** | 日本語フォルダだけ取得すれば扱いやすい。日本語分の容量はunverified |
| [jaCappella](https://huggingface.co/datasets/jaCappella/jaCappella) | 6声部のアカペラ、歌詞付きMusicXML | 50曲、日本語母語話者 | リポジトリ保存量4.2GB | **商用は有料で要相談**。「You may not use any of the data ... for commercial purposes.」 | 可能 |
| [IdolSongsJp](https://huggingface.co/datasets/imprt/idol-songs-jp) | 完成曲、分離音声、歌詞、コード、キー。伴奏と歌の同時学習向け | 15曲、18人 | リポジトリ保存量93.3GB | **非商用研究は無償**。「プロダクトに組み込むなどの商用利用は個別にご相談」。一部の軽微な収益化は無償 | 声と伴奏を1バージョンだけ選ぶ |
| [ENUNU蠱毒](https://github.com/oatsu-gh/enunu_kodoku_singing) | 童謡、音素ラベル、UTAU用UST | 22人、109録音、発声約97分 | unverified | **商用禁止**。モデルによる成果物も対象 | 曲時間から容易と推定 |
| [重音テト UTAU音源](https://kasaneteto.jp/guideline/faq.html) | 曲データではなく合成用の音声ライブラリ | 学習データとしての量はunverified | unverified | AI学習は「個人で楽しむ範囲ならOK」。学習物の配布は禁止 | unverified |
| [Japanese Singing Voice Dataset](https://huggingface.co/datasets/tts-dataset/japanese-singing-voice) | YouTube由来の音声とメタデータ。歌詞・MIDI・音素ラベルなし | 約1,000時間、15,311ファイル | 約73GB（リポジトリ保存量82.5GB） | **CC BY-NC 4.0、商用不可**。配布者自身が著作権は元の権利者にあると記載 | ストリーミングか分割取得 |

その他、OpenVPIの[Re:AIMカタログ](https://huggingface.co/datasets/openvpi/ReAIM)は92データセットに音素・音符アノテーションを追加している。NIT-Song070なども含むが、音声の権利は各元データの条件に従う。

## 2. Phonk・旋律・ハミング

| データ | 内容 | 量 | 容量 | ライセンス・商用利用 | Mac |
|---|---|---|---|---|---|
| [Audio-VAE-Phonk-Dataset](https://huggingface.co/datasets/Prhokbvf556/Audio-VAE-Phonk-Dataset) | YouTubeのPhonkミックスから取得した約4.09秒のモノラル断片。32kHz。歌詞・MIDIなし | 「数百時間」と自称。正確な時間はunverified | 222.8GB | **ライセンス記載なし**。商用可否unverified | 空き257GBの大半を消費。非推奨 |
| [edwixx/phonk-dataset](https://huggingface.co/datasets/edwixx/phonk-dataset) | Phonk音源と説明文。MIDIなし | 11ファイル | 0.288GB | **other**。具体的な条件・出典・商用可否はunverified | 余裕だが動作確認程度 |
| [api2/phonk](https://huggingface.co/datasets/api2/phonk)、[hidan616/phonks](https://huggingface.co/datasets/hidan616/phonks) | api2は150クラスの動画分類用データ。hidan616はWAVと説明用ファイル等 | api2は150分類、hidan616は全241ファイル | リポジトリ保存量は0.88GBと0.76GB | それぞれMIT、Apache 2.0と表示。**元音源の権利説明なし**で、商用可否はunverified | 容量上は可能 |
| [TakeWhatsYours/Phonk_music](https://huggingface.co/datasets/TakeWhatsYours/Phonk_music) | Spotify由来のCSV。BPM、キー等。**音声なし** | Phonk.csvは561行 | リポジトリ全体4.5MB | **なし** | 余裕 |
| [Kaggle EDM Music Genres](https://www.kaggle.com/datasets/sivadithiyan/edm-music-genres) | YouTube由来の3秒断片から抽出した特徴量CSV。Phonkを含む16ジャンル。**音声なし** | Phonkは2,500断片 | 約45〜97MB（Kaggleの一覧と詳細で数値が異なる） | MIT表示。元音源はYouTubeなので商用可否はunverified | 可能 |
| [ryanontheinside Phonk LoRA](https://huggingface.co/ryanontheinside/phonk-acestep1.5-v1) | データセットではなくLoRA。学習データは**合成12曲**と記載 | 2,419秒（約40分）。記載言語に日本語なし | 重み88MB | LoRAのライセンスは`null`。学習音源は公開元リンクなし | 重みの保存は容易。データ自体は入手先不明 |
| [PDMX](https://github.com/pnlong/PDMX) | MusicXML、MIDI等の楽譜。録音音声ではない | 論文で6,250時間、254,077曲（GitHub表記は25万超） | ミラーのアーカイブ約2.18GB | 論文は**商用利用可能**と説明し、CC-BYおよびCC0/Public Domainの表記がある。12.29%に内部ライセンスの矛盾あり | 可能。必要な分だけ手動または自動で音声化 |
| [VocalSet](https://zenodo.org/records/1442513) | 音階、分散和音、ロングトーン、歌唱技法の無伴奏歌声。日本語歌詞やMIDIの付属は確認できず。英語の母音・技法データであり、現行カリキュラムでは使わない | 20人、10.1時間、17技法 | VocalSet1-2.zipは6.0GB | **CC BY 4.0、商用可**と考えられる。[論文用Zenodo記録](https://zenodo.org/records/1492453)はCC BY 4.0で、Re:AIMもデータ本体をCC BY 4.0と記載。データ本体の最新ライセンス表示はunverified | 可能 |
| [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) | MIDI。一部に歌詞。基本配布は音声なし | 176,581ファイル。破損ファイルも数千件 | 全体1.77GB、clean版0.23GB | 配布表示は**CC BY 4.0**。ただし作成者は各MIDIを採譜しておらず、個別楽曲の著作権が残る問題がある | 余裕 |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) | クラシックピアノ音声と高精度同期MIDI | 1,276演奏、198.7時間 | 全体101GB（展開120GB）、MIDIのみ56MB | **CC BY-NC-SA 4.0、商用不可** | MIDIのみなら余裕。音声全体は展開を含め非推奨 |
| [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) | 楽曲音声とジャンル・楽器等のタグ | 55,000曲超 | 508GB、低音質版156GB | メタデータはCC BY-NC-SA 4.0、音声は曲ごと。データセット全体は**非商用研究・学術利用のみ** | 全体は非推奨 |
| [FMA](https://github.com/mdeff/fma) | 楽曲音声とジャンル情報 | 106,574曲、161ジャンル。smallは8,000×30秒 | small 7.2GiB、medium 22GiB、full 879GiB | メタデータCC BY 4.0、音声はアーティストごと。**研究目的**と記載 | smallなら可能 |
| [MLEnd Hums and Whistles](https://www.kaggle.com/datasets/jesusrequena/mlend-hums-and-whistles) | ハミングと口笛、参加者情報。MIDI付属は確認できず | [公式サイト](https://MLEndDatasets.github.io)で約6,000ファイル、8曲、235人 | 16.5GB、サンプル0.25GB | Kaggle上は**Unknown**。商用可否unverified | 可能だがまずサンプル |
| [MIR-QBSH](https://www.music-ir.org/mirex/w/index.php?title=2009:Query_by_Singing/Humming) | 歌声・ハミング、正解MIDI、手動ピッチラベル | 4,431クエリ、48 MIDI（2009年時点） | unverified | unverified | 容量未確認 |

MTG-Jamendoのメタデータ`raw.tsv`を直接検索したところ、「phonk」を含む行は0件だった。類似タグとしてhiphopは2,670曲、funkは1,324曲、trapは64曲ある。FMAにPhonkが含まれるかは、個別メタデータを調べていないためunverified。

## 推奨カリキュラム（商用利用も残す場合）

2027-01-01 15:13 JST に差し替えた段階。詳細は [architecture.md](../architecture.md)。伴奏のパターンモデルと歌唱モデルは別モデルである。段階 1、2、5 は主に伴奏のパターンモデル、段階 3〜4 は歌唱モデルを学習する。既定のスタイルは明るい J-POP 寄りのモンタージェム（参照は Montagem Natsu の特徴だけ）。暗い Phonk はスタイル条件トークンとして残す。調査本文が勧めた「自作 Phonk を明るい伴奏に置き換える」案は採らない。

1. **ループの骨格**：CC0 の Phonk ドラムループと Brazilian funk ループを最初の骨格にする。FMA HoliznaCC0 の Phonk アルバム、Signature Sounds Trap Vault Drum Loops、Freesound の Brazilian Funk Drum Loop と Dark cowbell melody loop。Freesound は学習前に投稿者の生成 AI 設定を確認する。出典は [samples.md](samples.md)。
2. **譜割り**：PDMX はリズムと譜割りの参照に限る。商用側は、`license_conflict` がなく、重複を除き、パブリックドメイン表示か CC0 で、作曲者の著作権切れを確かめられ、J-POP 候補でない曲の、発音の位置だけを使う。条件は [../rights.md](../rights.md)。自作の J-POP 調の楽譜で微調整するかどうかは、つくよみちゃんのみのモデルを評価してから決める。J-POP 候補サブセットは非商用の実験だけに使う。調査は [pdmx-jpop.md](pdmx-jpop.md)。
3. **声の基礎**：Lem と話し声を使う。MIDI ノートに加え、ビブラートやしゃくりを残すため、12平均律からのずれを連続F0として持たせる。未実装で、いまの段階 3 は段階 4 と同じデータを学ぶ。
4. **歌詞とメロディの対応**：商用利用できる楽譜を [つくよみちゃん UTAU 音源](https://tyc.rei-yumesaki.net/material/utau/) でレンダリングする。音源も公式の歌 UST／カラオケも商用利用できる。使うメロディは、自作の楽譜と、公式のつくよみちゃん UST に限る。他人のカバー動画は使わない。モデルは UTAU のやや機械的な音色を拾う。これはボーカロイド系 Phonk の方向に合う。非商用の実験なら、きりたん、おふとんP、GTSinger日本語版、No.7 の音声、RWC を追加できる。ただし別モデルとして分ける。
5. **自作伴奏**：自作の Phonk 伴奏を足す。明るい J-POP 寄りのモンタージェム伴奏（ギターのストローク、ドラム、ベース）も含める。スタイル条件トークンで分ける。MIDI、ステム、BPM、キーも一緒に保存する。

方針では、各段階で前段階のデータを一定割合混ぜ、忘却を抑える。この処理とスタイル条件トークンは未実装。評価用の曲は最初に分けておく。

以前の見積もりでは、PDMX、VocalSet、Lem、PJS、ACV-001を合わせてダウンロードは約13GBだった。VocalSet は現行カリキュラムから外した。選択して処理すれば16GB Macでも前処理できる見込み。追加調査の最小推奨（NIT と No.7 ラベル）を足した容量は、末尾の表を見る。つくよみちゃんレンダリングの容量は曲数次第で、合計に含めていない。

## 注意点

- **商用利用を妨げるデータ**：きりたんは成果物の商用利用も禁止。GTSinger、MAESTRO、MTG-Jamendo、JVS-MuSiC、JSUT-song、jaCappellaなども非商用が基本。おふとんPは法人での発表だけでも事前問い合わせが必要。
- **波音リツ**：商用利用は許可されているが、公開する基盤モデルや転移学習への利用制限がある。カリキュラムの土台には向かない。
- **Phonkの転載データ**：Hugging Faceの表示ライセンスだけでは、YouTube等から集めた音源の権利を確認できない。MITやApache 2.0の表示だけで商用可と判断しない。
- **CC BY-SA**：商用利用はできるが、クレジット表示が必要。改変したデータを共有する場合は同じライセンスで共有する。学習済みモデルへの適用範囲は明確とは限らない。
- 各データごとにライセンス情報を記録し、非商用データを混ぜた実験モデルと、公開・商用候補のモデルを最初から分けるのがよい。

## 主な出典

[PJS論文](https://arxiv.org/html/2006.02959v1) / [JVS-MuSiC論文](https://arxiv.org/html/2001.07044) / [きりたんラベル](https://github.com/mmorise/kiritan_singing) / [きりたん論文](https://www.jstage.jst.go.jp/article/ast/42/3/42_E2074/_article/-char/ja/) / [GTSingerライセンス](https://huggingface.co/datasets/GTSinger/GTSinger/blob/main/dataset_license.md) / [jaCappella利用条件](https://tomohikonakamura.github.io/jaCappella_corpus/) / [Phonk LoRAメタデータ](https://huggingface.co/ryanontheinside/phonk-acestep1.5-v1/blob/main/phonk-v1.metadata.json) / [PDMX論文](https://arxiv.org/html/2409.10831v2) / [Creative Commons BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.en) / [Creative Commons BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.en)

## 電話で読み上げる要約

日本語の歌は、商用利用もできるPJSとLemがあり、楽譜や音の高さの情報も付いています。Phonk専用のデータもありますが、権利関係がはっきりしたものは見つからなかったので、最初にMIDIで音程を学ばせ、次に日本語の歌、最後に自分で作ったPhonkを合わせるのがおすすめです。

---

# J-POP・アニソン・日本語ポップス学習データ調査

調査日：2027-01-01（JST）。以下は同日の追加調査を、要点の表と所見にまとめたもの。リンク、ライセンス、容量、「未確認」の印は調査本文のまま残す。推定値・未確認値は「未確認」と記す。「16GB Mac」はディスク容量と、短い区間ずつ処理する場合の見込みであり、実機での学習測定ではない。

## 結論

- 事前確認なしで商用利用でき、日本語の女性歌声に音高と音素ラベルが付くデータは、今回の範囲では **NIT SONG070 F001** だけだった。ただし童謡31曲・約31.6分で、明るいJ-POPの連続歌唱とは異なる。
- メロディ側では、**No.7のGitHubラベル（MusicXMLと音素ラベル、CC0）** が小さい追加候補になる。音声は非商用なので分けて扱う。
- 明るいJ-POP調の女性歌手による長めの歌声、歌詞付きメロディ、商用利用可能な伴奏ステムが揃った公開データは見つからなかった。女性歌手への録音依頼はしない。2027-01-01 16:12 JST に利用者が決めた。仕上げに歌手の新規録音は使わない。

## 前回調査との関係

- PDMX：商用可能な楽譜データの基礎。クラシック・民謡中心。
- Lem：CC BY 4.0のUTAU録音。日本語部分は音節中心。
- VocalSet：CC BY 4.0の歌唱技法データ。
- PJS：CC BY-SA 4.0だが男性の声。
- ACV-001：CC BY-SA 4.0だが男性の声で、日本語は非母語話者。
- GTSinger、JVS-MuSiC、JSUT-song、jaCappella、MAESTRO、MTG-Jamendo：非商用が基本。

## URLの確認

下記の各データへの主要リンクは、GitHub、Hugging Face、公式配布元などを実際に取得した。特記のないリンクはHTTP 200だった。例外：

- RWCの旧公式サイト `staff.aist.go.jp` はタイムアウト。2026年の再配布条件はDataCiteに登録されたZenodoメタデータとRWC注釈リポジトリで確認した。
- ZenodoのページはHTTP 403だった。RWC、CSD、JSMelのライセンスはDataCiteのDOIメタデータ、または著者のGitHubで確認した。
- Lakh MIDIの公式ページは、ブラウザ相当のUser-AgentではHTTP 406、通常のcurlではHTTP 200だった。

容量は原則10進数（1 GB = 1,000 MB）。「リポジトリ内ファイル合計」は現在のGitツリー上のファイルの合計。

## 公開モデルに使えるか

2027-01-01 16:12 JST の決定。公開モデルは商用利用でき、Hugging Face に置く。学習に使う音源は、商用利用と、学習したモデルの配布の両方を許すものに限る。2027-01-01 16:23 JST に、公開するモデルはつくよみちゃんの声を出す、と決めた。条件は [../rights.md](../rights.md)。

| 音源 | モデル配布 |
|---|---|
| FMA HoliznaCC0、CC0 のループ | 可。CC0 |
| Lem の有機録音 | CC BY 4.0。表示すれば商用も配布も可。キャラクター名 Lem を名乗る場合は別規約 |
| Lem の合成拡張 | CC BY-NC-SA。商用の公開モデルには使わない |
| NIT SONG070 F001 | CC BY 3.0。表示が条件。モデル配布を禁じる文は、調査時点の COPYING には無い |
| PJS | CC BY-SA 4.0。モデルへの継承範囲は、調査でも明確とは限らない |
| つくよみちゃん UTAU 音源 | 公開するモデルは、つくよみちゃんの声を出す。規約の ③ に従う。モデルカード先頭に、公式のクレジット任意テンプレートを置く。こちらによるクレジットは必須。曲を作る利用者のクレジットは任意。声の出典は使った UTAU 音源だけ。PDMX の出典は別に載せる。禁止事項を継承。利用者は、出力が AI で生成されたことを偽ってはならない。成人向け表現はゾーニングすれば可。ジャンル制限と歌詞フィルタは必須にしない。ライセンス欄は `other`。由来部分の改変・再配布には同じ規約。名前にちゃん無しの「つくよみ」や「ボカロ」「ボイロ」を入れない。製品名とモデル名は `PhonkGenerate-JP`。音源はリポジトリに入れない。声質が表に出ない ① は別の道として残し、公開の本線にはしない。詳細は [../rights.md](../rights.md)。コーパスは使っておらず、本文は未読 |
| 重音テト | 学習は個人で楽しむ範囲。学習物の配布は禁止 |
| 波音リツ 歌声データベース | 声質が残らない使い方は原則禁止。モデル配布の条件が別にある |
| おふとんP、御丹宮くるみ、夏目悠李 | モデル配布または商用に事前の問い合わせや許可が要る |
| 雨星サイファ | モデル配布に許可が要る。商用は不可 |

あみたろ系のように、学習は許しても学習物の配布を禁じる条件は、公開モデルに使わない。

## 1. 日本語の歌声

| データ | 内容・量 | 付属情報 | ライセンス・商用・AI学習 | 容量 | 16GB Mac |
|---|---|---|---|---|---|
| [NIT SONG070 F001](https://hts.sp.nitech.ac.jp/?Download)（推奨）。[アーカイブ](https://hts.sp.nitech.ac.jp/archives/2.3/HTS-demo_NIT-SONG070-F001.tar.bz2) | 女性1人（F001、謡子）の童謡。配布物の説明では完全なNIT SONG070 F001の一部。取得アーカイブ内に31曲。48 kHz・16 bitモノラルRAW。合計1,895.3秒、約31.6分（休止を含む実測）。NNSVSのREADMEは30曲と書くが、アーカイブには31ファイル | モノフォンとフルコンテキストの音素ラベル。フルコンテキストラベルにはA4、Gb4などの音名とテンポ。MIDI・MusicXMLは配布アーカイブにない。歌詞はラベルから音素単位で扱える | **CC BY 3.0**。アーカイブ内 `data/COPYING`：「This work is licensed under the Creative Commons Attribution 3.0 license.」著作者表示が条件。商用：可。AI学習：可（CC BYの範囲。ライセンス文にAIという語はない）。歌声モデルの学習用デモとして配布 | 配布ページは97 MB。実際のダウンロードは101.6 MB。アーカイブ内の全ファイルは186.8 MB、音声RAWのみ182.0 MB | 余裕 |
| [波音リツ 歌声データベース](https://drive.google.com/drive/folders/1XA2cm3UyRpAk_BJb1LTytOWrhjsZKbSN)（条件付き）。[規約](https://drive.google.com/file/d/1TgUg5hk9rDf7MXdNFnBoVwOMcWzr3At-/view) | 女性の生歌。VOCALOID・UTAUなどの曲。一部は呪文歌唱。配布フォルダの比較表で、Ver.2は110曲・261分08秒、Normalは50曲・128分31秒、Softは50曲・127分19秒。比較表では、作者自身がSoftについて「歌が凄く下手です」と書いている。最新Ver2.0.2固有の曲数・時間は未確認。旧readmeでは原曲107曲 | 音素ラベル、歌詞付きMusicXML。前回調査ではMIDIも記録 | 独自規約。「甲は、商用・非商用を問わず本データベースの無償かつ非独占的な使用権を乙に許諾します。」公開するソフトウェアやAIモデルで、声質が反映されない形（ベースモデル、転移学習、他データへのファインチューニング）に使うことは原則禁止。例外は、この声質を使ったモデルがそのソフトウェアから公式にリリースされている場合。公開時は「波音リツ」「カノン」のクレジットが必要で、混合学習にも適用。「MIDIファイルの流用、他のDB作成のための楽曲の利用を禁止します。」商用：可。AI学習：可だが上記条件付き。複数の声や汎用モデルの土台には不向き | Ver2.0.2は1.21 GB。Normal 622.3 MB、Soft 582 MB | 1版だけなら余裕 |
| [波音リツ UTAU音源](https://www.canon-voice.com/terms/)（歌声DBとは別） | 合成用のUTAU音声ライブラリ。歌詞付き楽曲と楽譜のペアデータではない。時間数は未確認 | — | 「商用利用可です。 音源の転載、再配布可 原音を加工しての転載、再配布可」。作者本人の[投稿](https://x.com/canon_73/status/1757014566943477986)では、UTAU音源は無断RVC学習も含め基本的に禁止事項がないと説明。規約本文にも商用利用可。商用：可。AI学習：可と考えられる。作者の投稿で確認。同じページに、歌声データベース等の配布物に同梱された規約が優先されるとある。UTAU音源の緩い条件を歌声DBに適用してはいけない | 未確認 | 容量未確認 |
| [御丹宮くるみ](https://onikuru.info/db-download/) | 女性1人。[Qiitaの一覧](https://qiita.com/nakakq/items/74fea8b55d08032d25f9)（二次資料）では著作権切れの楽曲と呪文歌唱、約61分。Re:AIMに収録対象として登録された元データは52分27秒。曲数は公式ページでは未確認 | WAV、MIDI、MusicXML、ラベル、UST | 「(1)本データベースを利用した成果物を商用利用する場合。」は事前問い合わせが必要な場合の一覧にある。法人による成果物の発表、新規データベースの作成も同様。クレジット必須。音声の再頒布不可（ラベル、MIDI、MusicXMLは可）。商用：事前許可が必要。AI学習：ENUNU学習用として配布されているので可。商用モデルへの利用は許可が必要 | 公式ダウンロードファイル `ONIKU_KURUMI_UTAGOE_DB.zip` は1.30 GB（ダウンロードヘッダーで確認） | 余裕。学習前に16 bit・44.1 kHzへの変換が必要と記載 |
| [おふとんP](https://sites.google.com/view/oftn-utagoedb/) | 男性。著作権切れの童謡中心、BPM100前後。商用利用の候補としては優先度が低い。原曲46曲、メロディ49、音声57。音素区間約46分30秒 | MusicXML、MIDI、音素ラベル、UST。96 kHz・24 bitが基本 | 「(1)本データベースを利用した成果物を商用利用する場合。」「(2)法人が本件音声データを商用・非商用問わず利用し、成果物を発表する場合。」音声モデルまたは音声ライブラリを配布する場合も事前問い合わせ。クレジットは『DB制作:おふとんP』。商用：事前許可が必要。AI学習：個人の非商用利用は想定。モデル配布は要問い合わせ | 未確認。96 kHz・24 bitでも1時間未満なので保存は容易と見込まれるが、実測ではない | 見込みは容易 |
| [夏目悠李](https://ksdcm1ng.wixsite.com/njksofficial/enunu-nnsvs)。[規約](https://ksdcm1ng.wixsite.com/njksofficial/%E8%A6%8F%E7%B4%84-rules)、[ラベル](https://github.com/AmanoKei/Natsume_Singing) | 成人男性の生歌。「成人男性の生の歌唱データです」。二次資料ではポップス調。曲数は未確認。Re:AIM登録の元データは1時間20分32秒。二次資料Qiitaでは約48分で、測定範囲が異なる可能性がある | 音声とラベル。GitHubにXMLがある | 「②個人なら非商用利用してもいいよ、ただ事前報告はしてね！」「③個人でも商用利用(何かしらの手段で儲ける)なら許可取ってね！」再配布不可。霧野蒼太名義の曲の二次利用不可。モデル配布時は出力音声の規約を同梱。商用：許可が必要。AI学習：非商用の個人利用は事前報告で可 | NNSVS版ダウンロードファイルは476.2 MB | 余裕 |
| [東北きりたん](https://zunko.jp/kiridev/login.php)・[東北イタコ](https://zunko.jp/itadev/login.php)。[イタコのラベル](https://github.com/mmorise/itako_singing) | どちらもプロの日本人女性声優。きりたん論文では、日本のポップスを中心とする50曲・約57分。二次資料Qiitaではイタコも50曲。Re:AIMに登録されたイタコの元データは24分01秒で、公開範囲全体の時間とは限らない | MIDI、MusicXML、音素ラベル | きりたん、イタコとも「本件音声データを使った成果物については商用目的で利用しないこと。」公開ソフトウェアやサービスへの組み込みは事前承認。公開ラベルも著作権法30条の4の範囲に限られる。イタコのREADME：「本データベースはあくまでも改正著作権法30条の4に定められた範囲での利用に限定されています」。商用：不可。AI学習：非商用研究のみ | 音声はログイン制で未確認。GitHubの音声なしデータはイタコ7.6 MB、きりたん11.4 MB | 音声は録音時間から見て扱える見込み。未実測 |
| [No.7 音声](https://voiceseven.com/7dev/login.php)、[ラベル](https://github.com/mmorise/no7_singing) | 女性声優・小岩井ことりが、このデータベース向けに作詞・作曲して歌った曲。50曲として発表された記事があり、後の二次資料では51曲。Re:AIM登録のノイズ除去版は1時間26分21秒 | GitHubのラベルはMusicXMLとモノフォンラベルのみ。確認した1曲のMusicXML（38.xml）には日本語の歌詞とテンポ150 | ラベル：**CC0**。「## ライセンスはパブリックドメインです．」音声：「非商用に限定して公開しておりますが，有償で商用利用も可能です．」成果物の商用利用も不可。公開ソフトウェア・サービスへの組み込みは事前承認。商用：ラベルは表示上CC0なので可。音声は有償契約が必要。AI学習：ラベルはCC0により可。音声は非商用のみ。二次資料Qiitaには楽曲の著作権は小岩井ことり氏に帰属するとある。GitHubはラベル一式をCC0と明記しているが、商用公開前に製作者へ確認すると安全。公式READMEでは、配布MIDIと実際の歌声にややずれがあると説明 | ラベルのリポジトリ内ファイル合計6.1 MB。音声はログイン制で未確認 | ラベルは余裕 |
| [雨星サイファ 規約](https://parapluie2c56m.wixsite.com/mysite/terms-of-use)、[配布](https://bowlroll.net/file/268697)（配布ページ自体は今回未取得） | 女性歌声。Re:AIM登録の元データは2時間57分55秒。二次資料では旧版が85曲 | 規約上、MIDIファイルが含まれる | 歌声DBは「商用利用はできません。」「本規約は、本データベースから生成されたモデルにも適用されます。モデルから生成された音声のみ商用利用が可能です。」モデル自体の商用利用は避けた方がよい。モデル配布には許可が必要。UTAU音源と既存モデル：「公式サイト内のイラストやUTAUの音声ライブラリと出力後の音声、NNSVS/ENUNUモデル・Diffsingerモデルの出力後の音声のAI学習」は禁止。商用：モデル学習用途としては不可。AI学習：歌声DBは非商用で可 | 未確認 | 未確認 |

NIT SONG070 F001 の注意：童謡なので女性声の基礎には使えるが、136 BPM前後の現代的なJ-POPの歌い方を学ばせる最終データとしては不十分。波音リツ歌声DBを使うなら、最終段階で「波音リツ」という専用の声を作る場合に限る。

## 2. UTAU音源

UTAU音源は各作者が個別に規約を定めており、共通ライセンスはない。通常は音節録音とoto.iniで構成され、楽譜・歌詞付きの連続した歌のコーパスではない。

| 音源 | 内容 | ライセンス | 量・容量・16GB Mac |
|---|---|---|---|
| [重音テト](https://kasaneteto.jp/guideline/faq.html) | 女性キャラクターの合成用音源。歌声データベースとしての時間数は未確認 | AI学習の質問に「個人で楽しむ範囲ならOKです！」「音源の再配布は禁止しておりますので、個人で楽しむ範囲での利用にとどめてください。」「AIなどを使い学習させた物を配布することは禁止」。Synthesizer V専用データとVOICEPEAKのAI学習は禁止。商用：生成音声の商用利用には別条件があるが、学習モデルの配布は禁止。AI学習：個人で楽しむ範囲のみ | 未確認 |
| [欲音ルコ](https://long-sleeper.net/index.php?id=22) | UTAU音源。女性版と男性版がある | 「無断での商用利用は禁止いたします。商用利用の際は必ず、LSに事前問い合わせをお願いいたします。」個人の同人・音楽配信などの収益化には例外がある。商用：原則要問い合わせ。AI学習：このページでは明記なし、未確認 | 未確認 |
| [Yoko Itone](https://utau.fandom.com/wiki/Yoko_Itone) | 検索結果では女性のUTAU音源。取得するとHTTP 403。依頼文の「Yoko」がこの音源を指すかは不明。公式規約、量、容量は未確認 | 未確認 | 未確認 |

VOCALOID製品そのものを使わず、人間の録音から作られた公開コーパスとして、NIT、PJS、Lemが該当する。「VOCALOID-free」という単一のライセンス区分は確認できなかった。

## 3. メロディ・コードの記号データ

| データ | 内容・量 | ライセンス・商用・AI学習 | 容量 | 16GB Mac |
|---|---|---|---|---|
| RWC Music Database: Popular Music。[2026年再配布版](https://zenodo.org/records/18656623)、[注釈](https://github.com/rwc-music/rwc-annotations)、[再配布の論文](https://transactions.ismir.net/articles/10.5334/tismir.326) | ポピュラー音楽100曲。公式メタデータを集計すると、日本語80曲、英語20曲。日本語かつ女性ソロは35曲。ポピュラー100曲の長さの合計は約6.73時間。完成音源、アライン済みMIDI、コード、ビート、テンポ、構造、歌詞、メロディF0など。現在の整理済み注釈にはMIDI、ビート、コード。歌と伴奏を分けたステムの配布は確認できなかった。メタデータに記載されたのはミックス音源 | **CC BY-NC 4.0**。「In 2026, the dataset was released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0 …)」。論文では、企業内研究を含む研究用途のためと説明。旧版の購入条件は公式サイトに接続できず未確認。商用：不可。AI学習：非商用なら可（CC BY-NCの範囲）。内容面では今回最も目標に近い公開データだが、非商用の実験専用 | 公式Zenodoのダウンロード容量は未確認。第三者ミラー [taohu/rwc-pop](https://huggingface.co/datasets/taohu/rwc-pop) はRWC-Pop 100曲が4.24 GBだが、ミラー自体にライセンス表示はない。注釈リポジトリ全体は67.4 MB | RWC-Popだけなら保存・分割処理は可能と見込まれる |
| [anime-song Chord-Dataset](https://github.com/anime-song/Chord-Dataset) | 主にアニソンのコード進行。READMEでは138曲。開始時刻、終了時刻、和音名。音源はYouTubeへのリンクのみ。メロディ、歌詞、楽譜はない | リポジトリは**MIT**。「Permission is hereby granted, free of charge, … to deal in the Software without restriction」。READMEは「コードの表記方法は統一されていません。」元の楽曲の権利処理については説明がない。商用：リポジトリ表示上は可、元楽曲の権利は未確認。AI学習：明記なし | リポジトリ内ファイル合計約0.46 MB | 余裕 |
| JSMel。[パブリックドメイン547曲](https://zenodo.org/records/20078158)、[全960曲・制限付き](https://zenodo.org/records/18955595)、[Mendeley](https://data.mendeley.com/datasets/xhb9nkfwvh/4) | 現代日本で広く知られる歌のメロディ。ジャンル別内訳は未確認。現代J-POP専用ではない。音高と音価の記号データ。音声はなく、歌詞の収録も説明にない | **CC BY-NC 4.0**（DataCiteのメタデータ）。楽曲自体がパブリックドメインでも、データセットは非商用。全960曲版の著作権が残る曲は非商用の学術研究のみ。商用：不可。AI学習：非商用なら可 | Mendeley版は462,426バイト。Zenodo版は未確認 | 余裕 |
| [AnimeTAB](https://github.com/amamiya-yuuko/AnimeTAB)、[論文](https://arxiv.org/abs/2210.03027) | アニメ・ゲーム音楽のフィンガースタイルギター譜。MusicXML。論文では全曲412曲と547クリップ | READMEに「License: CC BY-NC」。商用：不可。AI学習：非商用の範囲。明記はなし | リポジトリ内ファイル合計474.3 MB | 余裕 |
| [POP909](https://github.com/music-x-lab/POP909-Dataset)、[論文](https://arxiv.org/abs/2008.07142) | ポップス909曲のピアノ編曲。MIDIに主旋律、副旋律、ピアノ伴奏。コード、キー、ビート、テンポ付き。歌詞や日本語の歌はない。中国のポップスとして紹介する二次資料があるが、今回読んだ公式READMEと論文要旨には言語の記載はない | リポジトリは**MIT**。「Permission is hereby granted, free of charge, … to deal in the Software without restriction」。商用：表示上は可。ただし元になった既存ポップスの権利をデータ作成者がどこまで許諾できるかは、READMEとLICENSEからは確認できない。AI学習：明記なし。使い方：ポップスの旋律と伴奏の一般的な関係を学ぶ補助。商用候補では権利確認後に使う | `POP909.zip` は23.0 MB。リポジトリ全体は86.6 MB | 余裕 |
| HookTheory。[Sheet Sage](https://github.com/chrisdonahue/sheetsage)、[m-a-p/HookTheory](https://huggingface.co/datasets/m-a-p/HookTheory) | Sheet Sage版はメロディと和音の対応データ50時間。音声なし | Sheet Sage版は**CC BY-NC-SA 3.0**。「we release alongside this system under a CC BY-NC-SA 3.0 license」。m-a-p版は**CC BY-NC 4.0**で、ダウンロードには同意が必要。商用：不可。AI学習：非商用なら可 | Sheet SageのJSONはREADMEで20 MB。m-a-p版は音声を含め現在のファイル合計112.3 GB | JSONのみなら余裕。m-a-p全体はディスク面で非推奨 |
| [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) | 176,581個のMIDI。一部に歌詞。日本語専用の公式サブセットは確認できなかった。日本語曲の件数は未確認 | 「The Lakh MIDI Dataset is distributed with a CC-BY 4.0 license」。収集元は「scraped from publicly-available sources on the internet」。個々の楽曲の権利が解消されたとは書かれていない。商用：表示上は可だが、元楽曲の権利は未確認。AI学習：明記なし | 前回調査では全体1.77 GB、clean版0.23 GB。今回は再計測していない | 余裕 |
| [ChoCo](https://github.com/smashub/choco/blob/main/LICENSE.md) | 複数のコードデータセットの統合。RWC-Popの100曲を含む | 基本はCC BY 4.0で、Chordify Annotator Subjectivity Dataset、Mozart Piano Sonata、Jazz Audio-Aligned Harmony由来のみCC BY-NC-SA 4.0。「Data and code are released under the [Attribution 4.0 International (CC BY 4.0)]…」。RWC本体は2026年にCC BY-NC 4.0で再配布されている。ChoCo経由でRWC由来のコードを使っても、元楽曲まで商用可になるとは判断できない。商用：サブセットごとに確認が必要。AI学習：明記なし | 未確認 | — |
| 「J-POP chord progression dataset」 | この名前で、商用利用可能な標準データセットは特定できなかった。見つかったのは、上記のアニメコードデータ、RWC、および個人が配布・販売する少数のMIDI素材 | 王道進行（IV–V–iii–vi）のような一般的な進行は、自作MIDIとして生成できる | — | — |

## 4. 完成曲・ステム・Hugging Face

| データ | 内容・量 | ライセンス・商用・AI学習 | 容量 | 16GB Mac |
|---|---|---|---|---|
| [IdolSongsJp](https://huggingface.co/datasets/imprt/idol-songs-jp)、[ライセンス](https://huggingface.co/datasets/imprt/idol-songs-jp/resolve/main/LICENSE.md) | 日本のアイドル風15曲。女性グループ8曲、男性グループ7曲。完成音源、歌声、ステム、コード、キー、歌詞 | 「Commercial research use, including incorporation into any commercial product or service, requires prior permission from the copyright holder.」軽微な収益化には限定的な例外。AI学習：伴奏「You may not use instrumental signals (including master recordings and stem tracks) for … Training machine learning models, including music generation models」。歌声は条件付きで可。商用：製品組み込みは要許可 | 現在のファイル合計93.3 GB | 必要な歌声だけを選ぶ。全体の取得は非推奨 |
| [FruitsMusic](https://huggingface.co/datasets/fruits-music/fruits-music) | YouTube上の実際の日本アイドルグループ曲について、誰がいつ何を歌ったかの注釈と歌詞 | ダウンロード時に「I acknowledge that I must not use this corpus for/with generative AIs」への同意が必要。商用：今回はライセンス全文を未確認。AI学習：生成AIには不可 | 0.96 MB | 容量上は余裕だが使用しない |
| [COSIAN](https://yamathcy.github.io/ISMIR2022J-POP/) | 商用J-POP 168曲、女性21人・男性21人の歌唱技法注釈。音声は含まない。ピッチ注釈は非公開 | 「COSIAN may be used only for non-commercial research purposes.」申請制。商用：不可。AI学習：非商用研究の範囲 | 未確認 | — |
| [tts-dataset 日本語歌声](https://huggingface.co/datasets/tts-dataset/japanese-singing-voice)、[歌声分離版](https://huggingface.co/datasets/tts-dataset/japanese-singing-voice-vocal-only) | YouTube由来。元データは約1,000時間、15,311ファイル。楽譜・MIDIなし | **CC BY-NC 4.0**。「This dataset does not own the copyright to the audio files; the copyright remains with the original owners」。分離版も同じライセンス表示で、READMEには本文がなく、手動承認が必要。商用：不可。AI学習：声質変換モデルの学習用として作られているが、非商用のみ。元権利者の権利も残る | 分離版の現在のファイル合計199.6 GB。機械的に取得したAPI値 | 分離版全体は非推奨 |

### 除外または低優先

| データ | 要点 |
|---|---|
| [sukasuka-anime-vocal-dataset](https://huggingface.co/datasets/mio/sukasuka-anime-vocal-dataset) | アニメから抽出した日本語の会話音声。歌声ではない。ライセンスはother。1.53 GB。不使用 |
| [Razer112/NamineRitsu](https://huggingface.co/datasets/Razer112/NamineRitsu) | 第三者による再アップロード。READMEに「This dataset is not mine … simply being reuploaded」。波音リツ歌声DBは転載を制限しているため、公式配布元を使う |
| [CSD](https://github.com/equal-singer/CSD) | 韓国人女性プロ歌手1人による韓国語50曲と英語50曲。2つのキーで計200録音。MIDI、歌詞、音素付き。日本語なし。**CC BY-NC-SA 4.0**：「it is prohibited to be used for commercial purposes」。容量は今回未確認 |
| [ccMixter](https://ccmixter.org/) のRe:AIM収録分 | 日本語は5曲のみで、CC BY 3.0は2曲（元音声の合計約8.4分）、残り3曲はCC BY-NC 3.0。量が少なく、人手の楽譜もない |
| [歌みた情報のMIX練習用音源](https://www.mixreq-site.com/practice-guideline) | MIX練習用。投稿時のクレジット条件のみで、商用利用とAI学習の記載はない。未確認 |
| [Purple Maple Anime Game BGM](https://huggingface.co/datasets/AI-Purple-maple/purplemaple-anime-game-bgm) | アニメ風ゲームBGM 60曲。40曲がCC0、20曲がCC BY 4.0。「commercial & non-commercial use」。143.8 MB。歌、歌声、歌詞はない。伴奏の参考程度 |
| [Japanese Future Funk Dataset](https://huggingface.co/datasets/harpreetsahota/japanese-future-funk-dataset) | CC BYの100曲、717 MBの元MP3を含む。作成者自身が「There is no Japanese city-pop and no verified future funk in this set.」と書いている。J-POP目的では低優先 |
| [Slakh2100](https://github.com/ethman/slakh-generation) | Lakh MIDIから合成した2,100曲、145時間のステム。**CC BY 4.0**表示だが、元はLakh。日本語の歌はなく、今回の歌声目的では低優先。容量は今回未確認 |
| **JSSD** | 音楽・歌声のデータセットとして「JSSD」を特定できなかった。Hugging Faceでも該当なし。URL、内容、ライセンスはすべて未確認 |

## 5. 調査時点のカリキュラム案

メロディ生成と歌声は別のモデルなので、2本の流れを並行させ、最後に統合する、というのが調査時点の案である。

1. **基礎（記号）**：PDMXの `no_license_conflict` で音程、リズム、コードの基礎を学ぶ。
2. **基礎（声）**：LemとVocalSetで音程と発音の基礎を学ぶ。
3. **日本語歌唱**：PJS、ACV-001日本語部分に、**NIT SONG070** を加える。歌手IDを条件として与え、男女の声を区別できるようにする。女性の声を最初から少し含めることで、最終段階での変化を小さくできる。
4. **伴奏（調査本文）**：従来の自作Phonk伴奏を、明るいモンタージェム／J-POP寄りの自作伴奏に置き換える。ギターのストローク、ドラム、ベースを中心にし、MIDI、BPM、キー、コード、ステムを保存する。暗いPhonkも残す場合は、スタイルの条件トークンを分ける。
5. **仕上げ（独立段階を推奨）**：2本に分ける。
   - **明るいメロディ**：No.7のラベルを、上記の権利確認を踏まえて使う。自作の明るい曲を、130〜136 BPM、長調中心、日本語歌詞と音符が1対1に対応する形で作る。王道進行などのコードとギター伴奏も付ける。
   - **女性歌声**：女性歌手への録音依頼はしない。つくよみちゃん UTAU のレンダリングを使う。波音リツを使う場合は、波音リツ専用の最終モデルとして分離する。
6. **統合**：LLMが自然言語から作る曲プランJSONに対し、メロディ、伴奏、女性歌声を合わせて120〜136 BPM程度の明るい曲を生成する。自作曲のJSONから自然言語の説明文を自動生成し、LLM用の対応データにする。

独立した仕上げ段階が有効な理由：現在の商用可能なデータ（PJSの男性声、NITの童謡、PDMXのクラシック中心の楽譜）と、目標の明るい女性J-POPとの差が大きい。歌声とメロディを別々に仕上げれば、片方のデータがもう片方の権利条件に影響しにくい。データが少ない間は、全体の重みを更新するより、低い学習率または歌声側の追加アダプタで仕上げ、前段階のデータを一部混ぜて忘却を抑える。

**非商用の実験系統**は最初から別モデルにする。RWC、東北きりたん・イタコ、No.7の音声はこちらだけで使う。この系統の重みを商用候補の初期値にしない。御丹宮くるみ、おふとんP、夏目悠李を商用に使うなら、事前に許可を得る。

評価用の曲は最初に分ける。評価項目は、日本語の発音、12平均律からの音程のずれ、女性声の一貫性、メロディの明るさ、プロンプトとの一致とする。

### このリポジトリでの採用（調査本文との差分）

上の「調査時点のカリキュラム案」は調査当日の案であり、採用した順ではない。2027-01-01 15:13 JST の採用順は、本文前半の「推奨カリキュラム」である。学習データには J-POP と Phonk の両方を入れる。自作 Phonk 伴奏は置き換えない。明るい J-POP 寄りのモンタージェム伴奏を足し、スタイル条件トークンで分ける。

## 6. 追加ディスク容量

| 構成 | 追加ダウンロード | 内訳 |
|---|---:|---|
| 最小推奨（商用候補） | **約108 MB** | NIT 101.6 MB + No.7ラベル 6.1 MB |
| 最小推奨＋波音リツ専用の声 | **約1.32 GB** | 上記 + 波音リツVer2.0.2 1.21 GB |
| 元楽曲の権利確認が必要なポップス記号データを追加 | 約131 MB | 最小推奨 + POP909.zip 23.0 MB + アニソンコード 0.46 MB |
| 非商用実験：RWC-Pop | 約4.30 GB | 第三者ミラーの音声4.24 GB + RWC注釈全体67.4 MB。公式の音声容量は未確認 |

- NITを展開すると最大186.8 MBになる。圧縮ファイルを残した場合、最小推奨の保存量はNITの圧縮101.6 MB + 展開186.8 MB + No.7 6.1 MB = 約295 MB。
- 前回の基本データ約13 GBに最小推奨を足しても約13.1 GB。波音リツを加えると約14.3 GB。
- 自作録音・伴奏の容量は曲数次第なので合計に含めていない。計算上、48 kHz・16 bit・モノラルは1時間あたり345.6 MB、ステレオはその2倍。
- 学習用に全データをメモリへ載せず、数秒の区間をディスクから読み込む。推奨構成は16GB Macのディスク・メモリのどちらでも余裕がある見込み。
