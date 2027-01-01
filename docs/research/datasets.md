# 日本語歌声・Phonk学習データ調査

Phonk専用のデータはいくつかあるが、権利が明確でMIDIや音素ラベルも付いたものは見つからなかった。商用も視野に入れるなら、日本語歌声はPJSとLem、音程はPDMXとVocalSetを中心にし、Phonkは自作曲を足す構成が最も安全。表中の「unverified」は一次資料で確認できなかった項目。「Mac」欄は保存・数秒単位の前処理についての見積もりで、実機での測定ではない。16GBでの本格的な学習可否を示すものではない。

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
| [VocalSet](https://zenodo.org/records/1442513) | 音階、分散和音、ロングトーン、歌唱技法の無伴奏歌声。日本語歌詞やMIDIの付属は確認できず | 20人、10.1時間、17技法 | VocalSet1-2.zipは6.0GB | **CC BY 4.0、商用可**と考えられる。[論文用Zenodo記録](https://zenodo.org/records/1492453)はCC BY 4.0で、Re:AIMもデータ本体をCC BY 4.0と記載。データ本体の最新ライセンス表示はunverified | 可能 |
| [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) | MIDI。一部に歌詞。基本配布は音声なし | 176,581ファイル。破損ファイルも数千件 | 全体1.77GB、clean版0.23GB | 配布表示は**CC BY 4.0**。ただし作成者は各MIDIを採譜しておらず、個別楽曲の著作権が残る問題がある | 余裕 |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) | クラシックピアノ音声と高精度同期MIDI | 1,276演奏、198.7時間 | 全体101GB（展開120GB）、MIDIのみ56MB | **CC BY-NC-SA 4.0、商用不可** | MIDIのみなら余裕。音声全体は展開を含め非推奨 |
| [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) | 楽曲音声とジャンル・楽器等のタグ | 55,000曲超 | 508GB、低音質版156GB | メタデータはCC BY-NC-SA 4.0、音声は曲ごと。データセット全体は**非商用研究・学術利用のみ** | 全体は非推奨 |
| [FMA](https://github.com/mdeff/fma) | 楽曲音声とジャンル情報 | 106,574曲、161ジャンル。smallは8,000×30秒 | small 7.2GiB、medium 22GiB、full 879GiB | メタデータCC BY 4.0、音声はアーティストごと。**研究目的**と記載 | smallなら可能 |
| [MLEnd Hums and Whistles](https://www.kaggle.com/datasets/jesusrequena/mlend-hums-and-whistles) | ハミングと口笛、参加者情報。MIDI付属は確認できず | [公式サイト](https://MLEndDatasets.github.io)で約6,000ファイル、8曲、235人 | 16.5GB、サンプル0.25GB | Kaggle上は**Unknown**。商用可否unverified | 可能だがまずサンプル |
| [MIR-QBSH](https://www.music-ir.org/mirex/w/index.php?title=2009:Query_by_Singing/Humming) | 歌声・ハミング、正解MIDI、手動ピッチラベル | 4,431クエリ、48 MIDI（2009年時点） | unverified | unverified | 容量未確認 |

MTG-Jamendoのメタデータ`raw.tsv`を直接検索したところ、「phonk」を含む行は0件だった。類似タグとしてhiphopは2,670曲、funkは1,324曲、trapは64曲ある。FMAにPhonkが含まれるかは、個別メタデータを調べていないためunverified。

## 推奨カリキュラム（商用利用も残す場合）

1. **音程とリズムの基礎**：PDMXの`no_license_conflict`から単旋律を抽出し、音階・シンセ音・自作のカウベル音と808でレンダリングする。入力条件はMIDIノート番号（`69 + 12 × log2(f / 440)`）にする。これはすべて自前でラベルを確定できる。
2. **声の音程と発音**：LemとVocalSetを加える。MIDIノートに加え、ビブラートやしゃくりを残すため、12平均律からのずれを連続F0として持たせる。
3. **日本語の歌**：PJSを中心にし、補助としてACV-001の日本語部分を使う。非商用の実験なら、きりたん、おふとんP、GTSinger日本語版を追加できる。ただし別モデルとして分ける。
4. **Phonk伴奏**：権利を持つ自作曲、または学習利用を明示的に許可された音源をDAWで作る。MIDI、ステム、BPM、キーも一緒に保存する。伴奏のみを歌とは別の条件トークンで学習させる。
5. **統合**：権利上ミックスに使える日本語歌声と自作Phonk伴奏を、テンポと調を合わせて重ねる。PJSはCC BY-SA 4.0なので、データとして再配布する場合はその条件を守る。各段階で前段階のデータを一定割合混ぜ、忘却を抑える。評価用の曲は最初に分けておく。

PDMX、VocalSet、Lem、PJS、ACV-001を合わせてもダウンロードは約13GBで、選択して処理すれば16GB Macでも前処理できる見込み。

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
