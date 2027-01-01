---
license: other
license_name: phonkgenerate-jp-terms
language:
- ja
---

```
本ソフトウェアの音声合成には、フリー素材キャラクター「つくよみちゃん」（© Rei Yumesaki）が無料公開している音声データを使用しています。
■つくよみちゃんUTAU音源（CV.夢前黎）
https://tyc.rei-yumesaki.net/material/utau/

【禁止事項】
出力した音声を次の目的で使用することを禁止します。
■人を批判・攻撃すること。（「批判・攻撃」の定義は、つくよみちゃんキャラクターライセンス https://tyc.rei-yumesaki.net/about/terms/#condition3 に準じます）
■特定の政治的立場・宗教・思想への賛同または反対を呼びかけること。
■刺激の強い表現をゾーニングなしで公開すること。
■他者に対して二次利用を許可する形で公開すること。（出力した音声を素材として配布・販売する、出力した音声を用いて新たな音声合成ソフト類を作り他者に使用させるなど、つくよみちゃん（CV.夢前黎）の声質を他者が利用できるようにする行為全般を含みます）
■PhonkGenerate-JP本体の利用規約に違反すること。

【クレジット表記について】
PhonkGenerate-JP本体と、PhonkGenerate-JPに付属するつくよみちゃんの話者モデルについては、クレジット表記を行っていただくかどうかは任意です。
▼記載していただける場合の例▼
PhonkGenerate-JP:つくよみちゃん
音声だけでなく、つくよみちゃんのキャラクターデザインや商標をご利用になる場合は、つくよみちゃんキャラクターライセンスに従ってクレジット表記をお願いいたします。
https://tyc.rei-yumesaki.net/about/terms/

【商用利用について】
個人・法人問わず、商用利用に制限はありません。
```

```
出力が AI で生成されたことを偽ってはならない。人が歌ったと称すること、AI を使わずに作曲したと称することを含む。
```

# PhonkGenerate-JP

これは公開前の下書き。重みはまだ公開していない。日本語の依頼から、日本語の歌声入りのフォンクを作るモデル。

## 使用条件

上の禁止事項と、出力が AI で生成されたことを偽らない義務を引き継ぐ。改変と再配布をする場合、つくよみちゃん UTAU 音源に由来する部分は、つくよみちゃん UTAU 音源の利用規約（https://tyc.rei-yumesaki.net/material/utau/terms/ ）に従う。この義務は派生にも及ぶ。

## 学習に使ったデータの出典

```
PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing
Phillip Long, Zachary Novack, Julian McAuley, Taylor Berg-Kirkpatrick
CC BY 4.0 https://doi.org/10.5281/zenodo.15571083
発音の位置だけを取り出して使った。
```
