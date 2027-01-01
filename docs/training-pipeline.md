# 学習パイプライン

実装の置き場と、いま動く範囲。原則は [design-principles.md](design-principles.md)、構成は [architecture.md](architecture.md)、費用は [training-plan.md](training-plan.md)。形式検査は [formal-verification.md](formal-verification.md)。

## いま動くもの

段階 1 の入口は動く。

- `python3 -m pipeline download-stage1 --root data` は、FMA の HoliznaCC0 アルバム 5 曲を取り、台帳に URL、ライセンス、SHA-256 を書く。同じファイルがあれば取り直さない。
- `python3 -m pipeline train-stage1 --root data` は、その音声を 16 ステップの格子にし、次のステップを当てる小さなモデルを学習する。
- `python3 -m pipeline smoke-stage1` は、自作の短いループで学習と再開を確かめる。検査もこれを回す。
- `python3 -m pipeline download-lem-meta --root data` は、Lem の LICENSE と RIGHTS.md だけを取る。

2027-01-01 に手元で、FMA の 5 曲を取り、CPU で 8 ステップ学習した。損失は 0.696 から 0.594 になった。これは煙試験であり、段階 1 の合格測定ではない。パラメータ数は 13,443。音響モデルの約 50M とは別物である。

## 取れなかった段階 1 の音源

| 音源 | 理由 |
|---|---|
| Signature Sounds Trap Vault Drum Loops | 無料の商品だが、配布ファイルの直リンクがページから取れない。購入手続きは自動化していない |
| Freesound 884930 | ダウンロードがログインへ転送される。生成 AI の学習設定も、ログイン前のページでは確認できなかった |
| Freesound 684852 | 同上 |

取れなかったものは台帳に `blocked` と理由を残す。学習には使っていない。

FMA の 5 曲はアルバム全体の CC0 音源であり、ドラムだけのループではない。段階 1 の骨格として、先頭を格子にしている。テンポ推定はしていない。

## まだ骨組みのもの

- PDMX の書庫取得（`download-pdmx`）と、CSV の矛盾除去・重複除去・J-POP 候補の非商用送り。約 1.6GB の書庫は、この作業では取っていない。
- Lem の音声本体。権利文書だけ取った。
- つくよみちゃんのレンダリング。UST からラベルを書くところまで。WAV は作らない。理由は下。
- 音響モデルの学習入口、費用上限、チェックポイント、safetensors 書き出し。合成バッチでの確認用。本学習は起動していない。
- MLX への載せ替え。この Linux 環境に MLX は無い。

## つくよみちゃんのレンダリング

OpenUtau を選ぶ。Linux で動き、UST と MusicXML を読める。2027-01-01 の公式配布は AppImage と tar.gz で、画面なしの公式 CLI は見当たらなかった。そのため `pipeline/render_tsukuyomi.py` の `render_wav` は TODO で止まる。権利がはっきりしない楽譜は、ラベル作成の時点で拒否する。

音源の zip は https://tyc.rei-yumesaki.net/files/voice/tyc-utau.zip にある。この作業では取得していない。

## Modal での段階 1

トークンがある手元でだけ実行する。この作業では Modal を起動していない。

```bash
modal run pipeline/modal_app.py --action prepare-stage1
modal run pipeline/modal_app.py --action stage1-smoke
```

商用 Volume の名前は `phonkgenerate-commercial`。非商用 Volume の名前は `phonkgenerate-noncommercial`。段階 1 は商用 Volume だけを使う。本学習の A100 ジョブは、この入口に含めていない。

## 手元の段階 1

```bash
python3 -m pipeline download-stage1 --root data
python3 -m pipeline train-stage1 --root data --steps 8
```

`data/` は git に入れない。
