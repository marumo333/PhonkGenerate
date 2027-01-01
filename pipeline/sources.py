"""段階 1 と、あとで使うデータの取得先。文書の URL を正とする。"""
from __future__ import annotations

# FMA のアルバムページから 2027-01-01 に読んだ fileUrl。曲は CC0。
FMA_TRACKS = [
    {
        "id": "fma-only-human",
        "title": "ONLY HUMAN",
        "url": "https://files.freemusicarchive.org/storage-freemusicarchive-org/tracks/M6MKtfnlAnG7z5uPWmlvc2U2rWtcF1HQBp3cQcqZ.mp3",
        "page": "https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/only-human/",
        "license": "CC0-1.0",
    },
    {
        "id": "fma-re-adusjtment",
        "title": "Re Adusjtment",
        "url": "https://files.freemusicarchive.org/storage-freemusicarchive-org/tracks/rx2RMiReA4ESDaVvxdzbeIPowLcyK1bxhhL2s7Pg.mp3",
        "page": "https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/re-adusjtment/",
        "license": "CC0-1.0",
    },
    {
        "id": "fma-pantheon",
        "title": "Pantheon",
        "url": "https://files.freemusicarchive.org/storage-freemusicarchive-org/tracks/15yiCDxLujj0mWw7LZHHsSxb33E1qfdAHyzoTqPB.mp3",
        "page": "https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/pantheon/",
        "license": "CC0-1.0",
    },
    {
        "id": "fma-phonk-remix",
        "title": "Phonk Remix",
        "url": "https://files.freemusicarchive.org/storage-freemusicarchive-org/tracks/QO9oU2v7nw6P5fgYRO5ORPKLnygxqRHyqs9cKXPK.mp3",
        "page": "https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/phonk-remix/",
        "license": "CC0-1.0",
    },
    {
        "id": "fma-phonk-ish",
        "title": "Phonk ish",
        "url": "https://files.freemusicarchive.org/storage-freemusicarchive-org/tracks/RLX0u2cmWIjC0KerQHMzbWSILeGhWLIkxWorpbeQ.mp3",
        "page": "https://freemusicarchive.org/music/holiznacc0/phonk-aura-farming/phonk-ish/",
        "license": "CC0-1.0",
    },
]

# 2027-01-01 に商品 JSON を読んだ。digitalGoods に zip 名はあるが、公開の直リンクは 404 または 403。
BLOCKED_SOURCES = [
    {
        "id": "signature-trap-vault-drum-loops",
        "url": "https://signaturesounds.org/store/p/trap-vault-drum-loops-free-download-cc0-wav-sample-pack-",
        "license": "CC0-1.0",
        "reason": "CC0 の無料商品。配布 zip の直リンクは無く、取得には無料の購入手続きが要る。手続きは自動化していない。",
    },
]

# 段階 1 の検索語。CC0 と長さの絞り込みは取得側で付ける。
STAGE1_QUERIES = [
    "phonk drum loop",
    "drift phonk",
    "brazilian phonk",
    "funk carioca",
    "baile funk",
    "montagem",
    "cowbell loop",
    "808 loop",
    "phonk cowbell",
    "brazilian funk drum loop",
]
# 商用に入れる Freesound ループの上限。200〜400 のあいだ。
FREESOUND_LOOP_CAP = 300

# ページは CC0。生成 AI の設定は公開 HTML に無く、APIv2 の鍵が要る。
FREESOUND_SOUNDS = [
    {
        "id": "freesound-884930",
        "sound_id": 884930,
        "url": "https://freesound.org/people/uesdmy/sounds/884930/",
        "license": "CC0-1.0",
    },
    {
        "id": "freesound-684852",
        "sound_id": 684852,
        "url": "https://freesound.org/people/h3rb4/sounds/684852/",
        "license": "CC0-1.0",
    },
]

PDMX_ARCHIVE = {
    "id": "pdmx-openmusic-tar",
    "url": "https://huggingface.co/datasets/openmusic/pdmx/resolve/main/PDMX.tar.gz",
    "page": "https://huggingface.co/datasets/openmusic/pdmx",
    "license": "public-domain",
    "sha256": "19b2b4761c52b4c6059d7e3a3d25067196765c3b28c16e644c75ec8f0cb6a175",
    "note": "Hugging Face のミラー。README の SHA256。Zenodo 最新は取得時に 403 だった、と調査文書にある。",
}

LEM_META = [
    {
        "id": "lem-license",
        "url": "https://huggingface.co/datasets/wik-wav/lem-singing-corpus/resolve/main/LICENSE",
        "license": "CC-BY-4.0",
    },
    {
        "id": "lem-rights",
        "url": "https://huggingface.co/datasets/wik-wav/lem-singing-corpus/resolve/main/RIGHTS.md",
        "license": "CC-BY-4.0",
    },
]

TSUKUYOMI_ZIP = {
    "id": "tsukuyomi-utau",
    "url": "https://tyc.rei-yumesaki.net/files/voice/tyc-utau.zip",
    "page": "https://tyc.rei-yumesaki.net/material/utau/",
    "terms": "https://tyc.rei-yumesaki.net/material/utau/terms/",
    "license": "tsukuyomi-utau-terms",
    "sha256": "50dfc445c8fb65c441c56f47c038c54d48ce6aeacd5d0b783b854ed10c3701b3",
    "bytes": 382922630,
    "redistribution": "forbidden",
    "note": "商用利用は可。再配布は、公式が落ちて連絡も半年取れない場合を除き、メール相談が要る。リポジトリには入れない。公開するモデルはつくよみちゃんの声を出す。モデルカード先頭の公式テンプレートと、規約の継承が条件。",
}
