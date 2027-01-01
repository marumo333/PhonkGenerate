"""音響モデルの学習データが揃っているか。足りないものは名前で返す。"""
from __future__ import annotations

from pathlib import Path


def acoustic_missing(root: Path) -> list[str]:
    missing = []
    directory = root / "commercial" / "singing-scores"
    if not (directory.exists() and list(directory.glob("*.ust"))):
        missing.append("段階 3: 自作の歌唱楽譜が commercial/singing-scores に無い")
    renders = list((root / "commercial" / "renders").glob("**/*.labels.json")) if (root / "commercial" / "renders").exists() else []
    bank = root / "commercial" / "tsukuyomi"
    if not bank.exists():
        missing.append("段階 3: つくよみちゃん UTAU 音源が commercial/tsukuyomi に無い")
    if not renders:
        missing.append("段階 3: 自作楽譜のつくよみちゃんレンダリングと labels.json が無い")
    mels = list((root / "commercial" / "acoustic").glob("**/*.npz")) if (root / "commercial" / "acoustic").exists() else []
    if not mels:
        missing.append("段階 3: 音素・音高・長さ・メルの組 commercial/acoustic が無い")
    return missing
