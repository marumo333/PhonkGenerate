"""音響モデルの学習データが揃っているか。足りないものは名前で返す。"""
from __future__ import annotations

from pathlib import Path


def acoustic_missing(root: Path) -> list[str]:
    missing = []
    scores = list((root / "commercial" / "stage2" / "scores").glob("*.ust")) if (root / "commercial" / "stage2" / "scores").exists() else []
    pdmx = root / "archives" / "PDMX.tar.gz"
    notes = root / "commercial" / "stage2" / "pdmx-notes.jsonl"
    if not scores:
        missing.append("段階 2: 自作の J-POP コード進行の楽譜が commercial/stage2/scores に無い")
    if not pdmx.exists():
        missing.append("段階 2: PDMX の書庫 archives/PDMX.tar.gz が無い")
    if not notes.exists():
        missing.append("段階 2: PDMX のリズムと音符の参照 commercial/stage2/pdmx-notes.jsonl が無い")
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
