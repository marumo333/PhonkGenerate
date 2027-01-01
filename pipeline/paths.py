"""Volume 上の置き場。乾式と本番で、重みと学習の状態を分ける。

費用の台帳は共通にする。乾式の費用も上限に数えるためである。
学習の状態は `train/` と `train-dry/` に置き、台帳とは別のファイルにする。
台帳の書き手は外側の CPU だけ、状態の書き手は学習の関数だけになる。
"""
from __future__ import annotations

from pathlib import Path


def train_dir(root: Path, *, dry_run: bool = False) -> Path:
    return Path(root) / ("train-dry" if dry_run else "train")


def progress_path(root: Path, *, dry_run: bool = False) -> Path:
    return train_dir(root, dry_run=dry_run) / "progress.json"


def passed_path(root: Path, *, dry_run: bool) -> Path:
    """合格した段階の記録。外側だけが書く。"""
    return train_dir(root, dry_run=dry_run) / "passed.json"


def pdmx_grids_path(root: Path) -> Path:
    """PDMX の商用の曲から取ったリズムの格子。発音の位置だけが入る。"""
    return Path(root) / "commercial" / "stage2" / "pdmx-grids.npz"


def cost_ledger_path(root: Path) -> Path:
    return Path(root) / "production" / "ledger.json"
