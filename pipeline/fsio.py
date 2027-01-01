"""途中で切れたファイルを残さない書き込み。同じディレクトリの一時ファイルから置き換える。"""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(dest: Path):
    """書き込み先の一時パスを渡し、成功したときだけ dest へ置き換える。拡張子は保つ。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".part-", suffix=dest.suffix, dir=dest.parent)
    os.close(handle)
    part = Path(name)
    try:
        yield part
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def atomic_write_bytes(dest: Path, payload: bytes) -> None:
    with atomic_path(dest) as part:
        part.write_bytes(payload)


def atomic_write_text(dest: Path, text: str) -> None:
    with atomic_path(dest) as part:
        part.write_text(text, encoding="utf-8")


def atomic_write_json(dest: Path, payload) -> None:
    atomic_write_text(dest, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def atomic_torch_save(payload, dest: Path) -> None:
    import torch

    with atomic_path(dest) as part:
        torch.save(payload, part)


def atomic_savez(dest: Path, **arrays) -> None:
    import numpy as np

    with atomic_path(dest) as part:
        np.savez(part, **arrays)
