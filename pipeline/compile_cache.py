"""Inductor と Triton のコンパイル結果を Volume に残す。"""
from __future__ import annotations

import os
from pathlib import Path


def enable_compile_cache(root: Path) -> dict:
    cache = root / "production" / "compile-cache"
    inductor = cache / "inductor"
    triton = cache / "triton"
    inductor.mkdir(parents=True, exist_ok=True)
    triton.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor)
    os.environ["TRITON_CACHE_DIR"] = str(triton)
    return {"inductor": str(inductor), "triton": str(triton)}
