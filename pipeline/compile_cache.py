"""Inductor と Triton のコンパイル結果を Volume に残す。

キャッシュの鍵は GPU の計算能力ごとに分かれる。A100 の結果は L40S や A10 では使えない。
"""
from __future__ import annotations

import os
from pathlib import Path


def cache_arch_tag(capability: tuple[int, int] | None) -> str:
    if capability is None:
        return "cpu"
    return f"sm{capability[0]}{capability[1]}"


def current_arch_tag() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return cache_arch_tag(torch.cuda.get_device_capability())
    except Exception:
        return "cpu"
    return "cpu"


def enable_compile_cache(root: Path, *, arch: str | None = None) -> dict:
    tag = arch or current_arch_tag()
    cache = root / "production" / "compile-cache" / tag
    inductor = cache / "inductor"
    triton = cache / "triton"
    inductor.mkdir(parents=True, exist_ok=True)
    triton.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor)
    os.environ["TRITON_CACHE_DIR"] = str(triton)
    return {"arch": tag, "inductor": str(inductor), "triton": str(triton)}
