"""CUDA graph を使う学習ステップ。

reduce-overhead は出力バッファを次の呼び出しで上書きする。
反復の先頭で step を区切り、後の呼び出しまで残す出力は複製する。
"""
from __future__ import annotations

import torch

COMPILE_MODE = "reduce-overhead"


def mark_step_begin() -> None:
    marker = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    if marker is not None:
        marker()


def clone_tree(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    return value


def maybe_compile(module, *, enabled: bool):
    if not enabled:
        return module
    return torch.compile(module, mode=COMPILE_MODE)
