"""A100 向けの学習設定。モデルの幅と層数は変えない。

重みは fp32 のまま持ち、計算だけ bf16 にする。bf16 では損失のスケールは使わない。
"""
from __future__ import annotations

import torch
from torch import nn

BEAT_COMPILE_MODES = ("max-autotune", "reduce-overhead")


def enable_cuda_math() -> dict:
    """TF32 と、使える範囲の SDPA を入れる。"""
    report = {"tf32": False, "flash_sdp": False, "mem_efficient_sdp": False}
    if not torch.cuda.is_available():
        return report
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    report["tf32"] = True
    report["flash_sdp"] = bool(torch.backends.cuda.flash_sdp_enabled())
    report["mem_efficient_sdp"] = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    return report


def make_adamw(parameters, *, lr: float, fused: bool, betas: tuple[float, float] = (0.9, 0.999)) -> torch.optim.AdamW:
    if fused and torch.cuda.is_available():
        return torch.optim.AdamW(parameters, lr=lr, betas=betas, fused=True)
    return torch.optim.AdamW(parameters, lr=lr, betas=betas)


def autocast_bf16(enabled: bool):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled and torch.cuda.is_available())


def apply_channels_last_conv(model: nn.Module) -> int:
    """Conv1d には 4 次元の channels-last が無い。対象が無ければ 0 を返す。"""
    changed = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.to(memory_format=torch.channels_last)
            changed += 1
    return changed
