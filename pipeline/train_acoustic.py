"""音響モデルの学習入口。本学習はここでは起動しない。"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from pipeline.acoustic import RegressionAcoustic, count_params
from pipeline.cost import CAP_USD, allow_step
from pipeline.curriculum import finetune_allowed
from pipeline.rights import assert_commercial_clean


def synthetic_batch(batch: int, frames: int, n_ph: int, device: str):
    ph = torch.randint(1, 200, (batch, n_ph), device=device)
    pitch = torch.randint(48, 84, (batch, n_ph), device=device)
    dur = torch.full((batch, n_ph), frames // n_ph, dtype=torch.long, device=device)
    dur[:, : frames % n_ph] += 1
    mel = torch.randn(batch, frames, 128, device=device)
    return ph, pitch, dur, mel


def train_acoustic(
    out_dir: Path,
    *,
    steps: int,
    sec_per_step: float,
    batch: int = 2,
    frames: int = 32,
    n_ph: int = 8,
    resume: Path | None = None,
    manifest_items: list[dict] | None = None,
    finetune: bool = False,
    gate: dict | None = None,
) -> dict:
    """費用上限と権利と微調整ゲートを見てから、合成バッチで数ステップ回す。

    本物の歌声データでの本学習は、この関数の呼び出し側が別途行う。ここは入口の確認用。
    """
    if manifest_items is not None:
        assert_commercial_clean(manifest_items)
    if finetune:
        gate = gate or {}
        if not finetune_allowed(
            tsukuyomi_trained=bool(gate.get("tsukuyomi_trained")),
            evaluated=bool(gate.get("evaluated")),
            decision=gate.get("decision"),
        ):
            raise RuntimeError("微調整は、つくよみちゃんのみの評価と go の決定のあと")
    device = "cpu"
    model = RegressionAcoustic().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    start = 0
    if resume and resume.exists():
        payload = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["step"])
    ran = 0
    stopped = False
    last_loss = None
    model.train()
    for step in range(start, steps):
        if not allow_step(step, sec_per_step, CAP_USD):
            stopped = True
            break
        ph, pitch, dur, mel = synthetic_batch(batch, frames, n_ph, device)
        optimizer.zero_grad(set_to_none=True)
        pred, dur_hat, pitch_hat = model(ph, pitch, dur, frames)
        loss = F.l1_loss(pred, mel) + 0.1 * F.mse_loss(dur_hat, dur.float()) + 0.1 * F.mse_loss(pitch_hat, pitch.float())
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())
        ran += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "acoustic.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": start + ran}, checkpoint)
    report = {
        "params": count_params(model),
        "steps_ran": ran,
        "stopped_for_cap": stopped,
        "loss_last": last_loss,
        "checkpoint": str(checkpoint),
        "note": "合成バッチ。本学習ではない。",
    }
    (out_dir / "acoustic-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def export_safetensors(checkpoint: Path, dest: Path) -> None:
    """safetensors へ書き出す。MLX 側で同じ構造に載せる前提。"""
    try:
        from safetensors.torch import save_file
    except ImportError as error:
        raise RuntimeError("safetensors が入っていない") from error
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tensors = {key: value.detach().cpu().contiguous() for key, value in payload["model"].items()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dest))
