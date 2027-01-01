"""段階 1。ループ格子の次ステップを当てる小さなモデル。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pipeline.cost import CAP_USD, allow_step, cost_usd
from pipeline.fsio import atomic_torch_save
from pipeline.loops import BANDS, STEPS, decode_mono, make_fixture_loops, onset_grid
from pipeline.rights import COMMERCIAL, assert_commercial_clean


class LoopPatternModel(nn.Module):
    """段階 1 の骨格用。音響モデルの 50M とは別物で、格子だけを学ぶ。"""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(BANDS, hidden, batch_first=True)
        self.out = nn.Linear(hidden, BANDS)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(grid)
        return self.out(hidden)


def grids_from_audio(paths: list[Path], bpms: list[float | None] | None = None) -> np.ndarray:
    bpms = bpms or [None] * len(paths)
    grids = [onset_grid(decode_mono(path), bpm=bpm) for path, bpm in zip(paths, bpms)]
    return np.stack(grids)


def checkpoint_step(path: Path) -> int:
    """重みに記録した学習済みステップ。重みが無ければ 0。中断後はこの値から続ける。"""
    if not path.exists():
        return 0
    return int(torch.load(path, map_location="cpu", weights_only=True)["step"])


def train_stage1(
    audio_paths: list[Path],
    out_dir: Path,
    *,
    steps: int = 20,
    seed: int = 0,
    resume: Path | None = None,
    sec_per_step_for_cap: float | None = None,
    manifest_items: list[dict] | None = None,
    device: str | None = None,
    grids: np.ndarray | None = None,
) -> dict:
    if manifest_items is not None:
        assert_commercial_clean(manifest_items)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if grids is None:
        grids = grids_from_audio(audio_paths)
    # 入力は最後のステップを除き、目標は 1 つずらす。
    inputs = torch.tensor(grids[:, :-1, :], dtype=torch.float32, device=device)
    targets = torch.tensor(grids[:, 1:, :], dtype=torch.float32, device=device)
    model = LoopPatternModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    start = 0
    if resume and resume.exists():
        payload = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["step"])
    losses = []
    stopped_for_cap = False
    model.train()
    for step in range(start, steps):
        if sec_per_step_for_cap is not None and not allow_step(step, sec_per_step_for_cap, CAP_USD):
            stopped_for_cap = True
            break
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        loss = nn.functional.binary_cross_entropy_with_logits(prediction, targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "stage1.pt"
    atomic_torch_save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": start + len(losses)},
        checkpoint,
    )
    report = {
        "stage": 1,
        "steps_ran": len(losses),
        "start_step": start,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "checkpoint": str(checkpoint),
        "stopped_for_cap": stopped_for_cap,
        "projected_cost_usd": None
        if sec_per_step_for_cap is None
        else cost_usd(start + len(losses), sec_per_step_for_cap),
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "split": COMMERCIAL,
    }
    (out_dir / "stage1-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def smoke(root: Path) -> dict:
    fixture = root / "fixture"
    paths = make_fixture_loops(fixture)
    first = train_stage1(paths, root / "smoke", steps=12, seed=0)
    second = train_stage1(paths, root / "smoke", steps=16, seed=0, resume=root / "smoke" / "stage1.pt")
    if first["loss_last"] is None or second["loss_last"] is None:
        raise RuntimeError("段階 1 の煙試験が損失を出せなかった")
    if second["start_step"] != 12:
        raise RuntimeError("チェックポイントから再開できていない")
    return {"first": first, "resumed": second}
