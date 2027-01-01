"""音響の学習順。先に下書きだけを学び、凍結してから拡散だけを学ぶ。"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from pipeline.diffusion import DIFFUSION_STEPS, ShallowDiffusionAcoustic

DRAFT_STEP_BUDGET = 100_000
DIFFUSION_STEP_BUDGET = 400_000
# 頭打ちは数千ステップの窓で見る。最低ステップより前には打ち切らない。
PLATEAU_WINDOW = 2000
PLATEAU_MIN_STEPS = 20_000
PLATEAU_REL = 0.01


def acoustic_phase_allowed(phase: str, *, draft_done: bool) -> bool:
    if phase == "draft":
        return True
    if phase == "diffusion":
        return bool(draft_done)
    return False


def next_acoustic_phase(state: dict) -> str:
    if not state.get("draft_done"):
        return "draft"
    return "diffusion"


def resume_phase_step(ledger: dict, phase: str) -> int:
    acoustic = ledger.get("acoustic") or {}
    if phase == "draft":
        return int(acoustic.get("draft_steps", 0))
    return int(acoustic.get("diffusion_steps", 0))


def freeze_draft(model: ShallowDiffusionAcoustic) -> None:
    model.draft.eval()
    for parameter in model.draft.parameters():
        parameter.requires_grad = False


def draft_loss(model: ShallowDiffusionAcoustic, batch) -> torch.Tensor:
    from pipeline.compile_step import clone_tree

    ph, pitch, dur, mel = batch
    draft, dur_hat, pitch_hat = clone_tree(model.draft_mel(ph, pitch, dur, mel.size(1)))
    return F.l1_loss(draft, mel) + 0.1 * F.mse_loss(dur_hat, dur.float()) + 0.1 * F.mse_loss(pitch_hat, pitch.float())


def diffusion_only_loss(model: ShallowDiffusionAcoustic, batch) -> torch.Tensor:
    from pipeline.compile_step import clone_tree

    ph, pitch, dur, mel = batch
    with torch.no_grad():
        cond = clone_tree(model.condition(ph, pitch, dur, mel.size(1)))
    step = torch.randint(1, DIFFUSION_STEPS, (mel.size(0),), device=mel.device)
    noise = torch.randn_like(mel)
    alpha = model.alpha_bar[step - 1].view(-1, 1, 1)
    noisy = alpha.sqrt() * mel + (1.0 - alpha).sqrt() * noise
    pred_noise = clone_tree(model.denoise(noisy, cond, step))
    return F.mse_loss(pred_noise, noise)


def loss_plateau(
    losses: list[float],
    *,
    step: int,
    window: int = PLATEAU_WINDOW,
    min_steps: int = PLATEAU_MIN_STEPS,
    rel: float = PLATEAU_REL,
) -> bool:
    """step は下書き全体で数えたステップ数。"""
    if step < min_steps or len(losses) < window * 2:
        return False
    previous = sum(losses[-2 * window : -window]) / window
    latest = sum(losses[-window:]) / window
    if previous <= 0:
        return False
    return latest >= previous * (1.0 - rel)
