"""ボコーダの早期停止。学習に使わない歌声のメル損失を、区間のあとに CPU で測る。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pipeline.fsio import atomic_write_json
from pipeline.loops import decode_mono
from pipeline.mel import HOP, SAMPLE_RATE, torch_logmel, wav_to_mel
from pipeline.vocoder import BigVGANBase44k

CLIPS = 8
CLIP_SAMPLES = 128 * HOP
MIN_STEPS = 30_000
MIN_GAIN = 0.02
PATIENCE = 2


def held_out_mel_loss(root: Path, checkpoint: Path) -> float | None:
    """評価の文のレンダリングは学習に入らない。無ければ None。"""
    renders = sorted((root / "commercial" / "eval-renders").glob("*.wav"))[:CLIPS]
    if not renders or not checkpoint.exists():
        return None
    model = BigVGANBase44k()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["generator"])
    model.eval()
    losses = []
    with torch.no_grad():
        for path in renders:
            audio = decode_mono(path, SAMPLE_RATE)[:CLIP_SAMPLES].astype(np.float32)
            audio = np.pad(audio, (0, CLIP_SAMPLES - audio.size))
            mel = torch.from_numpy(wav_to_mel(audio).astype(np.float32))[None]
            heard = model(mel)[..., :CLIP_SAMPLES]
            target = torch.from_numpy(audio)[None, None, : heard.shape[-1]]
            losses.append(float(torch.nn.functional.l1_loss(torch_logmel(heard), torch_logmel(target))))
    return float(np.mean(losses))


def should_stop(history: list[dict]) -> bool:
    """直近 2 区間が、それより前の最良を 2% 以上下回らないとき。3 万ステップまでは止めない。"""
    if len(history) <= PATIENCE or history[-1]["steps"] < MIN_STEPS:
        return False
    best_before = min(row["loss"] for row in history[:-PATIENCE])
    return min(row["loss"] for row in history[-PATIENCE:]) > best_before * (1.0 - MIN_GAIN)


def record_and_decide(out_dir: Path, *, steps: int, loss: float | None) -> bool:
    """区間の損失を残し、止めるかを返す。同じステップは上書きする。"""
    path = out_dir / "eval.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if loss is not None:
        history = [row for row in history if row["steps"] < steps] + [{"steps": steps, "loss": loss}]
        atomic_write_json(path, history)
    return should_stop(history)
