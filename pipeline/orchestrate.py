"""段階 1 の外側。学習の塊と、CPU の評価を分ける。

参照素材の校正は一度だけ。生成音声が無いあいだ、段階は合格にしない。
"""
from __future__ import annotations

from pathlib import Path

from pipeline.cost import STOP_USD
from pipeline.production import load_ledger
from pipeline.train_production import stage1_passed


def decide_after_chunk(*, spent_usd: float, generated_audio: bool, generated_ok: bool, chunks_done: int, max_chunks: int) -> str:
    if spent_usd >= STOP_USD:
        return "stop"
    if stage1_passed(generated_audio=generated_audio, generated_ok=generated_ok):
        return "pass"
    if chunks_done >= max_chunks:
        return "stop"
    # 生成音声がまだ無い。合格にはできないが、上限までは次の塊へ進める。
    return "continue"


def run_outer(
    root: Path,
    *,
    train_chunk,
    calibrate,
    evaluate_generated,
    max_chunks: int = 20,
) -> dict:
    """train_chunk と評価は呼び出し側が渡す。Modal では spawn して重ねられる。"""
    calibration = calibrate()
    chunks = []
    decision = "continue"
    generated = evaluate_generated()
    for _ in range(max_chunks):
        if decision != "continue":
            break
        chunk = train_chunk()
        chunks.append(chunk)
        # 次の塊の前に、生成音声の評価結果を見る。参照校正はやり直さない。
        generated = evaluate_generated()
        ledger = load_ledger(root / "production" / "ledger.json")
        decision = decide_after_chunk(
            spent_usd=float(ledger.get("spent_usd", 0.0)),
            generated_audio=bool(generated.get("generated_audio")),
            generated_ok=bool(generated.get("generated_ok")),
            chunks_done=len(chunks),
            max_chunks=max_chunks,
        )
    return {
        "decision": decision,
        "chunks": chunks,
        "rhythm_calibration": calibration,
        "generated": generated,
        "passed": decision == "pass",
    }
