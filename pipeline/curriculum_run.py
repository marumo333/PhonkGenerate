"""カリキュラム全体の外側。Modal の関数は呼び出し側が渡す。"""
from __future__ import annotations

from pipeline.cost import STOP_USD


def next_action(*, stage: int, decision: str, spent_usd: float) -> str:
    if spent_usd >= STOP_USD or decision == "stop":
        return "stop"
    if decision == "advance":
        return "advance" if stage < 5 else "vocoder"
    return "continue"


def run_curriculum(
    *,
    prepare,
    train_stage,
    evaluate,
    train_vocoder,
    evaluate_vocoder,
    dry_run: bool,
    max_chunks: int,
    before_chunk=None,
) -> dict:
    def gate() -> bool:
        return True if before_chunk is None else bool(before_chunk())

    prepared = prepare(dry_run)
    history = []
    # 歌声の判定はボコーダが要る。段階 3 の前にボコーダを学習する。
    vocoder_decision = "continue"
    vocoder_chunks = []
    spent = 0.0
    while vocoder_decision == "continue" and len(vocoder_chunks) < max_chunks:
        if not gate():
            return {"prepared": prepared, "history": history, "vocoder": vocoder_chunks, "stopped": "cap-or-stop", "dry_run": dry_run}
        vocoder_chunks.append(train_vocoder(dry_run))
        evaluated = evaluate_vocoder(dry_run)
        vocoder_decision = evaluated.get("decision", "stop")
        spent = float(evaluated.get("spent_usd") or spent)
        if spent >= STOP_USD:
            vocoder_decision = "stop"
    stage = 1
    while stage <= 5:
        decision = "continue"
        chunks = 0
        while decision == "continue" and chunks < max_chunks:
            if not gate():
                return {"prepared": prepared, "history": history, "vocoder": vocoder_chunks, "stopped": "cap-or-stop", "dry_run": dry_run}
            trained = train_stage(stage, dry_run)
            evaluated = evaluate(stage, dry_run)
            spent = float(evaluated.get("spent_usd") or spent)
            decision = evaluated.get("decision", "continue")
            history.append({"stage": stage, "train": trained, "eval": evaluated})
            chunks += 1
            action = next_action(stage=stage, decision=decision, spent_usd=spent)
            if action == "stop":
                return {"prepared": prepared, "history": history, "vocoder": vocoder_chunks, "stopped": "cap-or-stop", "dry_run": dry_run}
            if action in {"advance", "vocoder"}:
                stage += 1
                break
        else:
            if stage <= 5 and decision != "advance":
                return {"prepared": prepared, "history": history, "vocoder": vocoder_chunks, "stopped": "chunk-limit", "stage": stage, "dry_run": dry_run}
    return {
        "prepared": prepared,
        "history": history,
        "vocoder": vocoder_chunks,
        "spent_usd": spent,
        "dry_run": dry_run,
    }
