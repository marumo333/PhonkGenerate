"""カリキュラム全体の外側。Modal の関数は呼び出し側が渡す。

合格した段階とボコーダの完了は、呼び出し側が mark で保存する。再実行は続きから始める。
"""
from __future__ import annotations

from pipeline.cost import STOP_USD

PATTERN_STAGES = (1, 2, 5)
VOCODER = "vocoder"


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
    pattern_chunks: int | None = None,
    passed: set | None = None,
    mark=lambda _name: None,
) -> dict:
    def gate() -> bool:
        return True if before_chunk is None else bool(before_chunk())

    passed = set(passed or ())
    prepared = prepare(dry_run)
    history = []
    vocoder_chunks = []
    spent = 0.0

    def stopped(reason: str, **extra) -> dict:
        return {
            "prepared": prepared,
            "history": history,
            "vocoder": vocoder_chunks,
            "stopped": reason,
            "dry_run": dry_run,
            **extra,
        }

    # 歌声の判定はボコーダが要る。段階 3 の前にボコーダを学習する。
    vocoder_decision = "done" if VOCODER in passed else "continue"
    while vocoder_decision == "continue" and len(vocoder_chunks) < max_chunks:
        if not gate():
            return stopped("cap-or-stop")
        vocoder_chunks.append(train_vocoder(dry_run))
        evaluated = evaluate_vocoder(dry_run)
        vocoder_decision = evaluated.get("decision", "stop")
        spent = float(evaluated.get("spent_usd") or spent)
        if evaluated.get("finished") or vocoder_chunks[-1].get("stopped") == "max-steps":
            mark(VOCODER)
            vocoder_decision = "done"
        if spent >= STOP_USD:
            return stopped("cap-or-stop")
    stage = 1
    while stage <= 5:
        if stage in passed:
            stage += 1
            continue
        # 段階 4 は段階 3 と同じ重みと判定なので、先に評価して、通れば学習しない。
        if stage == 4 and not dry_run:
            if not gate():
                return stopped("cap-or-stop", stage=stage)
            evaluated = evaluate(stage, dry_run)
            spent = float(evaluated.get("spent_usd") or spent)
            history.append({"stage": stage, "train": None, "eval": evaluated})
            if evaluated.get("decision") == "advance":
                mark(stage)
                stage += 1
                continue
        limit = pattern_chunks if pattern_chunks is not None and stage in PATTERN_STAGES else max_chunks
        decision = "continue"
        chunks = 0
        while decision == "continue" and chunks < limit:
            if not gate():
                return stopped("cap-or-stop", stage=stage)
            trained = train_stage(stage, dry_run)
            # 下書きの学習中は、拡散の重みが無く合格しえないので、評価の費用を払わない。
            if trained.get("draft_done") is False and not dry_run:
                history.append({"stage": stage, "train": trained, "eval": None})
                chunks += 1
                if trained.get("stopped") == "max-steps":
                    return stopped("max-steps", stage=stage)
                continue
            evaluated = evaluate(stage, dry_run)
            spent = float(evaluated.get("spent_usd") or spent)
            decision = evaluated.get("decision", "continue")
            history.append({"stage": stage, "train": trained, "eval": evaluated})
            chunks += 1
            action = next_action(stage=stage, decision=decision, spent_usd=spent)
            if action == "stop":
                return stopped("cap-or-stop", stage=stage)
            if action == "continue" and trained.get("stopped") == "max-steps":
                return stopped("max-steps", stage=stage)
        if decision != "advance":
            return stopped("chunk-limit", stage=stage)
        mark(stage)
        stage += 1
    return {
        "prepared": prepared,
        "history": history,
        "vocoder": vocoder_chunks,
        "spent_usd": spent,
        "dry_run": dry_run,
    }
