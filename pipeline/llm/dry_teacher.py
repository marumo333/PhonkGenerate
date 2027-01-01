"""教師 JSONL を乾式の学習分割にする。評価 100 件は学習に入れない。"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.llm.dataset import eval_prompts, load_eval_items
from pipeline.llm.ingest import ingest_teacher

DRY_TRAIN_LIMIT = 40
DRY_LORA_STEPS = 10
DRY_EVAL_LIMIT = 10


def _reason_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        for reason in row.get("reasons") or []:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _read_json(path: Path) -> list:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else []


def prepare_teacher_dry(
    root: Path,
    *,
    plans_path: Path,
    teacher_dir: Path,
    train_limit: int = DRY_TRAIN_LIMIT,
    seed: int = 20270102,
) -> dict:
    manifest = ingest_teacher(
        root,
        plans_path=plans_path,
        teacher_dir=teacher_dir,
        seed=seed,
        train_name="train-dry.jsonl",
        manifest_name="manifest-dry.json",
    )
    ingest_rejected = _read_json(root / "llm" / "ingest-reject.json")
    filter_rejected = _read_json(root / "llm" / "reject-log.json")
    train_all = [
        json.loads(line)
        for line in (root / "llm" / "train-dry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    held = eval_prompts()
    overlap = [row for row in train_all if row["request"] in held]
    train_all = [row for row in train_all if row["request"] not in held]
    reasons = _reason_counts(ingest_rejected)
    for reason, count in _reason_counts(filter_rejected).items():
        reasons[reason] = reasons.get(reason, 0) + count
    if overlap:
        reasons["eval-overlap"] = reasons.get("eval-overlap", 0) + len(overlap)
    passed = len(train_all)
    rejected = len(ingest_rejected) + len(filter_rejected) + len(overlap)
    small = train_all[: max(0, train_limit)]
    out = root / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train-dry-all.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train_all),
        encoding="utf-8",
    )
    (out / "train-dry.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in small),
        encoding="utf-8",
    )
    (out / "eval.json").write_text(json.dumps(load_eval_items(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reason_text = ", ".join(f"{name}={count}" for name, count in sorted(reasons.items())) or "なし"
    printed = f"通過 {passed}\n却下 {rejected}\n理由: {reason_text}"
    print(printed, flush=True)
    summary = {
        "passed": passed,
        "rejected": rejected,
        "reject_reasons": reasons,
        "printed": printed,
        "train_pairs": len(small),
        "train_all": len(train_all),
        "eval_items": 100,
        "eval_disjoint": all(row["request"] not in held for row in small),
        "lora_steps": DRY_LORA_STEPS,
        "eval_limit": DRY_EVAL_LIMIT,
        "teacher": manifest.get("teacher"),
        "manifest": manifest,
    }
    (out / "dry-teacher.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if len({row["plan_id"] for row in small}) < 2:
        raise RuntimeError("通った学習対のプランが 2 つ未満なので LoRA を始めない")
    return summary
