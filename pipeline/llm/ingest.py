"""教師が書いた JSONL を検査し、学習セットと評価セットに分ける。

既定の教師は DeepSeek V4.1 Flash。Modal 上の LLM-jp 生成は既定では走らせない。
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.llm.dataset import eval_prompts, load_eval_items
from pipeline.llm.filters import filter_rows

TEACHER_MODEL = "deepseek-v41-flash-1017 via Grok Build"
TEACHER_LICENSE = "MIT"
TEACHER_TERMS = "Cursor ToS 2026-09-03 §1.5(v): no training of models competitive with the Service"
REQUEST_STYLES = {"casual", "vague", "detailed"}


def load_plans(path: Path) -> dict[str, dict]:
    plans = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        plans[row["plan_id"]] = row["plan"]
    return plans


def lyrics_text(plan: dict, lyrics: dict) -> str:
    lines = []
    for section in plan["sections"]:
        name = section["name"]
        section_lines = lyrics.get(name) or []
        lines.extend(section_lines)
    return "\n".join(lines)


def records_to_pairs(plans: dict[str, dict], records: list[dict]) -> tuple[list[dict], list[dict]]:
    pairs = []
    rejected = []
    for record in records:
        plan_id = record.get("plan_id")
        teacher = record.get("teacher") or {}
        if plan_id not in plans:
            rejected.append({"plan_id": plan_id, "reasons": ["unknown-plan"]})
            continue
        if teacher.get("model") != TEACHER_MODEL or teacher.get("weights_license") != TEACHER_LICENSE:
            rejected.append({"plan_id": plan_id, "reasons": ["teacher-provenance"]})
            continue
        if teacher.get("terms") != TEACHER_TERMS:
            rejected.append({"plan_id": plan_id, "reasons": ["teacher-terms"]})
            continue
        requests = record.get("requests") or []
        styles = {item.get("style") for item in requests}
        if not requests or not styles <= REQUEST_STYLES:
            rejected.append({"plan_id": plan_id, "reasons": ["request-style"]})
            continue
        plan = dict(plans[plan_id])
        lyrics = record.get("lyrics") or {}
        if plan.get("vocal"):
            missing = [section["name"] for section in plan["sections"] if section["name"] not in lyrics]
            if missing:
                rejected.append({"plan_id": plan_id, "reasons": ["lyrics-section-missing"]})
                continue
            plan["lyrics"] = lyrics_text(plan, lyrics)
        else:
            plan["lyrics"] = ""
        for item in requests:
            pairs.append({"plan_id": plan_id, "request": item["text"], "plan": plan, "style": item["style"]})
    return pairs, rejected


def ingest_teacher(
    root: Path,
    *,
    plans_path: Path,
    teacher_dir: Path,
    seed: int = 20270102,
    train_name: str = "train.jsonl",
    manifest_name: str = "manifest.json",
) -> dict:
    plans = load_plans(plans_path)
    records = []
    for path in sorted(teacher_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    pairs, rejected = records_to_pairs(plans, records)
    kept, filter_rejected = filter_rows(pairs, root / "llm" / "reject-log.json")
    held = eval_prompts()
    train = [row for row in kept if row["request"] not in held]
    out = root / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / train_name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf-8")
    (out / "eval.json").write_text(json.dumps(load_eval_items(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "teacher": {
            "model": TEACHER_MODEL,
            "weights_license": TEACHER_LICENSE,
            "terms": TEACHER_TERMS,
        },
        "seed": seed,
        "plans": len(plans),
        "teacher_records": len(records),
        "train_pairs": len(train),
        "rejected": len(rejected) + len(filter_rejected),
        "eval_items": 100,
        "eval_disjoint": all(row["request"] not in held for row in train),
        "modal_teacher_default": False,
    }
    (out / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "ingest-reject.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
