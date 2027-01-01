"""学習対と、学習に使わない評価セットを分ける。"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.llm.filters import filter_rows
from pipeline.llm.plans import make_plan
from pipeline.llm.teacher import template_lyrics, template_requests

ROOT = Path(__file__).resolve().parents[1]
BOX_PATH = Path(__file__).with_name("testset_box30.json")
EXTRA_PATH = Path(__file__).with_name("testset_extra70.json")


def load_eval_items() -> list[dict]:
    box = json.loads(BOX_PATH.read_text(encoding="utf-8"))
    extra = json.loads(EXTRA_PATH.read_text(encoding="utf-8"))
    items = box + extra
    if len(box) != 30 or len(extra) != 70:
        raise RuntimeError("評価セットは箱 30 と追加 70")
    return items


def eval_prompts() -> set[str]:
    return {item["prompt"] for item in load_eval_items()}


def build_pairs(plan_count: int, requests_each: int, *, seed: int = 0) -> list[dict]:
    held = eval_prompts()
    rows = []
    index = 0
    made = 0
    while made < plan_count:
        prompt = f"学習用の依頼 {seed}-{index}"
        index += 1
        if prompt in held:
            continue
        plan = make_plan(prompt, seed=seed + index, lyrics=None)
        plan.pop("_mood", None)
        plan["lyrics"] = template_lyrics(plan)
        for request in template_requests(plan, prompt, requests_each):
            if request in held:
                continue
            rows.append({"request": request, "plan": plan, "prompt_seed": prompt})
        made += 1
    return rows


def write_dataset(
    root: Path,
    *,
    plan_count: int,
    requests_each: int,
    seed: int,
    teacher: str = "dry-fixture",
    train_name: str = "train-dry.jsonl",
    manifest_name: str = "manifest-dry.json",
) -> dict:
    """乾式の仮データを書く。本番の学習が読む train.jsonl は上書きしない。"""
    raw = build_pairs(plan_count, requests_each, seed=seed)
    kept, rejected = filter_rows(raw, root / "llm" / "reject-log.json")
    held = eval_prompts()
    train = [row for row in kept if row["request"] not in held]
    overlap = [row["request"] for row in train if row["request"] in held]
    if overlap:
        raise RuntimeError("評価の依頼が学習に入った")
    # 学習と検証をプラン単位で分けるので、GPU の前にここで確かめる。
    if len({row["prompt_seed"] for row in train}) < 2:
        raise RuntimeError("検査を通ったプランが 2 つ未満なので、学習を始めない")
    out = root / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / train_name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf-8")
    (out / "eval.json").write_text(json.dumps(load_eval_items(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "teacher": teacher,
        "license": "dry-fixture",
        "license_text": "",
        "note": "乾式の仮データ。本番の教師は DeepSeek の JSONL を ingest する。",
        "seed": seed,
        "train_pairs": len(train),
        "rejected": len(rejected),
        "eval_items": 100,
        "eval_disjoint": True,
    }
    (out / manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
