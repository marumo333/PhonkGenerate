"""PEFT の LoRA。検証損失で早期に止め、最良の LoRA を土台へマージして書き出す。

基準 C（980m をそのまま few-shot）は学習しない。評価で元の重みを読む。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

CANDIDATES = {
    "A": "llm-jp/llm-jp-3-980m-instruct3",
    "B": "sbintuitions/sarashina2.2-0.5b-instruct-v0.1",
}
BASELINE = ("C", "llm-jp/llm-jp-3-980m-instruct3")
MAX_LENGTH = 1024
VAL_EVERY = 50
VAL_ROWS = 32
PATIENCE = 4
SEED = 20270102


def format_example(request: str, plan: dict, eos: str = "") -> str:
    return request + "\n" + json.dumps(plan, ensure_ascii=False) + eos


def _group_key(row: dict) -> str:
    return str(row.get("plan_id") or row.get("prompt_seed") or row["request"])


def split_by_plan(rows: list[dict], *, seed: int = SEED, val_rows: int = VAL_ROWS) -> tuple[list[dict], list[dict]]:
    """同じプランの依頼が学習と検証に分かれないように、プラン単位で分ける。"""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(_group_key(row), []).append(row)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("検証を分けるには、プランが 2 つ以上要る")
    random.Random(seed).shuffle(keys)
    val: list[dict] = []
    held = 0
    limit = min(val_rows, max(1, len(rows) // 10))
    while len(val) < limit and held < len(keys) - 1:
        val.extend(groups[keys[held]])
        held += 1
    train = [row for key in keys[held:] for row in groups[key]]
    random.Random(seed).shuffle(train)
    return train, val


class EarlyStop:
    """検証損失が続けて下がらなければ止める。最良の時点を覚える。"""

    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.stale = 0

    def update(self, value: float) -> tuple[bool, bool]:
        """戻り値は (最良を更新した, 止める)。"""
        if self.best is None or value < self.best - self.min_delta:
            self.best = value
            self.stale = 0
            return True, False
        self.stale += 1
        return False, self.stale >= self.patience


def _encode(tokenizer, row: dict, device: str):
    text = format_example(row["request"], row["plan"], tokenizer.eos_token or "")
    return tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)


def train_lora(
    train_rows: list[dict],
    val_rows: list[dict],
    out_dir: Path,
    *,
    model_id: str,
    steps: int,
    seed: int = SEED,
    val_every: int = VAL_EVERY,
    revision: str | None = None,
) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, set_seed

    from pipeline.llm.revisions import pinned_revision
    from pipeline.llm.tokenizer import default_cache_root, load_candidate_tokenizer

    set_seed(seed)
    tokenizer = load_candidate_tokenizer(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    revision = revision or pinned_revision(model_id, default_cache_root())
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, use_safetensors=True, torch_dtype=torch.bfloat16
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    stopper = EarlyStop()
    best_state = None
    history = []
    truncated = 0
    ran = 0
    interval = max(1, min(val_every, steps))
    model.train()
    for step in range(steps):
        batch = _encode(tokenizer, train_rows[step % len(train_rows)], device)
        truncated += int(batch["input_ids"].shape[1] >= MAX_LENGTH)
        loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ran = step + 1
        if val_rows and (ran % interval == 0 or ran == steps):
            value = _val_loss(model, tokenizer, val_rows, device)
            history.append({"step": ran, "val_loss": value})
            improved, stop = stopper.update(value)
            if improved:
                best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            if stop:
                break
    if best_state is not None:
        set_peft_model_state_dict(model, best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    report = {
        "model_id": model_id,
        "revision": revision,
        "seed": seed,
        "steps_ran": ran,
        "best_val": stopper.best,
        "history": history,
        "truncated_steps": truncated,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
    }
    (out_dir / "train-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _val_loss(model, tokenizer, rows, device: str) -> float:
    import torch

    model.eval()
    losses = []
    with torch.no_grad():
        for row in rows:
            batch = _encode(tokenizer, row, device)
            losses.append(float(model(**batch, labels=batch["input_ids"]).loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))
