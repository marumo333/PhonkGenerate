"""PEFT の LoRA。検証損失で早期に止め、LoRA を土台へマージして書き出す。"""
from __future__ import annotations

import json
from pathlib import Path

CANDIDATES = {
    "A": "llm-jp/llm-jp-3-980m-instruct3",
    "B": "sbintuitions/sarashina2.2-0.5b-instruct-v0.1",
    "C": "llm-jp/llm-jp-3-980m-instruct3",
}


def format_example(request: str, plan: dict) -> str:
    return request + "\n" + json.dumps(plan, ensure_ascii=False)


def train_lora(
    train_rows: list[dict],
    val_rows: list[dict],
    out_dir: Path,
    *,
    model_id: str,
    steps: int,
    lora: bool = True,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    from pipeline.llm.tokenizer import load_candidate_tokenizer

    tokenizer = load_candidate_tokenizer(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"),
        )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    best = None
    stale = 0
    history = []
    model.train()
    for step in range(steps):
        row = train_rows[step % len(train_rows)]
        text = format_example(row["request"], row["plan"])
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if val_rows and (step + 1) % max(1, steps // 2) == 0:
            val = _val_loss(model, tokenizer, val_rows[:4], device)
            history.append({"step": step + 1, "val_loss": val})
            if best is None or val < best - 1e-4:
                best = val
                stale = 0
            else:
                stale += 1
                if stale >= 2:
                    break
    out_dir.mkdir(parents=True, exist_ok=True)
    if lora:
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir)
    else:
        model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    report = {"model_id": model_id, "lora": lora, "steps_ran": step + 1, "best_val": best, "history": history}
    (out_dir / "train-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _val_loss(model, tokenizer, rows, device: str) -> float:
    import torch

    model.eval()
    losses = []
    with torch.no_grad():
        for row in rows:
            text = format_example(row["request"], row["plan"])
            batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            losses.append(float(model(**batch, labels=batch["input_ids"]).loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))
