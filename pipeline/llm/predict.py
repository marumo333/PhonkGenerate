"""学習した候補で、依頼文から曲プラン JSON を生成する。"""
from __future__ import annotations

import json

from pipeline.llm.lora_train import format_example

MAX_NEW_TOKENS = 768
FEWSHOT = 3


def parse_plan(text: str) -> dict | None:
    """最初の JSON オブジェクトを読む。読めなければ None。"""
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def build_prompt(request: str, examples: list[dict] | None = None) -> str:
    """学習と同じ形。基準 C は、学習データの対を例として前に置く。"""
    shots = "".join(format_example(row["request"], row["plan"]) + "\n" for row in (examples or []))
    return shots + request + "\n"


def _stop_at_plan(tokenizer, prompt_length: int):
    """最初の JSON が閉じたら生成を止める。学習しない基準は、続けて次の例を書く。"""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class PlanClosed(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            last = tokenizer.decode(input_ids[0, -1:], skip_special_tokens=True)
            done = "}" in last and parse_plan(
                tokenizer.decode(input_ids[0, prompt_length:], skip_special_tokens=True)
            ) is not None
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([PlanClosed()])


def transformers_predictor(model, tokenizer, *, examples: list[dict] | None = None):
    import torch

    def predict(request: str) -> dict | None:
        batch = tokenizer(build_prompt(request, examples), return_tensors="pt", return_token_type_ids=False).to(
            model.device
        )
        with torch.no_grad():
            output = model.generate(
                **batch,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                stopping_criteria=_stop_at_plan(tokenizer, batch["input_ids"].shape[1]),
            )
        text = tokenizer.decode(output[0, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        return parse_plan(text)

    return predict
