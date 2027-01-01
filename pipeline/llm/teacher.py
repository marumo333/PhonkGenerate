"""教師モデルで、プランから日本語の依頼文と歌詞を作る。

既定の教師ではない。DeepSeek の JSONL が無いときの控えとしてだけ残す。
控えの候補は llm-jp/llm-jp-3-13b-instruct3（Apache 2.0）と
sbintuitions/sarashina2.2-3b-instruct-v0.1（MIT）。
load_teacher は、呼び出し側が明示したときだけ動く。
"""
from __future__ import annotations

import json

TEACHER_DEFAULT = "llm-jp/llm-jp-3-13b-instruct3"
TEACHER_FALLBACK = "sbintuitions/sarashina2.2-3b-instruct-v0.1"
TEACHER_LICENSE = {
    TEACHER_DEFAULT: {
        "license": "Apache-2.0",
        "card": "https://huggingface.co/llm-jp/llm-jp-3-13b-instruct3",
        "license_text": "https://www.apache.org/licenses/LICENSE-2.0",
    },
    TEACHER_FALLBACK: {
        "license": "MIT",
        "card": "https://huggingface.co/sbintuitions/sarashina2.2-3b-instruct-v0.1",
        "license_text": "https://opensource.org/licenses/MIT",
    },
}


def template_requests(plan: dict, prompt_hint: str, count: int = 2) -> list[str]:
    style = "と".join(plan["style"])
    casual = f"{style}っぽい曲がほしい。BPMは{plan['bpm']}くらい。"
    vague = f"なんか{plan['mode']}な感じで、{plan['key']}の曲。"
    vocal_note = "歌声はあり" if plan["vocal"] else "インストでボーカルなし"
    detailed = (
        f"{prompt_hint}。キーは{plan['key']}、旋法は{plan['mode']}、"
        f"BPMは{plan['bpm']}、{vocal_note}。"
    )
    if not plan["vocal"]:
        casual = f"{style}のインストがほしい。ボーカルなし。"
        vague = "歌声なしで流したい。"
    choices = [casual, vague, detailed]
    return choices[:count]


def template_lyrics(plan: dict) -> str:
    if not plan.get("vocal"):
        return ""
    style = plan.get("style") or []
    if any(token in style for token in ("dark-phonk", "drift-phonk")):
        hook = "よるをかけぬけろ"
        verse = "かげがまちをぬけていく"
    elif "lofi" in style:
        hook = "しずかなよるのまど"
        verse = "あめのおとがへやにしみる"
    else:
        hook = "ひかりのなかをゆこう"
        verse = "なつのひかりがまぶしい"
    lines = []
    for section in plan["sections"]:
        if section["name"] in {"chorus", "hook", "drop"}:
            lines.extend([hook, verse, hook])
        else:
            lines.extend([verse, hook])
    return "\n".join(lines)


def build_teacher_prompt(plan: dict) -> str:
    payload = {key: plan[key] for key in plan if not key.startswith("_")}
    return (
        "次の曲プランに合う、自然な日本語の依頼文を3つ書いてください。"
        "1つはくだけた言い方、1つはあいまい、1つは詳しい指定。"
        "そのあと、セクションに合う日本語の歌詞を書いてください。\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def load_teacher(model_id: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    from pipeline.llm.tokenizer import load_candidate_tokenizer

    chosen = model_id or TEACHER_DEFAULT
    try:
        tokenizer = load_candidate_tokenizer(chosen)
        model = AutoModelForCausalLM.from_pretrained(chosen, torch_dtype=torch.bfloat16, device_map="auto")
    except Exception:
        chosen = TEACHER_FALLBACK
        tokenizer = load_candidate_tokenizer(chosen)
        model = AutoModelForCausalLM.from_pretrained(chosen, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return chosen, tokenizer, model


def generate_batch(tokenizer, model, prompts: list[str], *, max_new_tokens: int = 256) -> list[str]:
    import torch

    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7)
    return [tokenizer.decode(row, skip_special_tokens=True) for row in output]
