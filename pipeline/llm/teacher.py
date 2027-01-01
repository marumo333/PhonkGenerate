"""乾式の仮の依頼文と歌詞。

本番の教師データはここでは作らない。DeepSeek V4.1 Flash で作り、ingest で取り込む。
ここの文は流れの確認だけに使い、公開する重みの学習には使わない。
"""
from __future__ import annotations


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
        verse = "なつのかぜがふく"
    lines = []
    for section in plan["sections"]:
        if section["name"] in {"chorus", "hook", "drop"}:
            lines.extend([hook, verse, hook])
        else:
            lines.extend([verse, hook])
    return "\n".join(lines)
