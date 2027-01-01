#!/usr/bin/env python3
"""docs/*.md と、これから push するコミットメッセージに、英語の散文が無いかを見る。

コードブロック、インラインコード、URL、鉤括弧の引用、許可した固有名は見ない。
残った行に ASCII の単語が 3 つ以上続くと失敗する。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    "Signature Sounds Trap Vault Drum Loops",
    "Brazilian Funk Drum Loop",
    "Dark cowbell melody loop",
    "Generative AI Prohibited Use Policy",
    "Creative Commons Attribution",
    "DJ RIO FUNK",
)
WORD_RUN = re.compile(r"[A-Za-z]+(?:\s+[A-Za-z]+){2,}")


def prose_hits(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    in_code = False
    for index, raw in enumerate(text.splitlines(), 1):
        if raw.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        line = re.sub(r"`[^`]*`", " ", raw)
        line = re.sub(r"https?://\S+", " ", line)
        line = re.sub(r"「[^」]*」", " ", line)
        for phrase in ALLOWLIST:
            line = line.replace(phrase, " ")
        if WORD_RUN.search(line):
            hits.append((index, raw))
    return hits


def unpushed_messages() -> list[str]:
    commands = [
        ["git", "log", "--format=%B%x00", "origin/main..HEAD"],
        ["git", "log", "-1", "--format=%B"],
    ]
    for command in commands:
        try:
            output = subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        messages = [part.strip() for part in output.split("\x00") if part.strip()]
        if messages:
            return messages
    return []


def main() -> None:
    bad: list[str] = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        for line_no, line in prose_hits(path.read_text(encoding="utf-8")):
            bad.append(f"{path.relative_to(ROOT)}:{line_no}: {line}")
    for message in unpushed_messages():
        for line_no, line in prose_hits(message):
            bad.append(f"commit:{line_no}: {line}")
    if bad:
        print("失敗  英語の散文がある:\n  " + "\n  ".join(bad), file=sys.stderr)
        raise SystemExit(1)
    print("日本語の文書とコミットメッセージは問題なし")


if __name__ == "__main__":
    main()
