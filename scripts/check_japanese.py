#!/usr/bin/env python3
"""文書、Python のコメントと docstring、これから push するコミットメッセージに、英語の散文が無いかを見る。

コードブロック、インラインコード、URL、リンクの表題、鉤括弧の引用、許可した固有名は見ない。
残った行に ASCII の単語が 3 つ以上続くと失敗する。
"""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "vendor", "out", "__pycache__", "node_modules", "data", ".lake", ".pytest_cache"}
ALLOWLIST = (
    "Signature Sounds Trap Vault Drum Loops",
    "Signature Sounds Trap Vault",
    "Signature Sounds Cowbell One-Shots & FX",
    "Trap Vault Drum Loops",
    "Samples From Mars",
    "RWC Music Database",
    "Chordify Annotator Subjectivity Dataset",
    "Mozart Piano Sonata",
    "Jazz Audio-Aligned Harmony",
    "Brazilian Funk Drum Loop",
    "Dark cowbell melody loop",
    "Generative AI Prohibited Use Policy",
    "Creative Commons Attribution",
    "DJ RIO FUNK",
)
PREFIX = re.compile(r"(feat|fix|docs|test|refactor|ci|chore): ")
WORD_RUN = re.compile(r"[A-Za-z]+(?:\s+[A-Za-z]+){2,}")


def _strip(line: str) -> str:
    line = re.sub(r"``.*?``|`[^`]*`", " ", line)
    # リンクの表題は、外部の資料の名前をそのまま書く。
    line = re.sub(r"\[[^\]]*\]\([^)]*\)", " ", line)
    line = re.sub(r"https?://\S+", " ", line)
    line = re.sub(r"「[^」]*」", " ", line)
    for phrase in ALLOWLIST:
        line = line.replace(phrase, " ")
    return line


def prose_hits(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    in_code = False
    for index, raw in enumerate(text.splitlines(), 1):
        if raw.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if WORD_RUN.search(_strip(raw)):
            hits.append((index, raw))
    return hits


def python_hits(source: str) -> list[tuple[int, str]]:
    """コメントと docstring の行だけを見る。文字列の中のコマンドなどは見ない。"""
    lines: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=False)
        if doc is not None:
            start = node.body[0].lineno
            lines += [(start + offset, line) for offset, line in enumerate(doc.splitlines())]
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not token.string.startswith("#!"):
            lines.append((token.start[0], token.string))
    # コマンド例の行は、先頭が実行ファイル名なので除く。
    return [
        (number, line)
        for number, line in sorted(lines)
        if not line.strip().startswith(("python", "modal ", "./")) and WORD_RUN.search(_strip(line))
    ]


def files(suffix: str) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        found += [Path(dirpath) / name for name in filenames if name.endswith(suffix)]
    return sorted(found)


def commit_messages(base: str = "") -> tuple[list[str], bool]:
    """これから push するコミットの本文と、未 push かどうか。

    CI は CHECK_BASE に push 前の sha を渡す。全部ゼロは新しいブランチの印。
    未 push が無ければ、直近の 1 件を散文の検査だけに使う。
    """
    commands = [["git", "log", "--format=%B%x00", "origin/main..HEAD"]]
    if base and set(base) != {"0"}:
        commands.insert(0, ["git", "log", "--format=%B%x00", f"{base}..HEAD"])
    commands.append(["git", "log", "-1", "--format=%B%x00"])
    for command in commands:
        try:
            output = subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        messages = [part.strip() for part in output.split("\x00") if part.strip()]
        if messages:
            return messages, command is not commands[-1]
    return [], False


def missing_prefix(messages: list[str]) -> list[str]:
    return [message.splitlines()[0] for message in messages if not PREFIX.match(message)]


def main() -> None:
    bad: list[str] = []
    for path in files(".md"):
        for line_no, line in prose_hits(path.read_text(encoding="utf-8")):
            bad.append(f"{path.relative_to(ROOT)}:{line_no}: {line}")
    for path in files(".py"):
        for line_no, line in python_hits(path.read_text(encoding="utf-8")):
            bad.append(f"{path.relative_to(ROOT)}:{line_no}: {line}")
    messages, unpushed = commit_messages(os.environ.get("CHECK_BASE", ""))
    if unpushed:
        bad += [f"コミット: 1 行目に feat: や fix: などの接頭辞が無い: {line}" for line in missing_prefix(messages)]
    for message in messages:
        for line_no, line in prose_hits(PREFIX.sub("", message, count=1)):
            # 末尾の署名行は、道具が決めた形のまま残す。
            if line.startswith(("Co-Authored-By:", "Claude-Session:")):
                continue
            bad.append(f"コミット:{line_no}: {line}")
    if bad:
        print("失敗  文書かコミットメッセージの書き方:\n  " + "\n  ".join(bad), file=sys.stderr)
        raise SystemExit(1)
    print("日本語の文書、コメント、コミットメッセージは問題なし")


if __name__ == "__main__":
    main()
