#!/usr/bin/env python3
"""リポジトリの自動検査。scripts/check.sh から呼ぶ。"""
from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
BLOCKED_SUFFIXES = {".wav", ".flac", ".safetensors", ".ckpt", ".gguf"}
SKIP_DIRS = {".git", "vendor", "out", "__pycache__", "node_modules", "data", ".lake"}
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
SECRET_PATTERNS = [
    ("秘密鍵", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("AWS のアクセスキー", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("GitHub のトークン", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("GitHub の個人用トークン", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("Slack のトークン", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("Modal のトークン", re.compile(r"\ba[ks]-[A-Za-z0-9]{16,}")),
    ("Hugging Face のトークン", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    (
        "鍵の値の書き込み",
        re.compile(
            r"(?:MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|FREESOUND_API_KEY|HF_TOKEN|DEEPSEEK_API_KEY)"
            r"[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9_-]{16,}"
        ),
    ),
]


def fail(message: str) -> None:
    print(f"失敗  {message}", file=sys.stderr)
    raise SystemExit(1)


def iter_files() -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            files.append(Path(dirpath) / name)
    return files


def check_docs() -> None:
    missing: list[str] = []
    for path in iter_files():
        if path.suffix.lower() != ".md":
            continue
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT)
        for i, line in enumerate(text.splitlines(), 1):
            if line.startswith(("<<<<<<<", ">>>>>>>")) or line.strip() == "=======":
                fail(f"{rel}:{i}: 衝突の印がある")
        for match in LINK.finditer(text):
            href = match.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = (path.parent / href.split("#", 1)[0]).resolve()
            if not target.exists():
                missing.append(f"{rel} -> {href}")
    if missing:
        fail("Markdown のリンク先がない:\n  " + "\n  ".join(missing))
    print("文書は問題なし")


def check_large_files() -> None:
    bad: list[str] = []
    for path in iter_files():
        if path.suffix.lower() not in BLOCKED_SUFFIXES:
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            bad.append(f"{path.relative_to(ROOT)} ({size} バイト)")
    if bad:
        fail("大きすぎる音声・モデルファイル:\n  " + "\n  ".join(bad))
    print("大きいファイルは問題なし")


def check_secrets() -> None:
    hits: list[str] = []
    for path in iter_files():
        if path.suffix.lower() in BLOCKED_SUFFIXES | {".png", ".jpg", ".jpeg", ".gif", ".webp", ".zip"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT)
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                hits.append(f"{rel}: {label}")
    if hits:
        fail("秘密情報らしき文字列:\n  " + "\n  ".join(hits))
    print("秘密情報は見当たらない")


def check_python() -> None:
    sys.path.insert(0, str(ROOT / "bench"))
    suite = unittest.defaultTestLoader.discover(str(ROOT / "bench"), pattern="test_*.py")
    if sys.platform != "darwin" or not _has_swiftc():
        suite = _without_japanese(suite)
        print("python: 日本語の読み検査は macOS の swiftc があるときだけ実行する")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        fail("bench のテストが失敗した")
    print("Python の検査は通過")


def _has_swiftc() -> bool:
    from shutil import which

    return which("swiftc") is not None


def _without_japanese(suite: unittest.TestSuite) -> unittest.TestSuite:
    kept = unittest.TestSuite()
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            kept.addTest(_without_japanese(test))
        elif "test_japanese_" not in test.id():
            kept.addTest(test)
    return kept


def main() -> None:
    os.chdir(ROOT)
    check_docs()
    check_large_files()
    check_secrets()
    check_python()


if __name__ == "__main__":
    main()
