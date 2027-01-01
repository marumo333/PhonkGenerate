#!/usr/bin/env python3
"""requirements.txt の固定版と、いま入っている版が同じこと。"""
from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    bad: list[str] = []
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            bad.append(f"{name} が無い")
            continue
        if found != expected:
            bad.append(f"{name} は {expected} が必要。入っているのは {found}")
    try:
        torch = metadata.version("torch").split("+", 1)[0]
    except metadata.PackageNotFoundError:
        bad.append("torch が無い")
    else:
        if torch != "2.16.0":
            bad.append(f"torch は 2.16.0 が必要。入っているのは {torch}")
    if bad:
        print("失敗  固定版と違う:\n  " + "\n  ".join(bad), file=sys.stderr)
        raise SystemExit(1)
    print("pins ok")


if __name__ == "__main__":
    main()
