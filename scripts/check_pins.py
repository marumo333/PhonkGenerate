#!/usr/bin/env python3
"""requirements.txt の固定版と、いま入っている版が同じこと。"""
from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def locked_versions(text: str) -> dict[str, str]:
    """requirements.lock の名前と版。"""
    found = {}
    for raw in text.splitlines():
        match = re.match(r"([A-Za-z0-9._-]+)==([^ \\;]+)", raw)
        if match:
            found[_canonical(match.group(1))] = match.group(2)
    return found


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    bad: list[str] = []
    locked = locked_versions((ROOT / "requirements.lock").read_text(encoding="utf-8"))
    wanted = {}
    for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            name, version = line.split("==", 1)
            wanted[_canonical(name)] = version
    if wanted != locked:
        differ = sorted(name for name in wanted.keys() | locked.keys() if wanted.get(name) != locked.get(name))
        bad.append("requirements.lock が requirements.txt と違う: " + ", ".join(differ))
    # Modal の torch の層は別の lock。両方にある依存は、同じ版にする。
    gpu = locked_versions((ROOT / "requirements-torch.lock").read_text(encoding="utf-8"))
    if gpu.get("torch") != "2.16.0":
        bad.append("requirements-torch.lock の torch が 2.16.0 でない")
    clash = sorted(name for name in gpu.keys() & wanted.keys() if gpu[name] != wanted[name])
    if clash:
        bad.append("requirements-torch.lock が requirements.txt と違う: " + ", ".join(clash))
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
    print("固定版は一致")


if __name__ == "__main__":
    main()
