"""手元用の入口。

    python3 -m pipeline smoke-stage1
    python3 -m pipeline download-stage1 --root data
    python3 -m pipeline download-lem-meta --root data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.download import download_lem_metadata, download_pdmx_archive, download_stage1
from pipeline.evaluate import optional_versions
from pipeline.stage1 import smoke, train_stage1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("--root", default="data")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    root = Path(args.root)
    if args.command == "smoke-stage1":
        print(json.dumps(smoke(root / "smoke-stage1"), indent=2))
    elif args.command == "download-stage1":
        print(json.dumps(download_stage1(root), ensure_ascii=False, indent=2))
    elif args.command == "train-stage1":
        raw = root / "commercial" / "raw"
        paths = sorted(raw.glob("*.mp3")) + sorted(raw.glob("*.wav"))
        if not paths:
            raise SystemExit("段階 1 の音声が無い。先に download-stage1 を実行する。")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        items = [item for item in manifest["items"] if item.get("status") == "downloaded" and item.get("stage") == 1]
        report = train_stage1(paths, root / "commercial" / "stage1", steps=args.steps, manifest_items=items)
        print(json.dumps(report, indent=2))
    elif args.command == "download-lem-meta":
        print(json.dumps(download_lem_metadata(root), ensure_ascii=False, indent=2))
    elif args.command == "eval-tools":
        print(json.dumps(optional_versions(), indent=2))
    elif args.command == "download-pdmx":
        print(json.dumps(download_pdmx_archive(root), ensure_ascii=False, indent=2))
    else:
        raise SystemExit("知らない command")


if __name__ == "__main__":
    main()
