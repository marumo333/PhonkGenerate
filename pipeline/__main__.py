"""手元用の入口。

    python3 -m pipeline smoke-stage1
    python3 -m pipeline download-stage1 --root data
    python3 -m pipeline download-lem-meta --root data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.download import (
    download_lem_metadata,
    download_pdmx_archive,
    download_stage1,
    download_tsukuyomi,
    noncommercial_root_for,
    tsukuyomi_voicebank,
)
from pipeline.stage1 import smoke, train_stage1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("--root", default="data")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--ust")
    parser.add_argument("--voicebank")
    parser.add_argument("--wav")
    parser.add_argument("--score-kind", default="self-made")
    args = parser.parse_args()
    root = Path(args.root)
    if args.command == "smoke-stage1":
        print(json.dumps(smoke(root / "smoke-stage1"), indent=2))
    elif args.command == "download-stage1":
        print(json.dumps(download_stage1(root), ensure_ascii=False, indent=2))
    elif args.command == "train-stage1":
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        items = [
            item
            for item in manifest["items"]
            if item.get("status") == "downloaded" and item.get("stage") == 1 and item.get("split") == "commercial"
        ]
        paths = [root / item["path"] for item in items if item.get("path")]
        if not paths:
            raise SystemExit("段階 1 の音声が無い。先に download-stage1 を実行する。")
        report = train_stage1(paths, root / "commercial" / "stage1", steps=args.steps, manifest_items=items)
        print(json.dumps(report, indent=2))
    elif args.command == "download-lem-meta":
        print(json.dumps(download_lem_metadata(root), ensure_ascii=False, indent=2))
    elif args.command == "eval-tools":
        from pipeline.evaluate import require_pinned

        print(json.dumps(require_pinned(), indent=2))
    elif args.command == "download-pdmx":
        print(json.dumps(download_pdmx_archive(noncommercial_root_for(root)), ensure_ascii=False, indent=2))
    elif args.command == "download-tsukuyomi":
        print(json.dumps(download_tsukuyomi(root), ensure_ascii=False, indent=2))
    elif args.command == "render-tsukuyomi":
        from pipeline.render_gate import judge_render, write_report
        from pipeline.render_tsukuyomi import render_wav

        ust = Path(args.ust) if args.ust else Path("pipeline/fixtures/tsukuyomi-smoke.ust")
        wav = Path(args.wav) if args.wav else root / "commercial" / "tsukuyomi-smoke.wav"
        bank = Path(args.voicebank) if args.voicebank else tsukuyomi_voicebank(root)
        labels = render_wav(ust, wav, bank, args.score_kind)
        labels_path = wav.with_suffix(".labels.json")
        labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # 100 cent は 2027-01-01 のレンダリング測定に余裕を足した値。生成曲の合格線ではない。
        report = judge_render(wav, labels, pitch_tol_cents=100.0)
        report["labels"] = str(labels_path)
        write_report(wav.with_suffix(".gate.json"), report)
        if not report["ok"]:
            wav.unlink(missing_ok=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        raise SystemExit("知らない command")


if __name__ == "__main__":
    main()
