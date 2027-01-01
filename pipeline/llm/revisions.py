"""Hugging Face のモデルは、最初に使ったときのコミットに固定する。

公開元が更新しても、予行と本番、学習と評価が同じ重みを読む。固定した値は
Volume の llm/revisions.json に残り、変えるときは人がこのファイルを直す。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from pipeline.fsio import atomic_write_json

COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _hub_sha(model_id: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().model_info(model_id).sha


def pinned_revision(model_id: str, root: Path, *, lookup=_hub_sha) -> str:
    path = Path(root) / "llm" / "revisions.json"
    table = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if model_id not in table:
        table[model_id] = lookup(model_id)
        if not COMMIT_SHA.fullmatch(str(table[model_id])):
            raise RuntimeError(f"{model_id} のコミットが分からない")
        atomic_write_json(path, table)
    return str(table[model_id])
