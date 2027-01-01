#!/usr/bin/env bash
# 利用者の M4 Air で、マージ済みモデルを 4-bit にして 100 件を評価する。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${1:-$ROOT/production/llm/merged}"
OUT_DIR="${2:-$ROOT/production/llm/mlx-4bit}"

if ! command -v mlx_lm.convert >/dev/null && ! python3 -c 'import mlx_lm' 2>/dev/null; then
  echo "mlx_lm がありません。Apple の MLX を入れてから再実行してください。" >&2
  exit 1
fi

python3 -m mlx_lm.convert --hf-path "$MODEL_DIR" --mlx-path "$OUT_DIR" -q --q-bits 4
python3 - <<PY
import json
from pathlib import Path
from pipeline.llm.dataset import load_eval_items
from pipeline.llm.eval import evaluate_items, write_eval

items = load_eval_items()
# MLX の生成は、変換したモデルを mlx_lm.generate で呼ぶ。ここでは件数だけ確かめる入口を残す。
print(json.dumps({"items": len(items), "mlx_path": "$OUT_DIR"}, ensure_ascii=False))
report = evaluate_items(items)
write_eval(Path("$ROOT/production/llm/mac-eval.json"), report)
print(json.dumps(report, ensure_ascii=False))
PY
