#!/usr/bin/env bash
# 利用者の M4 Air で、マージ済みモデルを 4-bit にして 100 件を評価する。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
absolute() {
  case "$1" in
    /*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$PWD" "$1" ;;
  esac
}
MODEL_DIR="$(absolute "${1:-$ROOT/production/llm/merged}")"
OUT_DIR="$(absolute "${2:-$ROOT/production/llm/mlx-4bit}")"
cd "$ROOT"

MLX_LM_VERSION="0.32.2"
if ! python3 -c 'import sys, mlx_lm; sys.exit(mlx_lm.__version__ != sys.argv[1])' "$MLX_LM_VERSION" 2>/dev/null; then
  echo "mlx-lm $MLX_LM_VERSION が要ります。pip install mlx-lm==$MLX_LM_VERSION を別の仮想環境で実行してください。" >&2
  exit 1
fi

python3 -m mlx_lm.convert --hf-path "$MODEL_DIR" --mlx-path "$OUT_DIR" -q --q-bits 4
python3 -m pipeline.llm.mac_eval "$OUT_DIR" "$ROOT/production/llm/mac-eval.json"
