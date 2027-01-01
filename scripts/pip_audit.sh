#!/usr/bin/env bash
# 固定した依存に、公開済みの脆弱性が無いかを pip-audit で見る。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# transformers 4.57.6 の指摘は、理由を書いて受け入れる。修正版は 5 系で、
# 曲プラン LLM の読み込みを Modal で確かめ直す必要がある。詳しくは docs/operations.md。
IGNORED=(
  PYSEC-2025-217   # X-CLIP の重み変換。使わない。
  PYSEC-2026-2288  # Trainer の再開。Trainer は使わない。
  PYSEC-2026-2289  # 悪意のある config.json。読むモデルは名指しの公開元だけ。
  PYSEC-2026-2290  # LightGlue。使わない。
  PYSEC-2026-3929  # chat_template の保存。読むモデルは名指しの公開元だけ。
  PYSEC-2026-4174  # custom_generate の取得。指定しない。
  CVE-2026-145808  # transformers serve。使わない。
)
args=()
for id in "${IGNORED[@]}"; do
  args+=(--ignore-vuln "$id")
done

python3 -m pip_audit -r requirements.lock --require-hashes --disable-pip "${args[@]}"
torch_pin="$(mktemp)"
trap 'rm -f "$torch_pin"' EXIT
echo "torch==2.16.0" > "$torch_pin"
python3 -m pip_audit -r "$torch_pin" --no-deps --disable-pip
