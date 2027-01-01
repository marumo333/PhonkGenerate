#!/usr/bin/env bash
# pre-push で scripts/check.sh を走らせる。任意。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
git config core.hooksPath .githooks
echo "core.hooksPath を .githooks にした。push の前に scripts/check.sh が走る。"
