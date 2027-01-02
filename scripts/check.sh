#!/usr/bin/env bash
# 手元と CI で同じ検査を走らせる。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f vendor/smallbang/packages/smallbang/src/index.ts ]]; then
  echo "vendor/smallbang がありません。git submodule update --init --recursive を実行してください。" >&2
  exit 1
fi

if ! command -v deno >/dev/null; then
  echo "deno がありません。" >&2
  exit 1
fi

deno fmt --check src tests songs deno.json
deno lint
deno check src/cli.ts src/audio.ts src/check.ts src/compile.ts src/schema.ts src/voice.ts tests/phonk_test.ts
deno test --allow-read tests
python3 scripts/check.py
python3 scripts/check_japanese.py
python3 -c 'import sys; assert sys.version_info[:2] == (3, 13), sys.version'
python3 scripts/check_pins.py
python3 -c 'from pipeline.evaluate import require_pinned; require_pinned()'
python3 -m unittest pipeline.tests.test_pipeline pipeline.tests.test_freesound pipeline.tests.test_production pipeline.tests.test_tempo_labels pipeline.tests.test_beat_align pipeline.tests.test_orchestrate pipeline.tests.test_production_loops pipeline.tests.test_curriculum_run pipeline.tests.test_billing_cap pipeline.tests.test_cost_opt pipeline.tests.test_cudagraph_steps pipeline.tests.test_bench_gpus_budget pipeline.tests.test_generated_eval pipeline.tests.test_eval_known pipeline.tests.test_render pipeline.tests.test_song_plan_schema pipeline.tests.test_llm_songplan pipeline.tests.test_modal_image_data pipeline.tests.test_llm_dry_teacher pipeline.tests.test_llm_tokenizer pipeline.tests.test_llm_plan_variety pipeline.tests.test_review_fixes pipeline.tests.test_review_round1 pipeline.tests.test_llm_generate pipeline.tests.test_llm_hints
python3 -m pytest pipeline/tests/test_song_plan_bdd.py -q
if command -v lake >/dev/null; then
  (cd formal && lake build)
else
  echo "lean: lake が無いので形式検査は飛ばす。CI では lake を入れる。"
fi
