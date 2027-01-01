"""bench-gpus の上限、費用見積もり、失敗の記録。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipeline.bench_gpus import (
    TIMED_STEPS,
    WARMUP_STEPS,
    estimate_bench_cost_usd,
    write_gpu_bench,
)
from pipeline.compile_cache import cache_arch_tag, enable_compile_cache


class BenchBudgetTest(unittest.TestCase):
    def test_timed_steps_are_capped(self):
        self.assertLessEqual(TIMED_STEPS, 30)
        self.assertLessEqual(WARMUP_STEPS, 5)
        source = Path(__file__).resolve().parents[1] / "bench_gpus.py"
        text = source.read_text(encoding="utf-8")
        self.assertNotIn("_loader(10_000", text)
        self.assertNotIn("_loader(10000", text)

    def test_report_estimates_cost_and_keeps_timeouts(self):
        rows = [
            {
                "gpu": "H100",
                "error": "FunctionTimeoutError: 1800s",
                "fits_memory": False,
                "estimated_usd": 0.5,
            },
            {
                "gpu": "L40S",
                "fits_memory": True,
                "usd_per_acoustic_500k": 20.0,
                "usd_per_vocoder_110k": 4.0,
                "estimated_usd": 0.2,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = write_gpu_bench(root, rows)
        self.assertEqual(report["chosen"]["gpu"], "L40S")
        self.assertAlmostEqual(report["estimated_bench_usd"], 0.7)
        self.assertIn("H100", str(report["rows"]))

    def test_cost_estimate_uses_wall_and_rate(self):
        usd = estimate_bench_cost_usd(wall_sec=360.0, rate_usd_per_hour=2.0)
        self.assertAlmostEqual(usd, 0.2)

    def test_compile_cache_dir_includes_arch_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = enable_compile_cache(Path(tmp), arch="sm80")
        self.assertIn("sm80", report["inductor"])
        self.assertIn("sm80", report["triton"])
        self.assertEqual(cache_arch_tag(None), "cpu")
