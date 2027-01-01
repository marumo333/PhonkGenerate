"""CUDA graph の上書きを、学習ステップの試験で止める。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pipeline.acoustic_phases import draft_loss
from pipeline.bench_gpus import run_acoustic_steps, run_vocoder_steps, write_gpu_bench
from pipeline.compile_step import COMPILE_MODE, clone_tree, mark_step_begin
from pipeline.diffusion import ShallowDiffusionAcoustic
from pipeline.vocoder import BigVGANBase44k, MultiPeriodDiscriminator


class CompileStepTest(unittest.TestCase):
    def test_mark_and_clone_are_safe_on_cpu(self):
        mark_step_begin()
        tensor = torch.ones(2, 3)
        cloned = clone_tree(tensor)
        tensor.add_(1)
        self.assertTrue(torch.equal(cloned, torch.ones(2, 3)))
        nested = clone_tree([tensor, (tensor,)])
        self.assertEqual(len(nested), 2)

    def test_three_vocoder_and_acoustic_steps_with_compile_settings(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        vocoder = run_vocoder_steps(device, steps=3, compile_mode=COMPILE_MODE, batch=1, samples=4096)
        acoustic = run_acoustic_steps(device, steps=3, compile_mode=COMPILE_MODE, batch=1, frames=16, phonemes=8)
        self.assertEqual(vocoder["steps"], 3)
        self.assertEqual(acoustic["steps"], 3)
        self.assertTrue(vocoder["finite"])
        self.assertTrue(acoustic["finite"])
        self.assertEqual(vocoder["compile_mode"], COMPILE_MODE)
        self.assertEqual(acoustic["compile_mode"], COMPILE_MODE)

    def test_compiled_modules_expose_the_same_mode(self):
        self.assertEqual(COMPILE_MODE, "reduce-overhead")
        self.assertTrue(callable(BigVGANBase44k))
        self.assertTrue(callable(MultiPeriodDiscriminator))
        self.assertTrue(callable(ShallowDiffusionAcoustic))
        self.assertTrue(callable(draft_loss))


class BenchToleranceTest(unittest.TestCase):
    def test_one_failed_gpu_does_not_block_the_report(self):
        rows = [
            {
                "gpu": "A10",
                "error": "RuntimeError: CUDAGraphs overwritten",
                "fits_memory": False,
            },
            {
                "gpu": "L40S",
                "fits_memory": True,
                "usd_per_acoustic_500k": 20.0,
                "usd_per_vocoder_110k": 4.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = write_gpu_bench(root, rows)
            saved = (root / "production" / "bench-gpus.json").read_text(encoding="utf-8")
            choice = (root / "production" / "gpu.json").read_text(encoding="utf-8")
        self.assertEqual(report["chosen"]["gpu"], "L40S")
        self.assertIn("CUDAGraphs", saved)
        self.assertIn("L40S", choice)
