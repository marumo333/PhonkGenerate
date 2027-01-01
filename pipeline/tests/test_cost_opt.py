"""承認済みの費用最適化。網には出ない。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.acoustic import length_regulate, length_regulate_loop
from pipeline.acoustic_dataset import PHONEME_BUCKETS, bucket_phonemes, collate_acoustic
from pipeline.acoustic_phases import (
    acoustic_phase_allowed,
    draft_loss,
    freeze_draft,
    next_acoustic_phase,
    resume_phase_step,
)
from pipeline.compile_cache import enable_compile_cache
from pipeline.cost import gpu_hour_rate, pick_gpu
from pipeline.curriculum_run import run_curriculum
from pipeline.dataset_audio import (
    VOCODER_CHECKPOINT_EVERY,
    VocoderCache,
    precompute_vocoder_cache,
    vocoder_segment_for_step,
)
from pipeline.gpu_config import DEFAULT_GPU, load_gpu_choice, save_gpu_choice
from pipeline.production import load_ledger


class LengthRegulateTest(unittest.TestCase):
    def test_vectorized_matches_loop_outputs_and_gradients(self):
        torch.manual_seed(0)
        x = torch.randn(3, 5, 4, requires_grad=True)
        dur = torch.tensor([[2, 0, 3, 1, 2], [1, 1, 1, 1, 1], [4, 2, 0, 1, 1]], dtype=torch.long)
        frames = 8
        old = length_regulate_loop(x, dur, frames)
        new = length_regulate(x, dur, frames)
        self.assertTrue(torch.allclose(old, new, atol=1e-6))
        old.sum().backward()
        old_grad = x.grad.detach().clone()
        x.grad = None
        new.sum().backward()
        self.assertTrue(torch.allclose(old_grad, x.grad, atol=1e-6))

    def test_collate_pads_to_a_phoneme_bucket(self):
        item = (
            torch.arange(10),
            torch.arange(10),
            torch.ones(10, dtype=torch.long),
            torch.zeros(16, 128),
        )
        ph, pitch, dur, mel = collate_acoustic([item, item])
        self.assertIn(ph.size(1), PHONEME_BUCKETS)
        self.assertEqual(tuple(mel.shape), (2, 16, 128))
        self.assertEqual(bucket_phonemes(10), 16)
        self.assertEqual(int(dur[0, 10:].sum()), 0)


class CompileCacheTest(unittest.TestCase):
    def test_cache_dirs_land_on_the_volume_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = enable_compile_cache(Path(tmp))
            self.assertTrue(Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_dir())
            self.assertTrue(Path(os.environ["TRITON_CACHE_DIR"]).is_dir())
            self.assertTrue(str(report["inductor"]).startswith(tmp))
            self.assertTrue(str(report["triton"]).startswith(tmp))


class AcousticPhaseTest(unittest.TestCase):
    def test_diffusion_waits_for_the_frozen_draft(self):
        self.assertFalse(acoustic_phase_allowed("diffusion", draft_done=False))
        self.assertTrue(acoustic_phase_allowed("diffusion", draft_done=True))
        self.assertTrue(acoustic_phase_allowed("draft", draft_done=False))
        self.assertEqual(next_acoustic_phase({"draft_done": False}), "draft")
        self.assertEqual(next_acoustic_phase({"draft_done": True, "phase": "diffusion"}), "diffusion")

    def test_resume_is_per_phase(self):
        ledger = {"acoustic": {"draft_steps": 12, "diffusion_steps": 4, "draft_done": True}}
        self.assertEqual(resume_phase_step(ledger, "draft"), 12)
        self.assertEqual(resume_phase_step(ledger, "diffusion"), 4)

    def test_freeze_stops_draft_gradients(self):
        from pipeline.diffusion import ShallowDiffusionAcoustic

        model = ShallowDiffusionAcoustic(d=32, enc_layers=1, dec_layers=1, heads=4, ffn=64)
        freeze_draft(model)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.draft.parameters()))
        self.assertTrue(any(parameter.requires_grad for parameter in model.denoiser.parameters()))
        ph = torch.randint(1, 20, (2, 8))
        pitch = torch.randint(40, 60, (2, 8))
        dur = torch.full((2, 8), 2, dtype=torch.long)
        mel = torch.randn(2, 16, 128)
        loss = draft_loss(model, (ph, pitch, dur, mel))
        self.assertTrue(torch.isfinite(loss))


class VocoderPrepTest(unittest.TestCase):
    def test_segment_grows_and_cache_round_trips(self):
        self.assertEqual(vocoder_segment_for_step(0), 4096)
        self.assertEqual(vocoder_segment_for_step(40_000), 8192)
        self.assertEqual(vocoder_segment_for_step(80_000), 16384)
        self.assertGreaterEqual(VOCODER_CHECKPOINT_EVERY, 1000)
        from pipeline.loops import write_wav

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "loop.wav"
            audio = np.zeros(44100, dtype=np.float32)
            audio[::800] = 0.4
            write_wav(wav, audio, 44100)
            cache_dir = precompute_vocoder_cache(root, [wav])
            dataset = VocoderCache(cache_dir, segment=4096)
            mel, wave = dataset[0]
        self.assertEqual(tuple(wave.shape), (1, 4096))
        self.assertEqual(tuple(mel.shape), (128, 8))


class GpuChoiceTest(unittest.TestCase):
    def test_picks_cheapest_fitting_gpu(self):
        rows = [
            {"gpu": "H100", "fits_memory": True, "usd_per_acoustic_500k": 40.0, "usd_per_vocoder_110k": 8.0},
            {"gpu": "L40S", "fits_memory": True, "usd_per_acoustic_500k": 22.0, "usd_per_vocoder_110k": 5.0},
            {"gpu": "A10", "fits_memory": False, "usd_per_acoustic_500k": 10.0, "usd_per_vocoder_110k": 2.0},
        ]
        chosen = pick_gpu(rows)
        self.assertEqual(chosen["gpu"], "L40S")
        self.assertGreater(gpu_hour_rate("H100"), gpu_hour_rate("A100-40GB"))

    def test_default_gpu_until_bench_writes_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(load_gpu_choice(root), DEFAULT_GPU)
            save_gpu_choice(root, "L40S", {"reason": "cheapest-fit"})
            self.assertEqual(load_gpu_choice(root), "L40S")


class LongStretchTest(unittest.TestCase):
    def test_eval_runs_between_stretches_not_tiny_chunks(self):
        events = []

        def prepare(dry):
            return {"dry_run": dry}

        def train_stage(stage, dry):
            events.append(("stretch", stage))
            return {"stage": stage, "stretch": True}

        def evaluate(stage, dry):
            events.append(("eval", stage))
            return {"decision": "advance", "spent_usd": 0.1}

        def train_vocoder(dry):
            events.append(("vocoder-stretch", dry))
            return {"steps": 2}

        def evaluate_vocoder(dry):
            events.append(("vocoder-eval", dry))
            return {"decision": "stop", "spent_usd": 0.2}

        run_curriculum(
            prepare=prepare,
            train_stage=train_stage,
            evaluate=evaluate,
            train_vocoder=train_vocoder,
            evaluate_vocoder=evaluate_vocoder,
            dry_run=True,
            max_chunks=1,
        )
        self.assertEqual(events[0], ("vocoder-stretch", True))
        self.assertEqual(events[1], ("vocoder-eval", True))
        self.assertEqual([item for item in events if item[0] == "stretch"], [("stretch", stage) for stage in (1, 2, 3, 4, 5)])
        paired = list(zip(events[2::2], events[3::2]))
        for stretch, evaluated in paired:
            self.assertEqual(stretch[0], "stretch")
            self.assertEqual(evaluated[0], "eval")
            self.assertEqual(stretch[1], evaluated[1])


class LedgerPhaseTest(unittest.TestCase):
    def test_ledger_keeps_phase_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            path.write_text(
                json.dumps({"spent_usd": 0.0, "acoustic": {"phase": "draft", "draft_steps": 3, "diffusion_steps": 0}}),
                encoding="utf-8",
            )
            ledger = load_ledger(path)
        self.assertEqual(ledger["acoustic"]["draft_steps"], 3)
