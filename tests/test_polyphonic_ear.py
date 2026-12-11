"""Unit & negative tests for `polyphonic_ear.py` and `evaluate_polyphonic_fidelity_gate`."""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np

from bandleader.music_kernel.ear_gate import GateNote, evaluate_polyphonic_fidelity_gate
from bandleader.music_kernel.multi_articulation_orchestrator import _fold
from bandleader.music_kernel.polyphonic_ear import (
    _preserve_pc_fold,
    _resolve_basic_pitch_onnx_path,
    run_basic_pitch_onnx,
    transcribe_and_orchestrate_polyphonic,
)


class TestPolyphonicEarAndFidelityGate(unittest.TestCase):
    def test_fold_never_corrupts_pitch_class_on_narrow_window(self) -> None:
        # Regression test for the v3 bug where _fold(63 [Eb4], 52, 62) clamped 51 (Eb3) -> 52 (E3)!
        for midi in range(24, 96):
            for lo in (45, 48, 52, 55):
                for span in (6, 8, 10, 14, 24):
                    folded_a = _fold(midi, lo, lo + span)
                    folded_b = _preserve_pc_fold(midi, lo, lo + span)
                    self.assertEqual(folded_a % 12, midi % 12)
                    self.assertEqual(folded_b % 12, midi % 12)

    def test_fidelity_gate_rejects_all_four_v3_failure_modes(self) -> None:
        sr = 22050
        t = np.arange(sr * 3, dtype=np.float64) / sr
        # `other` is active only on 0..1.2s, silent (-90 dB) on 1.2..3.0s; guitar/piano silent everywhere
        other = np.where(t < 1.2, 0.15 * np.sin(2 * np.pi * 311.13 * t), 0.0)
        stems = {
            "other": other,
            "bass": np.zeros_like(t),
            "guitar": np.zeros_like(t),
            "piano": np.zeros_like(t),
        }
        bad_tracks = {
            "berlin_horns_short": [GateNote(0.20, 0.60, 52, 95, "staccato")],       # E3 (b2 in Eb minor!)
            "berlin_trombones_a3_short": [GateNote(0.20, 0.60, 51, 95, "staccato")], # Eb3 -> minor-2nd clash!
            "berlin_trumpets_a3": [GateNote(1.80, 2.30, 75, 96, "sustained")],       # invented during silence!
            "roads_rhodes": [GateNote(0.30, 0.70, 63, 84, "sustained")],             # piano/guitar stem is silent!
            "dynamo_snare_ens": [GateNote(0.50, 0.60, 64, 110, "marcato")],          # key 64 is silent in hits!
        }
        rep = evaluate_polyphonic_fidelity_gate(
            bad_tracks,
            key_root=3,
            key_mode="minor",
            stems_mono=stems,
            sr=sr,
        )
        self.assertFalse(rep.passed)
        self.assertGreaterEqual(rep.semitone_clash_count, 1)
        self.assertGreaterEqual(rep.phrygian_b2_count, 1)
        self.assertGreaterEqual(rep.silence_invention_count, 2)
        self.assertGreaterEqual(rep.unmapped_drum_key_count, 1)

    def test_polyphonic_onnx_transcribes_synthetic_ebm_chord_and_respects_silence(self) -> None:
        try:
            _resolve_basic_pitch_onnx_path()
        except FileNotFoundError:
            self.skipTest("Optional Basic Pitch ONNX model not installed")
        sr = 22050
        dur = 4.0
        t = np.arange(int(sr * dur), dtype=np.float64) / sr
        # Bar 1 (0.2..1.8s): rich harmonic Ebm triad (Eb2=77.78Hz in bass; Gb4=369.99Hz + Bb4=466.16Hz in other)
        # Bar 2 (2.0..3.8s): melodic silence, pure snare burst at 2.4s!
        env = np.where((t >= 0.20) & (t <= 1.75), 1.0, 0.0)
        bass = env * (0.25 * np.sin(2 * np.pi * 77.78 * t) + 0.12 * np.sin(2 * np.pi * 155.56 * t))
        other = env * (
            0.18 * np.sin(2 * np.pi * 369.99 * t)
            + 0.08 * np.sin(2 * np.pi * 739.99 * t)
            + 0.18 * np.sin(2 * np.pi * 466.16 * t)
            + 0.08 * np.sin(2 * np.pi * 932.33 * t)
        )
        rng = np.random.default_rng(42)
        drums = np.where((t >= 2.40) & (t <= 2.46), 0.35 * rng.standard_normal(len(t)), 0.0)
        stems = {
            "bass": bass,
            "other": other,
            "drums": drums,
            "vocals": np.zeros_like(t),
            "guitar": np.zeros_like(t),
            "piano": np.zeros_like(t),
        }

        notes_other = run_basic_pitch_onnx(other, sr, onset_thresh=0.35, frame_thresh=0.25)
        self.assertGreaterEqual(len(notes_other), 2)
        detected_pcs = {m % 12 for _, _, m, _ in notes_other}
        self.assertTrue({6, 10}.issubset(detected_pcs))

        res = transcribe_and_orchestrate_polyphonic(stems, sr, forced_key=(3, "minor"))
        gate = evaluate_polyphonic_fidelity_gate(
            res.preset_tracks,
            key_root=3,
            key_mode="minor",
            stems_mono=stems,
            sr=sr,
        )
        self.assertTrue(gate.passed, msg=f"Violations: {gate.violations}")
        self.assertEqual(gate.semitone_clash_count, 0)
        self.assertEqual(gate.phrygian_b2_count, 0)
        self.assertEqual(gate.silence_invention_count, 0)
        self.assertEqual(gate.unmapped_drum_key_count, 0)
        # Verify zero librosa / soxr / resampy / pretty_midi are imported by polyphonic_ear in a clean Python process!
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, numpy as np; "
                    "from bandleader.music_kernel.polyphonic_ear import transcribe_and_orchestrate_polyphonic; "
                    "z = np.zeros(22050, dtype=np.float64); "
                    "transcribe_and_orchestrate_polyphonic({'bass':z,'other':z,'drums':z,'vocals':z,'guitar':z,'piano':z}, 22050, forced_key=(3,'minor')); "
                    "bad = [m for m in ('librosa','soxr','resampy','pretty_midi') if m in sys.modules]; "
                    "assert not bad, bad"
                ),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
