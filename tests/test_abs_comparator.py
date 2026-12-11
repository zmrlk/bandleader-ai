"""Unit tests for octave-sensitive Analysis-by-Synthesis comparator (positive + negative)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from bandleader.music_kernel.abs_comparator import compare_audio_abs


def _chord_audio(t: np.ndarray, midis: list[int], start_s: float = 0.15, end_s: float = 1.60, amp_scale: float = 1.0) -> np.ndarray:
    y = np.zeros_like(t)
    mask = (t >= start_s) & (t <= end_s)
    env = np.zeros_like(t)
    tm = t[mask] - start_s
    dur = end_s - start_s
    env[mask] = np.clip(tm / 0.03, 0.0, 1.0) * np.clip((dur - tm) / 0.04, 0.0, 1.0)
    for m in midis:
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        for h in range(1, 6):
            y += (amp_scale * 0.12 / (h ** 0.7)) * env * np.sin(2.0 * np.pi * f0 * h * t)
    return y


class TestABSComparator(unittest.TestCase):
    def test_intact_green_and_faults_red(self) -> None:
        sr = 48000
        dur = 1.9
        t = np.arange(int(sr * dur), dtype=np.float64) / sr
        ref = _chord_audio(t, [58, 66, 70, 78], start_s=0.15, end_s=1.60)
        missing_inner = _chord_audio(t, [58, 70, 78], start_s=0.15, end_s=1.60)
        octave_wrong = _chord_audio(t, [58, 66, 70, 66], start_s=0.15, end_s=1.60)
        shifted_60ms = _chord_audio(t, [58, 66, 70, 78], start_s=0.21, end_s=1.66)

        with tempfile.TemporaryDirectory() as td:
            p_ref = Path(td) / "ref.wav"
            p_ok = Path(td) / "ok.wav"
            p_miss = Path(td) / "miss.wav"
            p_oct = Path(td) / "oct.wav"
            p_late = Path(td) / "late.wav"
            for p, sig in [(p_ref, ref), (p_ok, ref), (p_miss, missing_inner), (p_oct, octave_wrong), (p_late, shifted_60ms)]:
                sf.write(p, np.stack([sig, sig], axis=-1), sr)

            r_ok = compare_audio_abs(p_ref, p_ok, duration_s=dur, strict_identical_render=True)
            self.assertTrue(r_ok.passed, f"Intact control failed: {r_ok.alarms}")
            self.assertEqual(len(r_ok.missing_pitches), 0)

            r_miss = compare_audio_abs(p_ref, p_miss, duration_s=dur, strict_identical_render=True)
            self.assertFalse(r_miss.passed)
            self.assertIn(66, [m.midi for m in r_miss.missing_pitches], f"Expected missing MIDI 66, got {r_miss.missing_pitches}")

            r_oct = compare_audio_abs(p_ref, p_oct, duration_s=dur, strict_identical_render=True)
            self.assertFalse(r_oct.passed)
            self.assertIn(78, [m.midi for m in r_oct.missing_pitches], f"Expected missing octave MIDI 78, got {r_oct.missing_pitches}")

            r_late = compare_audio_abs(p_ref, p_late, duration_s=dur, strict_identical_render=True)
            self.assertFalse(r_late.passed)
            self.assertGreaterEqual(r_late.onset_lag_ms, 45.0)


if __name__ == "__main__":
    unittest.main()
