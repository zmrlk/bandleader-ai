"""Tests for drum_ear_nmf.py: proves FALSE_KICK == 0 on snare pickups + pitched tom separation."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.signal import butter, sosfiltfilt

from bandleader.music_kernel.drum_ear_nmf import transcribe_drums_spectral_nmf
from bandleader.music_kernel.functional_ear import BeatGrid


class TestDrumEarNMF(unittest.TestCase):
    def test_synthetic_snare_with_low_body_does_not_trigger_false_kick_while_real_kick_passes(self) -> None:
        sr = 44100
        y = np.zeros(int(4.0 * sr), dtype=np.float64)
        rng = np.random.default_rng(7)

        # 0.2..1.8 s: 8 marching snare hits (with low 95 Hz drumhead body + high wire snap, NO kick!)
        for k in range(8):
            i0 = int((0.25 + k * 0.18) * sr)
            n = int(0.045 * sr)
            t = np.arange(n) / float(sr)
            body = 0.25 * np.sin(2.0 * math.pi * 105.0 * t) * np.exp(-55.0 * t)
            wires = 0.70 * rng.standard_normal(n) * np.exp(-40.0 * t)
            y[i0 : i0 + n] += body + wires

        # 2.0, 2.5, 3.0, 3.5 s: 4 true stadium kicks (deep 58 Hz sub punch!) + backbeat snares at 2.5 & 3.5 s
        for t_k in (2.0, 2.5, 3.0, 3.5):
            i0 = int(t_k * sr)
            n = int(0.11 * sr)
            t = np.arange(n) / float(sr)
            f_sweep = 65.0 * np.exp(-32.0 * t) + 52.0
            kick = 0.95 * np.sin(2.0 * math.pi * np.cumsum(f_sweep) / sr) * np.exp(-18.0 * t)
            y[i0 : i0 + n] += kick

        for t_s in (2.5, 3.5):
            i0 = int(t_s * sr)
            n = int(0.045 * sr)
            t = np.arange(n) / float(sr)
            y[i0 : i0 + n] += 0.65 * rng.standard_normal(n) * np.exp(-40.0 * t)

        grid = BeatGrid(bpm=120.0, beat_times_s=tuple(0.5 * i for i in range(9)), downbeat_indices=(0, 4))
        rep = transcribe_drums_spectral_nmf(y, sr, grid)

        # Zero false kicks in the pure snare pickup [0.0, 1.90 s]!
        false_pickup_kicks = [n for n in rep.parts["kick"] if n.start_s < 1.90]
        self.assertEqual(len(false_pickup_kicks), 0, f"False kicks on snare pickup: {false_pickup_kicks}")
        # All 4 real kicks in [1.95, 3.60 s] detected (including simultaneous kick+snare at 2.5 & 3.5 s)!
        real_kicks = [n for n in rep.parts["kick"] if 1.95 <= n.start_s <= 3.60]
        self.assertEqual(len(real_kicks), 4, f"Expected 4 real kicks, got: {real_kicks}")
        self.assertGreaterEqual(len(rep.parts["snare"]), 9)

    def test_audience_applause_emits_zero_drum_hits_while_following_kit_groove_passes(self) -> None:
        sr = 44100
        y = np.zeros(int(6.0 * sr), dtype=np.float64)
        rng = np.random.default_rng(42)

        # 0.0..2.8 s: Dense live-hall audience applause (cupped palm claps 1000-4200 Hz, air-absorbed >5.2 kHz, zero <150 Hz sub)
        sos_clap = butter(4, [1000.0, 4100.0], btype="bandpass", fs=sr, output="sos")
        for _ in range(95):
            i0 = int(rng.uniform(0.05, 2.75) * sr)
            n_c = int(0.022 * sr)
            t_c = np.arange(n_c) / float(sr)
            pop = sosfiltfilt(sos_clap, rng.standard_normal(n_c)) * np.exp(-95.0 * t_c)
            y[i0 : i0 + n_c] += 0.28 * pop

        # 3.5..5.6 s: Real drum kit groove (58 Hz kick on 3.5, 4.5, 5.5 + 195 Hz/wire snare on 4.0, 5.0)
        for tk in (3.5, 4.5, 5.5):
            i0 = int(tk * sr)
            nk = int(0.11 * sr)
            t = np.arange(nk) / float(sr)
            f_sw = 62.0 * np.exp(-30.0 * t) + 52.0
            y[i0 : i0 + nk] += 0.90 * np.sin(2.0 * np.pi * np.cumsum(f_sw) / sr) * np.exp(-18.0 * t)
        for ts in (4.0, 5.0):
            i0 = int(ts * sr)
            ns = int(0.055 * sr)
            t = np.arange(ns) / float(sr)
            head = 0.34 * np.sin(2.0 * np.pi * 195.0 * t) * np.exp(-42.0 * t)
            wires = 0.62 * rng.standard_normal(ns) * np.exp(-38.0 * t)
            y[i0 : i0 + ns] += head + wires

        grid = BeatGrid(bpm=120.0, beat_times_s=tuple(0.5 * i for i in range(13)), downbeat_indices=(0, 4, 8))
        rep = transcribe_drums_spectral_nmf(y, sr, grid)

        applause_hits = [
            n for part_notes in rep.parts.values() for n in part_notes if n.start_s < 3.0
        ]
        self.assertEqual(len(applause_hits), 0, f"Audience applause triggered false drum hits: {applause_hits}")
        groove_kicks = [n for n in rep.parts["kick"] if n.start_s >= 3.3]
        groove_snares = [n for n in rep.parts["snare"] if n.start_s >= 3.3]
        false_snare_toms = [
            n for k in ("high_tom", "mid_tom", "low_tom") for n in rep.parts[k]
            if any(abs(n.start_s - ts) <= 0.04 for ts in (4.0, 5.0))
        ]
        self.assertEqual(len(groove_kicks), 3)
        self.assertGreaterEqual(len(groove_snares), 2)
        self.assertEqual(len(false_snare_toms), 0, f"195 Hz snare head mode triggered false toms: {false_snare_toms}")


if __name__ == "__main__":
    unittest.main()
