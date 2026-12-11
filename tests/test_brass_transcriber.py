"""Unit tests for brass_transcriber v2 (positive + negative acoustic physics tests)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from bandleader.music_kernel.brass_transcriber import (
    extract_decoupled_expression,
    transcribe_brass_slice,
)


def _synth_brass_note(
    t: np.ndarray,
    t0: float,
    t1: float,
    midi: int,
    amp: float = 0.25,
    *,
    tuba_profile: bool = False,
) -> np.ndarray:
    """Synthesize a clean multi-harmonic brass tone with realistic attack/release envelope."""
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    env = np.zeros_like(t)
    mask = (t >= t0) & (t <= t1)
    if not np.any(mask):
        return env
    tm = t[mask] - t0
    dur = max(1e-3, t1 - t0)
    atk = np.clip(tm / 0.025, 0.0, 1.0)
    rel = np.clip((dur - tm) / 0.030, 0.0, 1.0)
    env[mask] = atk * rel
    sig = np.zeros_like(t)
    for h in range(1, 9):
        fh = f0 * h
        if fh > 12000.0:
            break
        w = (fh / (fh + 135.0)) / (h ** 0.30) if tuba_profile else (1.14 if h in (2, 3) else 1.0) / (h ** 0.62)
        sig += w * np.sin(2.0 * np.pi * fh * t)
    return amp * env * sig / (np.max(np.abs(sig)) + 1e-12)


class TestBrassTranscriberV2(unittest.TestCase):
    def test_repeated_same_pitch_and_tuba_bb1(self) -> None:
        sr = 48000
        dur = 2.6
        t = np.arange(int(sr * dur), dtype=np.float64) / sr

        # Repeated same-pitch Bb5 (82) x3 over held horn chord (58, 70) + tuba Eb2 (39) -> Bb1 (34)
        other = (
            _synth_brass_note(t, 0.20, 0.44, 82, 0.40)
            + _synth_brass_note(t, 0.50, 0.74, 82, 0.42)
            + _synth_brass_note(t, 0.80, 1.08, 82, 0.44)
            + _synth_brass_note(t, 1.15, 1.65, 78, 0.42)
            + _synth_brass_note(t, 0.20, 1.65, 70, 0.16)
            + _synth_brass_note(t, 0.20, 1.65, 58, 0.16)
        )
        bass = _synth_brass_note(t, 0.20, 1.10, 39, 0.45, tuba_profile=True) + _synth_brass_note(
            t, 1.15, 2.20, 34, 0.45, tuba_profile=True
        )

        with tempfile.TemporaryDirectory() as td:
            op = Path(td) / "other.wav"
            bp = Path(td) / "bass.wav"
            sf.write(op, np.stack([other, other], axis=-1), sr)
            sf.write(bp, np.stack([bass, bass], axis=-1), sr)
            ext = transcribe_brass_slice(op, bp, offset_s=0.0, duration_s=dur)

        # Must separate all 3 repeated Bb5 attacks AND detect Gb5 (78)
        lead_pitches = [n.midi for n in ext.lead_notes]
        self.assertGreaterEqual(lead_pitches.count(82), 3, f"Expected >=3 repeated Bb5(82), got {lead_pitches}")
        self.assertIn(78, lead_pitches)

        # Must correctly distinguish Tuba Eb2 (39) and Bb1 (34) without Bb2 octave error
        bass_pitches = [n.midi for n in ext.bass_notes]
        self.assertIn(39, bass_pitches, f"Missing Eb2(39) in {bass_pitches}")
        self.assertIn(34, bass_pitches, f"Missing Bb1(34) in {bass_pitches}")

        # Must detect inner chord tones (58 and/or 70)
        chord_pitches = {n.midi for n in ext.chord_notes}
        self.assertTrue(58 in chord_pitches or 70 in chord_pitches, f"Expected chord tones 58/70, got {chord_pitches}")

    def test_silence_produces_zero_notes_negative(self) -> None:
        sr = 48000
        z = np.zeros((sr, 2), dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            op = Path(td) / "other.wav"
            bp = Path(td) / "bass.wav"
            sf.write(op, z, sr)
            sf.write(bp, z, sr)
            ext = transcribe_brass_slice(op, bp, offset_s=0.0, duration_s=1.0)
        self.assertEqual(ext.lead_notes, [])
        self.assertEqual(ext.bass_notes, [])
        self.assertEqual(ext.chord_notes, [])

    def test_decoupled_cc1_tracks_brightness_independently_of_volume(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float64) / sr
        # Equal RMS loudness across 0-1s (dark 300 Hz) vs 1-2s (bright 300 Hz + 2400 Hz overtones)
        dark = 0.25 * np.sin(2.0 * np.pi * 300.0 * t[:sr])
        bright = 0.18 * np.sin(2.0 * np.pi * 300.0 * t[sr:]) + 0.175 * np.sin(2.0 * np.pi * 2400.0 * t[sr:])
        y = np.concatenate([dark, bright])
        expr = extract_decoupled_expression(y, sr, step_s=0.05)
        first_half = expr.times_s < 0.85
        second_half = expr.times_s > 1.15
        self.assertGreater(
            float(np.mean(expr.cc1_curve[second_half])),
            float(np.mean(expr.cc1_curve[first_half])) + 20.0,
        )


if __name__ == "__main__":
    unittest.main()
