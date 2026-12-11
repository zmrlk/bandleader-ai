"""Tests for ear_gate.py: proves clean musical lines PASS while all 6 mutations & full_v1 FAIL."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bandleader.music_kernel.ear_gate import (
    GateNote,
    evaluate_symbolic_ear_gate,
    load_midi_as_gate_notes,
)
from bandleader.music_kernel.smf_utils import write_smf_type0
from bandleader.music_kernel.schema import ScoreNote


def _synth_harmonic_audio(notes: list[GateNote], sr: int = 22050, dur_s: float = 8.0) -> np.ndarray:
    """Synthesize clean additive-harmonic audio from known notes for controlled mutation tests."""
    n_s = int(round(dur_s * sr))
    y = np.zeros(n_s, dtype=np.float64)
    for n in notes:
        i0 = max(0, int(round(n.start_s * sr)))
        i1 = min(n_s, int(round(n.end_s * sr)))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0) / float(sr)
        f0 = 440.0 * (2.0 ** ((n.midi - 69) / 12.0))
        sig = np.zeros_like(t)
        for h, amp in ((1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12)):
            if f0 * h < 0.45 * sr:
                sig += amp * np.sin(2.0 * math.pi * f0 * h * t)
        # Smooth 15ms fade in/out
        fade = min(len(t) // 4, int(0.015 * sr))
        if fade > 1:
            sig[:fade] *= np.linspace(0.0, 1.0, fade)
            sig[-fade:] *= np.linspace(1.0, 0.0, fade)
        y[i0:i1] += 0.25 * sig
    return y


class TestEarGate(unittest.TestCase):
    def setUp(self) -> None:
        # Clean 4-bar Eb minor bass progression (Eb2 -> Gb2 -> Ab2 -> Bb2 -> Eb2 -> Gb2 -> Db2 -> Bb1)
        # BPM = 120 (0.5 s per beat, 2.0 s per bar)
        self.clean_notes = [
            GateNote(0.0, 1.0, 39),  # Eb2
            GateNote(1.0, 2.0, 42),  # Gb2
            GateNote(2.0, 3.0, 44),  # Ab2
            GateNote(3.0, 4.0, 46),  # Bb2
            GateNote(4.0, 5.0, 39),  # Eb2
            GateNote(5.0, 6.0, 42),  # Gb2
            GateNote(6.0, 7.0, 37),  # Db2
            GateNote(7.0, 8.0, 34),  # Bb1
        ]
        self.sr = 22050
        self.ref_audio = _synth_harmonic_audio(self.clean_notes, sr=self.sr, dur_s=8.0)

    def test_clean_musical_line_passes(self) -> None:
        rep = evaluate_symbolic_ear_gate(
            self.clean_notes,
            instrument="tuba",
            bpm=120.0,
            key_root=3,  # Eb minor
            key_mode="minor",
            ref_audio_mono=self.ref_audio,
            ref_sr=self.sr,
            window_start_s=0.0,
            window_end_s=8.0,
        )
        self.assertTrue(rep.passed, f"Clean control failed: {rep.violations}")
        self.assertGreater(rep.centered_chroma_fwd, 0.65)
        self.assertGreater(rep.time_order_margin, 0.30)

    def test_mutation_reversed_in_time_fails(self) -> None:
        reversed_notes = [
            GateNote(8.0 - n.end_s, 8.0 - n.start_s, n.midi) for n in self.clean_notes
        ]
        rep = evaluate_symbolic_ear_gate(
            reversed_notes,
            instrument="tuba",
            bpm=120.0,
            key_root=3,
            key_mode="minor",
            ref_audio_mono=self.ref_audio,
            ref_sr=self.sr,
            window_start_s=0.0,
            window_end_s=8.0,
        )
        self.assertFalse(rep.passed, "Time-reversed melody MUST FAIL!")
        codes = {v.code for v in rep.violations}
        self.assertIn("FAILED_TIME_ORDER", codes)

    def test_mutation_semitone_transposition_fails(self) -> None:
        shifted = [GateNote(n.start_s, n.end_s, n.midi + 1) for n in self.clean_notes]
        rep = evaluate_symbolic_ear_gate(
            shifted,
            instrument="tuba",
            bpm=120.0,
            key_root=3,
            key_mode="minor",
            ref_audio_mono=self.ref_audio,
            ref_sr=self.sr,
            window_start_s=0.0,
            window_end_s=8.0,
        )
        self.assertFalse(rep.passed, "+1 semitone transposition MUST FAIL!")
        codes = {v.code for v in rep.violations}
        self.assertIn("UNSUPPORTED_PITCH_CLASS", codes)
        self.assertIn("LOW_CENTERED_CHROMA", codes)

    def test_mutation_20ms_blips_fail(self) -> None:
        blipped = list(self.clean_notes)
        blipped[2] = GateNote(2.0, 2.02, 44)  # 20ms blip
        rep = evaluate_symbolic_ear_gate(
            blipped,
            instrument="tuba",
            bpm=120.0,
            key_root=3,
            key_mode="minor",
            ref_audio_mono=self.ref_audio,
            ref_sr=self.sr,
        )
        self.assertFalse(rep.passed)
        self.assertIn("MIN_DURATION", {v.code for v in rep.violations})

    def test_mutation_octave_pinball_fails(self) -> None:
        pinball = [
            GateNote(0.00, 0.14, 68),
            GateNote(0.14, 0.28, 80),
            GateNote(0.28, 0.42, 68),
            GateNote(0.42, 0.56, 80),
            GateNote(0.56, 0.70, 68),
        ]
        rep = evaluate_symbolic_ear_gate(
            pinball, instrument="trumpet", bpm=120.0, key_root=3, key_mode="minor"
        )
        self.assertFalse(rep.passed)
        codes = {v.code for v in rep.violations}
        self.assertIn("OCTAVE_PINBALL", codes)

    def test_mutation_out_of_range_tuba_fails(self) -> None:
        low_tuba = [GateNote(0.0, 1.0, 30), GateNote(1.0, 2.0, 39)]  # F#1 = midi 30!
        rep = evaluate_symbolic_ear_gate(
            low_tuba, instrument="tuba", bpm=120.0, key_root=3, key_mode="minor"
        )
        self.assertFalse(rep.passed)
        self.assertIn("OUT_OF_RANGE", {v.code for v in rep.violations})

    def test_write_smf_type0_prevents_same_pitch_overlap_chopping(self) -> None:
        # Simulate +20ms legato overlap on repeated Eb5 (midi 75)
        raw = [
            ScoreNote("v", "strings_violin", 1.00, 1.52, 1, 1.0, 75, 90, "lead", "legato"),
            ScoreNote("v", "strings_violin", 1.50, 2.02, 1, 2.0, 75, 90, "lead", "legato"),
            ScoreNote("v", "strings_violin", 2.00, 2.50, 1, 3.0, 75, 90, "lead", "legato"),
        ]
        with tempfile.TemporaryDirectory() as td:
            mid = write_smf_type0(Path(td) / "test.mid", raw, tempo_bpm=120.0)
            loaded = load_midi_as_gate_notes(mid, tempo_bpm=120.0)
        self.assertEqual(len(loaded), 3)
        for n in loaded:
            self.assertGreaterEqual(n.duration_s, 0.49, f"Note chopped to {n.duration_s:.3f}s!")
        rep = evaluate_symbolic_ear_gate(
            loaded, instrument="strings_violin", bpm=120.0, key_root=3, key_mode="minor"
        )
        self.assertEqual(rep.same_pitch_overlap_count, 0)
        self.assertEqual(rep.short_blip_count, 0)

    def test_full_v1_rejected_if_present(self) -> None:
        p = Path(__file__).resolve().parents[1] / "out/magic_in_you/full_v1/midi/full_rotary_lead_tpt.mid"
        if not p.exists():
            self.skipTest("full_v1 MIDI not present")
        notes = [n for n in load_midi_as_gate_notes(p) if 86.0 <= n.start_s <= 98.0]
        rep = evaluate_symbolic_ear_gate(
            notes, instrument="trumpet", bpm=146.0, key_root=3, key_mode="minor"
        )
        self.assertFalse(rep.passed, "Broken full_v1 chorus lead MUST BE REJECTED by ear_gate!")
        self.assertGreater(rep.short_blip_count + rep.octave_pinball_count, 0)


if __name__ == "__main__":
    unittest.main()
