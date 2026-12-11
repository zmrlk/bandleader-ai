"""Unit and metamorphic tests for functional_ear.py (zero librosa/soxr)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from bandleader.music_kernel.ear_gate import GateNote, evaluate_symbolic_ear_gate
from bandleader.music_kernel.functional_ear import (
    BeatGrid,
    analyze_functional_ear,
    arrange_chords_to_clean_voicing,
    extract_clean_lead_melody,
    extract_grid_drums,
)


def _synth_notes(notes: list[GateNote], sr: int = 22050, dur_s: float = 8.0) -> np.ndarray:
    y = np.zeros(int(round(dur_s * sr)), dtype=np.float64)
    for n in notes:
        i0 = max(0, int(round(n.start_s * sr)))
        i1 = min(len(y), int(round(n.end_s * sr)))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0) / float(sr)
        f0 = 440.0 * (2.0 ** ((n.midi - 69) / 12.0))
        sig = np.zeros_like(t)
        for h, amp in ((1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12)):
            if f0 * h < 0.45 * sr:
                sig += amp * np.sin(2.0 * math.pi * f0 * h * t)
        fade = min(len(t) // 4, int(0.015 * sr))
        if fade > 1:
            sig[:fade] *= np.linspace(0.0, 1.0, fade)
            sig[-fade:] *= np.linspace(1.0, 0.0, fade)
        y[i0:i1] += 0.22 * sig
    return y


def _build_progression(shift_semitones: int = 0) -> tuple[list[GateNote], list[GateNote]]:
    # 4-bar minor progression at 120 BPM (2s per bar): i -> VI -> iv -> V (Eb minor when shift=0)
    s = shift_semitones
    bass = [
        GateNote(0.0, 2.0, 39 + s),  # Eb2
        GateNote(2.0, 4.0, 35 + s),  # B1 (Cb)
        GateNote(4.0, 6.0, 44 + s),  # Ab2
        GateNote(6.0, 8.0, 46 + s),  # Bb2
    ]
    chords = [
        # Bar 1: Ebm (Eb4, Gb4, Bb4)
        GateNote(0.0, 1.98, 63 + s), GateNote(0.0, 1.98, 66 + s), GateNote(0.0, 1.98, 70 + s),
        # Bar 2: B maj (B3, Eb4, Gb4)
        GateNote(2.0, 3.98, 59 + s), GateNote(2.0, 3.98, 63 + s), GateNote(2.0, 3.98, 66 + s),
        # Bar 3: Abm (Ab3, B3, Eb4)
        GateNote(4.0, 5.98, 56 + s), GateNote(4.0, 5.98, 59 + s), GateNote(4.0, 5.98, 63 + s),
        # Bar 4: Bb maj (Bb3, D4, F4)
        GateNote(6.0, 7.98, 58 + s), GateNote(6.0, 7.98, 62 + s), GateNote(6.0, 7.98, 65 + s),
    ]
    return bass, chords


class TestFunctionalEar(unittest.TestCase):
    def test_recovers_key_chords_bass_and_passes_ear_gate(self) -> None:
        sr = 22050
        gt_bass, gt_chords = _build_progression(shift_semitones=0)
        bass_wav = _synth_notes(gt_bass, sr=sr, dur_s=8.0)
        harm_wav = _synth_notes(gt_chords, sr=sr, dur_s=8.0)
        zeros = np.zeros_like(bass_wav)

        res = analyze_functional_ear(
            harm_wav, bass_wav, zeros, sr, bass_instrument="tuba", hint_bpm=120.0
        )
        self.assertEqual(res.key_root, 3)  # Eb
        self.assertEqual(res.key_mode, "minor")
        self.assertGreaterEqual(len(res.bass_notes), 4)

        g_bass = evaluate_symbolic_ear_gate(
            res.bass_notes,
            instrument="tuba",
            bpm=res.beat_grid.bpm,
            key_root=res.key_root,
            key_mode=res.key_mode,
            ref_audio_mono=bass_wav,
            ref_sr=sr,
            window_start_s=0.0,
            window_end_s=8.0,
            chroma_fmin_hz=38.0,
            chroma_fmax_hz=340.0,
        )
        self.assertTrue(g_bass.passed, f"Bass failed ear_gate: {g_bass.violations}")

        voic = arrange_chords_to_clean_voicing(
            res.chords, instrument="horn", harmonic_mono=harm_wav, sr=sr
        )
        g_ch = evaluate_symbolic_ear_gate(
            voic,
            instrument="horn",
            bpm=res.beat_grid.bpm,
            key_root=res.key_root,
            key_mode=res.key_mode,
            ref_audio_mono=harm_wav + bass_wav,
            ref_sr=sr,
            window_start_s=0.0,
            window_end_s=8.0,
            monophonic=False,
        )
        self.assertTrue(g_ch.passed, f"Chords failed ear_gate: {g_ch.violations}")

    def test_metamorphic_plus_two_semitone_transposition(self) -> None:
        """Metamorphic invariant (Council #6): +2 semitone shift in input => +2 shift in key & bass."""
        sr = 22050
        b0, c0 = _build_progression(shift_semitones=0)
        b2, c2 = _build_progression(shift_semitones=2)
        z = np.zeros(int(8.0 * sr), dtype=np.float64)

        r0 = analyze_functional_ear(_synth_notes(c0, sr), _synth_notes(b0, sr), z, sr, hint_bpm=120.0)
        r2 = analyze_functional_ear(_synth_notes(c2, sr), _synth_notes(b2, sr), z, sr, hint_bpm=120.0)

        self.assertEqual((r0.key_root + 2) % 12, r2.key_root)
        self.assertEqual(r0.key_mode, r2.key_mode)
        # Dominant bass pitch classes in each 2-second bar must shift by exactly +2 semitones
        for bar_i in range(4):
            t_mid = bar_i * 2.0 + 1.0
            n0 = [n.midi for n in r0.bass_notes if n.start_s <= t_mid <= n.end_s]
            n2 = [n.midi for n in r2.bass_notes if n.start_s <= t_mid <= n.end_s]
            self.assertTrue(n0 and n2, f"Missing bass at bar {bar_i}")
            self.assertEqual((n0[0] + 2) % 12, n2[0] % 12)

    def test_anti_pinball_lead_ducks_during_loud_vocal_and_passes_gate(self) -> None:
        sr = 22050
        # 4-second melody in Eb minor: Eb5 -> Gb5 -> Ab5 -> Bb5 -> Eb5
        gt_lead = [
            GateNote(0.0, 0.8, 75),
            GateNote(0.8, 1.6, 78),
            GateNote(1.6, 2.4, 80),
            GateNote(2.4, 3.2, 82),
            GateNote(3.2, 4.0, 75),
        ]
        harm = _synth_notes(gt_lead, sr=sr, dur_s=4.0)
        # Loud vocal singing ONLY in 0.0-1.6 s -> lead MUST rest in 0.0-1.6 s and play in 1.6-4.0 s!
        voc = np.zeros_like(harm)
        t = np.arange(int(1.6 * sr)) / float(sr)
        voc[: len(t)] = 0.35 * np.sin(2.0 * math.pi * 311.13 * t)
        grid = BeatGrid(bpm=120.0, beat_times_s=tuple(0.5 * i for i in range(9)))
        res = analyze_functional_ear(harm, np.zeros_like(harm), np.zeros_like(harm), sr, hint_bpm=120.0)
        lead = extract_clean_lead_melody(
            harm, sr, grid, res.chords, 3, "minor", vocals_mono=voc, instrument="trumpet"
        )
        self.assertTrue(lead, "Lead must sound during the vocal gap (1.6-4.0s)")
        # Zero notes starting inside the loud vocal span [0.15, 1.40]
        inside_vocal = [n for n in lead if 0.15 <= n.start_s <= 1.40]
        self.assertEqual(len(inside_vocal), 0, f"Lead leaked over loud vocal: {inside_vocal}")
        rep = evaluate_symbolic_ear_gate(
            lead, instrument="trumpet", bpm=120.0, key_root=3, key_mode="minor",
            ref_audio_mono=harm, ref_sr=sr, window_start_s=0.0, window_end_s=4.0,
        )
        self.assertTrue(rep.passed, f"Clean lead failed ear_gate: {rep.violations}")

    def test_grid_drums_detects_fast_60ms_snare_roll(self) -> None:
        sr = 22050
        y = np.zeros(int(2.0 * sr), dtype=np.float64)
        rng = np.random.default_rng(42)
        # Inject 6 sharp snare-band transients spaced 60 ms apart (would be dropped by legacy 95ms detector!)
        for k in range(6):
            i0 = int(round((0.5 + k * 0.060) * sr))
            burst = rng.standard_normal(int(0.025 * sr)) * np.exp(-np.linspace(0.0, 5.0, int(0.025 * sr)))
            y[i0 : i0 + len(burst)] += 0.5 * burst
        grid = BeatGrid(bpm=120.0, beat_times_s=(0.0, 0.5, 1.0, 1.5, 2.0))
        dr = extract_grid_drums(y, sr, grid)
        self.assertGreaterEqual(len(dr["snare"]), 5, f"Missed fast 60ms snare roll: {len(dr['snare'])}")
        self.assertGreaterEqual(sum(1 for n in dr["snare"] if n.articulation == "flam"), 4)


if __name__ == "__main__":
    unittest.main()
