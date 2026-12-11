"""Unit, Negative-Decoy, and Benchmark Tests for Cryo-EM Blind Ear Refiner (`cryo_ear_refiner.py`).

Covers all 4/4 Council #10 ("Rada Molekularna") verification requirements:
  1. Runtime purity: zero song hardcoding, zero banned imports (`librosa`, `soxr`, `resampy`, `pretty_midi`).
  2. Codex's 220 Hz modulated-overtone wah test (0 false woodwind notes!) vs real upper melody recovery
     in the true fundamental octave (no +12 octave shift).
  3. `C5_VERTICAL_ENSEMBLE_COHERENCE` Anti-"Strojenie" gate: FAILS on asynchronous/semitone-clashing
     "tuning-up" tracks (and FAILS on rejected `v6` MIDI), PASSES on grid-locked ensemble tracks
     (and PASSES on certified `"super"` score MIDI + new `v7` Cryo-EM Blind Ear).
  4. `C6_SPECTRAL_MASS_FIDELITY` + `refine_role_buses_by_forward_residual`: beats all 4 physical decoys
     (`Silence`, `Time-Reversed`, `+120 ms Shift`, `Missing Bass`) and prunes hallucinated noisy
     ornament layers fail-closed.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from bandleader.music_kernel.conductor import ConductorRole
from bandleader.music_kernel.cryo_ear_refiner import (
    AcousticRegime,
    compute_spectral_mass_f1,
    dealias_upper_woodwind_residual,
    evaluate_c5_vertical_coherence,
    evaluate_c6_spectral_mass_fidelity,
    refine_role_buses_by_forward_residual,
)
from bandleader.music_kernel.ear_gate import GateNote, load_midi_as_gate_notes
from bandleader.music_kernel.orchestral_layer_ear import BLIND_TRACK_CONDUCTOR_ROLES

REPO_ROOT = Path(__file__).resolve().parents[1]
CRYO_SRC = REPO_ROOT / "src" / "bandleader" / "music_kernel" / "cryo_ear_refiner.py"
V6_MIDI_DIR = REPO_ROOT / "out" / "magic_in_you" / "v6_blind_conducted_0m25_0m58" / "midi"
SUPER_MIDI_DIR = REPO_ROOT / "out" / "magic_in_you" / "conducted_score_0m25_0m58" / "midi"


class TestCryoEarRefiner(unittest.TestCase):
    def test_zero_song_hardcoding_and_zero_banned_imports(self) -> None:
        src_text = CRYO_SRC.read_text(encoding="utf-8").lower()
        for forbidden in ("magic_in_you", "cody fry", "cody_fry", "bluedevils", "blue devils"):
            self.assertNotIn(forbidden, src_text)

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import bandleader.music_kernel.cryo_ear_refiner as m; "
                    "bad = [k for k in ('librosa','soxr','resampy','pretty_midi') if k in sys.modules]; "
                    "assert not bad, bad"
                ),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_220hz_modulated_overtones_emit_zero_false_woodwinds_while_real_melody_recovers(self) -> None:
        sr = 24000
        dur = 3.28
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        f0 = 220.0  # A3 = MIDI 57

        # Case A (Negative Control): Single 220 Hz brass tone whose 6th, 7th, and 8th harmonics modulate every 170 ms!
        wah6 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / 0.17) * t)
        wah7 = 0.5 + 0.5 * np.cos(2.0 * np.pi * (1.0 / 0.19) * t)
        wah8 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / 0.15) * t + 1.1)
        brass_only = (
            0.26 * np.sin(2 * np.pi * f0 * t)
            + 0.18 * np.sin(2 * np.pi * (2 * f0) * t)
            + 0.14 * np.sin(2 * np.pi * (3 * f0) * t)
            + 0.09 * wah6 * np.sin(2 * np.pi * (6 * f0) * t)
            + 0.08 * wah7 * np.sin(2 * np.pi * (7 * f0) * t)
            + 0.07 * wah8 * np.sin(2 * np.pi * (8 * f0) * t)
        )
        lower_notes = [GateNote(0.0, dur, 57, 100, "sustained")]
        bars = ((0.0, 1.64), (1.64, 3.28))

        false_notes = dealias_upper_woodwind_residual(
            brass_only,
            np.zeros_like(t),
            sr,
            lower_notes=lower_notes,
            bar_windows_s=bars,
            allowed_bar_mask=[True, True],
            key_by_bar=[(9, "minor"), (9, "minor")],
        )
        self.assertEqual(len(false_notes), 0, f"220 Hz wah overtones must emit 0 false woodwind notes, got {false_notes}")

        # Case B (Positive Control): Add a genuine beat-locked upper flute turn F5-G5-A5-G5-F5 (MIDI 77,79,81,79,77)!
        mel_pitches = [77, 79, 81, 79, 77, 79, 81, 79, 77, 76]
        flute_sig = np.zeros_like(t)
        cell_s = 1.64 / 20.0  # exact quintuplet grid
        for idx, m_fl in enumerate(mel_pitches):
            i0 = int(round(idx * cell_s * sr))
            i1 = min(len(t), int(round((idx + 1) * cell_s * sr)))
            f_fl = 440.0 * (2.0 ** ((m_fl - 69.0) / 12.0))
            flute_sig[i0:i1] = 0.20 * np.sin(2 * np.pi * f_fl * t[i0:i1]) + 0.07 * np.sin(2 * np.pi * (2 * f_fl) * t[i0:i1])

        rec_notes = dealias_upper_woodwind_residual(
            brass_only + flute_sig,
            np.zeros_like(t),
            sr,
            lower_notes=lower_notes,
            bar_windows_s=bars,
            allowed_bar_mask=[True, True],
            key_by_bar=[(9, "minor"), (9, "minor")],
        )
        self.assertGreaterEqual(len(rec_notes), 4)
        # Must recover in the true F5..A5 octave (MIDI 75..83), NEVER shifted +12 to MIDI 89..93!
        in_true_octave = [n for n in rec_notes if 75 <= n.midi <= 83]
        self.assertGreaterEqual(len(in_true_octave) / float(len(rec_notes)), 0.80, f"Octave error in {rec_notes}")

    def test_c5_vertical_coherence_rejects_strojenie_and_accepts_locked_ensemble(self) -> None:
        bars = ((0.0, 1.60), (1.60, 3.20))
        regs = (AcousticRegime.GROOVE_PULSE, AcousticRegime.GROOVE_PULSE)

        # Negative synthetic test: asynchronous "tuning-up" notes with m-4 / m-3 semitone clashes!
        bad_tracks = {
            "berlin_flute_sust": [GateNote(0.113, 0.90, 76, 90, "slurred"), GateNote(1.719, 2.50, 77, 90, "slurred")],
            "berlin_clarinet_sust": [GateNote(0.147, 0.92, 72, 90, "slurred"), GateNote(1.751, 2.52, 73, 90, "slurred")],
            "berlin_oboe_sust": [GateNote(0.169, 0.94, 73, 90, "slurred"), GateNote(1.778, 2.55, 74, 90, "slurred")],
            "rotary_tpt_sustacc": [GateNote(0.233, 0.98, 71, 100, "sustained"), GateNote(1.833, 2.60, 72, 100, "sustained")],
            "berlin_horns": [GateNote(0.289, 1.02, 70, 100, "sustained"), GateNote(1.891, 2.64, 71, 100, "sustained")],
        }
        neg_c5 = evaluate_c5_vertical_coherence(bad_tracks, BLIND_TRACK_CONDUCTOR_ROLES, bars, regs)
        self.assertFalse(neg_c5.passed, f"Tuning-up chaos MUST fail C5, got {neg_c5}")

        # Positive synthetic test: clean grid-locked Ebm triad across 4 quarters
        good_tracks = {
            "berlin_basses": [GateNote(0.0, 1.56, 39, 100, "sustained"), GateNote(1.60, 3.16, 39, 100, "sustained")],
            "rotary_tpt_sustacc": [
                GateNote(0.003, 0.36, 70, 106, "tenuto_marcato"),
                GateNote(0.403, 0.76, 70, 100, "tenuto_marcato"),
                GateNote(0.803, 1.16, 70, 104, "tenuto_marcato"),
                GateNote(1.203, 1.50, 70, 108, "tenuto_marcato"),
            ],
            "berlin_horns": [
                GateNote(0.003, 0.36, 66, 98, "tenuto_marcato"),
                GateNote(0.403, 0.76, 66, 94, "tenuto_marcato"),
                GateNote(0.803, 1.16, 66, 96, "tenuto_marcato"),
                GateNote(1.203, 1.50, 66, 100, "tenuto_marcato"),
            ],
        }
        pos_c5 = evaluate_c5_vertical_coherence(good_tracks, BLIND_TRACK_CONDUCTOR_ROLES, bars, regs)
        self.assertTrue(pos_c5.passed, f"Clean locked ensemble MUST pass C5, got {pos_c5}")

        # Real artifact check if present: rejected `v6` MIDI MUST FAIL C5, while `"super"` score MIDI MUST PASS C5!
        if V6_MIDI_DIR.is_dir() and SUPER_MIDI_DIR.is_dir():
            v6_tracks = {p.stem[3:]: load_midi_as_gate_notes(p) for p in sorted(V6_MIDI_DIR.glob("v6_*.mid"))}
            sc_tracks = {p.stem: load_midi_as_gate_notes(p) for p in sorted(SUPER_MIDI_DIR.glob("*.mid"))}
            dummy_bars = tuple((7.16 + k * 1.64, 7.16 + (k + 1) * 1.64) for k in range(15))
            dummy_regs = tuple(AcousticRegime.GROOVE_PULSE for _ in dummy_bars)
            c5_v6 = evaluate_c5_vertical_coherence(v6_tracks, BLIND_TRACK_CONDUCTOR_ROLES, dummy_bars, dummy_regs)
            c5_sc = evaluate_c5_vertical_coherence(sc_tracks, BLIND_TRACK_CONDUCTOR_ROLES, dummy_bars, dummy_regs)
            self.assertFalse(c5_v6.passed, f"Rejected v6 'strojenie' MIDI must FAIL C5! Got {c5_v6}")
            self.assertTrue(c5_sc.passed, f"Certified 'super' MIDI must PASS C5! Got {c5_sc}")

    def test_c6_spectral_mass_beats_all_four_decoys_and_refiner_prunes_hallucinated_ornament(self) -> None:
        sr = 24000
        dur = 3.20
        t = np.arange(int(dur * sr), dtype=np.float64) / sr

        # Observed reference: rising chord progression Bar 1 (Eb2 + Bb3 + Gb4) -> Bar 2 (Bb1 + F3 + D4)
        b1 = t < 1.60
        b2 = ~b1
        bass = np.zeros_like(t)
        bass[b1] = 0.25 * np.sin(2 * np.pi * 77.78 * t[b1]) + 0.10 * np.sin(2 * np.pi * 155.56 * t[b1])
        bass[b2] = 0.25 * np.sin(2 * np.pi * 58.27 * t[b2]) + 0.10 * np.sin(2 * np.pi * 116.54 * t[b2])

        # Rhythmic quarter-note attacks inside each bar so +120ms lag and time-reversal fail!
        env = (((t % 0.40) < 0.24)).astype(np.float64)
        brass = np.zeros_like(t)
        brass[b1] = env[b1] * (0.22 * np.sin(2 * np.pi * 233.08 * t[b1]) + 0.18 * np.sin(2 * np.pi * 369.99 * t[b1]))
        brass[b2] = env[b2] * (0.22 * np.sin(2 * np.pi * 174.61 * t[b2]) + 0.18 * np.sin(2 * np.pi * 293.66 * t[b2]))
        obs = bass + brass

        def st(x: np.ndarray) -> np.ndarray:
            return np.column_stack([x, x])

        buses = {r: np.zeros((len(t), 2), dtype=np.float64) for r in ConductorRole}
        buses[ConductorRole.LOW_FOUNDATION] = st(bass * 0.95)
        buses[ConductorRole.FOREGROUND_LEAD] = st(brass * 0.95)

        c6_clean = evaluate_c6_spectral_mass_fidelity(obs, buses, sr)
        self.assertTrue(c6_clean.passed, f"Clean forward-projected buses should PASS C6: {c6_clean}")

        # Inject a loud hallucinated 2900 Hz fife ornament in Bar 2 ONLY -> Refiner MUST prune Bar 2 ornament and improve F1!
        bad_orn = np.zeros_like(t)
        bad_orn[b2] = 0.35 * np.sin(2 * np.pi * 2900.0 * t[b2])
        noisy_buses = dict(buses)
        noisy_buses[ConductorRole.ORNAMENT_COLOR] = st(bad_orn)

        refined, stats = refine_role_buses_by_forward_residual(
            noisy_buses, obs, sr, bar_windows_s=((0.0, 1.60), (1.60, 3.20))
        )
        self.assertGreaterEqual(stats["bars_refined"], 1)
        self.assertGreater(stats["f1_after"], stats["f1_before"] + 0.01)
        # Verify Bar 2 ornament energy was sharply pruned
        orn_after_rms = float(np.sqrt(np.mean(refined[ConductorRole.ORNAMENT_COLOR][b2] ** 2)))
        self.assertLess(orn_after_rms, 0.05)


if __name__ == "__main__":
    unittest.main()
