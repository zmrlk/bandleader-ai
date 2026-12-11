"""Unit & Negative Audio Tests for Two-Pass Orchestral ConductorEngine (`music_kernel.conductor`)."""

from __future__ import annotations

import unittest

import numpy as np

from bandleader.music_kernel.conductor import (
    ConductorRole,
    compile_hermite_cc_arc,
    conduct_rendered_stems,
    conduct_symbolic_tracks,
    evaluate_conductor_audio_gates,
)
from bandleader.music_kernel.ear_gate import GateNote


class TestConductorEngine(unittest.TestCase):
    def test_pass1_legato_overlap_and_tenuto_phrase_contour(self) -> None:
        tracks = {
            "flute_sust": [
                GateNote(1.00, 1.08, 82, 100, "slurred"),
                GateNote(1.08, 1.16, 84, 100, "slurred"),
                GateNote(1.16, 1.24, 82, 100, "slurred"),
            ],
            "brass_marc": [
                GateNote(2.00, 2.37, 70, 114, "tenuto_marcato"),
                GateNote(2.41, 2.78, 69, 114, "tenuto_marcato"),
                GateNote(2.82, 3.19, 70, 114, "tenuto_marcato"),
                GateNote(3.23, 3.60, 66, 114, "tenuto_marcato"),
            ],
        }
        roles = {
            "flute_sust": ConductorRole.ORNAMENT_COLOR,
            "brass_marc": ConductorRole.FOREGROUND_LEAD,
        }
        out = conduct_symbolic_tracks(tracks, roles, bar_windows_s=[(2.00, 3.64)])
        fl = out["flute_sust"]
        # First note overlaps into second note (+20 ms legato) and inner slurred notes taper velocity!
        self.assertGreater(fl[0].end_s, fl[1].start_s)
        self.assertLess(fl[1].velocity, fl[0].velocity)

        br = out["brass_marc"]
        # Beat 2 chromatic lean is softer than Beat 1 & Beat 4 lift (anti-march contour!)
        self.assertLess(br[1].velocity, br[0].velocity)
        self.assertGreater(br[3].velocity, br[1].velocity)

    def test_pass2_tames_screaming_whistle_flute_and_protects_solo_gap(self) -> None:
        sr = 48000
        dur = 4.0
        t = np.arange(int(dur * sr), dtype=np.float64) / sr

        # First 2.0s: Brass (440 Hz + 880 Hz) plays together with a +18 dB screaming 3200 Hz fife!
        # Next 2.0s (2.0..4.0s): Brass rests, flute plays a quiet lyrical solo (must NOT be ducked!).
        brass_sig = np.zeros_like(t)
        active_br = t < 2.0
        brass_sig[active_br] = 0.12 * np.sin(2.0 * np.pi * 440.0 * t[active_br]) + 0.06 * np.sin(2.0 * np.pi * 880.0 * t[active_br])

        bass_sig = np.zeros_like(t)
        bass_sig[active_br] = 0.16 * np.sin(2.0 * np.pi * 110.0 * t[active_br])

        fife_sig = np.zeros_like(t)
        fife_sig[active_br] = 0.85 * np.sin(2.0 * np.pi * 3200.0 * t[active_br])  # Way too loud (+17 dB over brass!)
        fife_sig[~active_br] = 0.04 * np.sin(2.0 * np.pi * 1200.0 * t[~active_br]) # Quiet solo when brass rests

        # Drum track with real beat-to-beat contrast
        drum_sig = np.zeros_like(t)
        for k, amp in enumerate((0.25, 0.04, 0.18, 0.03, 0.24, 0.05, 0.20, 0.03)):
            i0 = int(k * 0.25 * sr)
            i1 = min(len(t), i0 + int(0.06 * sr))
            drum_sig[i0:i1] = amp * np.sin(2.0 * np.pi * 180.0 * t[i0:i1])

        def st(m: np.ndarray) -> np.ndarray:
            return np.column_stack([m, m])

        # Negative test: UNCONDUCTED raw buses MUST FAIL C2_ANTI_WHISTLE!
        raw_buses = {r: np.zeros((len(t), 2), dtype=np.float64) for r in ConductorRole}
        raw_buses[ConductorRole.FOREGROUND_LEAD] = st(brass_sig)
        raw_buses[ConductorRole.LOW_FOUNDATION] = st(bass_sig)
        raw_buses[ConductorRole.ORNAMENT_COLOR] = st(fife_sig)
        raw_buses[ConductorRole.RHYTHM_KIT] = st(drum_sig)
        neg_gate = evaluate_conductor_audio_gates(raw_buses, sr)
        self.assertFalse(neg_gate.c2_anti_whistle_ok, "Unconducted screaming fife should FAIL C2!")

        # Positive test: CONDUCTED buses tame the screaming fife and PASS all 4 gates!
        stems = {"tpt": st(brass_sig), "tuba": st(bass_sig), "flute": st(fife_sig), "kit": st(drum_sig)}
        roles = {
            "tpt": ConductorRole.FOREGROUND_LEAD,
            "tuba": ConductorRole.LOW_FOUNDATION,
            "flute": ConductorRole.ORNAMENT_COLOR,
            "kit": ConductorRole.RHYTHM_KIT,
        }
        cond_buses, reps = conduct_rendered_stems(stems, roles, sr)
        pos_gate = evaluate_conductor_audio_gates(cond_buses, sr)
        self.assertTrue(pos_gate.c1_low_pyramid_ok, f"C1 failed: {pos_gate}")
        self.assertTrue(pos_gate.c2_anti_whistle_ok, f"C2 failed: {pos_gate}")
        self.assertLess(pos_gate.ornament_energy_share, 0.10)

        # Verify solo flute window (2.6..3.8s, after 350ms release) is audible and NOT muted!
        solo_rms = float(np.sqrt(np.mean(cond_buses[ConductorRole.ORNAMENT_COLOR][int(2.6 * sr) : int(3.8 * sr)] ** 2)))
        self.assertGreater(solo_rms, 1e-4)

    def test_hermite_cc_arc_monotonic(self) -> None:
        ccs = compile_hermite_cc_arc([(0.0, 50, 52), (1.0, 120, 124)], step_s=0.10)
        c11_vals = [c.value for c in ccs if c.cc == 11]
        self.assertEqual(c11_vals[0], 52)
        self.assertEqual(c11_vals[-1], 124)
        self.assertEqual(c11_vals, sorted(c11_vals))

    def test_c4_rejects_military_march_and_ignores_macro_verse_gaps(self) -> None:
        sr = 24000
        dur_s = 30.0
        t = np.arange(int(dur_s * sr), dtype=np.float64) / sr
        carrier = 0.22 * np.sin(2.0 * np.pi * 220.0 * t) + 0.16 * np.sin(2.0 * np.pi * 110.0 * t)

        def _buses(lead_mono: np.ndarray) -> dict[ConductorRole, np.ndarray]:
            b = {r: np.zeros((len(t), 2), dtype=np.float64) for r in ConductorRole}
            b[ConductorRole.FOREGROUND_LEAD] = np.column_stack([lead_mono, lead_mono])
            b[ConductorRole.LOW_FOUNDATION] = np.column_stack([0.8 * lead_mono, 0.8 * lead_mono])
            return b

        # 1) Negative decoy: periodic half-bar (0.82 s) military march oom-pah MUST FAIL C4!
        march_env = np.where((t % 0.82) < 0.26, 1.0, 0.08)
        march_rep = evaluate_conductor_audio_gates(
            _buses(carrier * march_env), sr, shout_windows_s=[(1.64, 14.76)], bar_dur_s=1.64
        )
        self.assertFalse(march_rep.c4_anti_march_groove_ok, f"Military march decoy MUST fail C4: {march_rep}")

        # 2) Positive multi-section form: two non-march phrasing shout sections separated by a 14s quiet verse MUST PASS C4!
        phrase_env = np.zeros_like(t) + 0.02
        # Irregular syncopated + sustained phrasing inside [1.64..6.56] and [21.32..26.24]
        for s0, s1, amp in ((1.64, 2.95, 0.9), (3.15, 3.45, 0.7), (3.90, 6.40, 1.0), (21.32, 22.10, 0.85), (22.55, 26.10, 0.95)):
            phrase_env[(t >= s0) & (t < s1)] = amp
        multi_rep = evaluate_conductor_audio_gates(
            _buses(carrier * phrase_env), sr, shout_windows_s=[(1.64, 6.56), (21.32, 26.24)], bar_dur_s=1.64
        )
        self.assertTrue(multi_rep.c4_anti_march_groove_ok, f"Non-march multi-section form failed C4: {multi_rep}")


if __name__ == "__main__":
    unittest.main()
