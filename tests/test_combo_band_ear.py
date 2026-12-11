"""Red-to-Green Unit Tests for Stem-Licensed Combo Band v9, YIN SFZ Tuning, HMM Licensing & Gates C7..C9."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pretty_midi

from bandleader.music_kernel.combo_band_ear import (
    EnsembleProfile,
    _physical_strum_times,
    classify_ensemble_profile,
    evaluate_perceptual_gates_c7_c9,
    transcribe_and_render_combo_band_v9,
)
from bandleader.music_kernel.ear_gate import GateNote, compute_harmonic_chroma
from bandleader.music_kernel.functional_ear import BeatGrid, decode_beat_chords_hmm
from bandleader.sfz_engine import (
    DEFAULT_ELECTRIC_BASS_ROOT,
    DEFAULT_SALAMANDER_ROOT,
    DEFAULT_SHINY_ELECTRIC_GTR_ROOT,
    DEFAULT_VIRTUOSITY_ROOT,
    KaroryferElectricBass,
    KaroryferElectricGuitar,
    SalamanderGrandPiano,
)


def _yin_f0_hz(sig: np.ndarray, sr: int, fmin_hz: float = 40.0, fmax_hz: float = 600.0) -> float:
    """Autocorrelation / YIN difference-function fundamental estimator for tuning verification."""
    mono = sig.mean(axis=1) if sig.ndim > 1 else sig
    i0 = int(0.06 * sr)
    i1 = min(len(mono), int(0.46 * sr))
    x = np.asarray(mono[i0:i1], dtype=np.float64)
    x = x - float(np.mean(x))
    n = len(x)
    tau_min = max(2, int(sr / fmax_hz))
    tau_max = min(n // 2, int(sr / fmin_hz))
    d = np.zeros(tau_max + 1, dtype=np.float64)
    for tau in range(1, tau_max + 1):
        diff = x[: n - tau] - x[tau:]
        d[tau] = float(np.dot(diff, diff))
    cmnd = np.ones_like(d)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += d[tau]
        cmnd[tau] = d[tau] * tau / max(1e-12, running)
    best_tau = tau_min + int(np.argmin(cmnd[tau_min : tau_max + 1]))
    for tau in range(tau_min, tau_max):
        if cmnd[tau] < 0.12 and cmnd[tau] <= cmnd[tau + 1]:
            best_tau = tau
            break
    return float(sr) / float(best_tau)


def _synth_harmonic_tone(sr: int, t0: float, t1: float, n_total: int, midi_p: int, amp: float) -> np.ndarray:
    out = np.zeros(n_total, dtype=np.float64)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(n_total, int(round(t1 * sr)))
    if i1 <= i0 + 16:
        return out
    t = np.arange(i1 - i0, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
    env = np.minimum(1.0, t / 0.008) * np.exp(-t * 2.4)
    sig = np.zeros_like(t)
    for k, w in ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10)):
        if k * f0 < 0.45 * sr:
            sig += w * np.sin(2.0 * math.pi * k * f0 * t)
    out[i0:i1] = amp * env * sig
    return out


class TestComboBandEarV9(unittest.TestCase):
    def test_karoryfer_bass_and_guitar_yin_fundamental_tuning(self) -> None:
        if not (
            DEFAULT_ELECTRIC_BASS_ROOT.is_dir()
            and DEFAULT_SHINY_ELECTRIC_GTR_ROOT.is_dir()
            and DEFAULT_SALAMANDER_ROOT.is_dir()
        ):
            self.skipTest("Optional local SFZ libraries not installed")
        sr = 48000
        bass_sfz = KaroryferElectricBass(sr=sr)
        inst_b = pretty_midi.Instrument(program=33)
        inst_b.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.02, end=0.65))  # C2 = 65.41 Hz
        wav_b = bass_sfz.render_instrument(inst_b, 0.75).T
        f0_b = _yin_f0_hz(wav_b, sr, fmin_hz=45.0, fmax_hz=180.0)
        self.assertAlmostEqual(f0_b, 65.41, delta=3.0)

        gtr_sfz = KaroryferElectricGuitar(sr=sr)
        inst_g = pretty_midi.Instrument(program=27)
        inst_g.notes.append(pretty_midi.Note(velocity=96, pitch=45, start=0.02, end=0.65))  # A2 = 110.00 Hz
        wav_g = gtr_sfz.render_instrument(inst_g, 0.75).T
        f0_g = _yin_f0_hz(wav_g, sr, fmin_hz=75.0, fmax_hz=260.0)
        self.assertAlmostEqual(f0_g, 110.0, delta=4.5)

        pno_sfz = SalamanderGrandPiano(sr=sr)
        inst_p = pretty_midi.Instrument(program=0)
        inst_p.notes.append(pretty_midi.Note(velocity=92, pitch=57, start=0.02, end=0.65))  # A3 = 220.00 Hz
        wav_p = pno_sfz.render_instrument(inst_p, 0.75).T
        f0_p = _yin_f0_hz(wav_p, sr, fmin_hz=150.0, fmax_hz=350.0)
        self.assertAlmostEqual(f0_p, 220.0, delta=6.0)

    def test_ensemble_profiler_separates_combo_from_big_band(self) -> None:
        sr = 44100
        dur = 8.0
        n = int(dur * sr)
        pno = _synth_harmonic_tone(sr, 0.0, 4.0, n, 65, 0.22) + _synth_harmonic_tone(sr, 4.0, 8.0, n, 60, 0.22)
        gtr = _synth_harmonic_tone(sr, 0.5, 4.0, n, 69, 0.18) + _synth_harmonic_tone(sr, 4.5, 8.0, n, 64, 0.18)
        bas = _synth_harmonic_tone(sr, 0.0, 4.0, n, 41, 0.25) + _synth_harmonic_tone(sr, 4.0, 8.0, n, 36, 0.25)
        rng = np.random.default_rng(42)
        drm = rng.normal(0.0, 0.05, size=n)
        # `other` has only faint correlated bleed from piano+guitar (-34 dB down)
        other_bleed = 0.02 * pno + 0.02 * gtr
        stems_combo = {
            "piano": pno,
            "guitar": gtr,
            "bass": bas,
            "drums": drm,
            "vocals": np.zeros(n),
            "other": other_bleed,
        }
        rep_combo = classify_ensemble_profile(stems_combo, sr)
        self.assertEqual(rep_combo.profile, EnsembleProfile.COMBO_BAND)
        self.assertNotIn("brass", rep_combo.licensed_families)

        # Now add an independent loud brass choir in `other` (orthogonal pitches Bb4+D5+F5)
        brass_other = (
            _synth_harmonic_tone(sr, 0.0, 8.0, n, 70, 0.24)
            + _synth_harmonic_tone(sr, 0.0, 8.0, n, 74, 0.22)
            + _synth_harmonic_tone(sr, 0.0, 8.0, n, 77, 0.20)
        )
        stems_orch = dict(stems_combo, other=brass_other, piano=pno * 0.05, guitar=gtr * 0.05)
        rep_orch = classify_ensemble_profile(stems_orch, sr)
        self.assertEqual(rep_orch.profile, EnsembleProfile.BIG_BAND_ORCHESTRA)
        self.assertIn("brass", rep_orch.licensed_families)

    def test_evidence_licensed_hmm_distinguishes_dm_slash_a_from_a7(self) -> None:
        sr = 22050
        n = int(4.0 * sr)
        # Bar 1 (0..2s): F major (F3, A3, C4). Bar 2 (2..4s): Bass = A2, upper = D4 + F4 + C4 (zero C#!)
        bas = _synth_harmonic_tone(sr, 0.0, 2.0, n, 41, 0.30) + _synth_harmonic_tone(sr, 2.0, 4.0, n, 45, 0.30)
        harm_no_cs = (
            _synth_harmonic_tone(sr, 0.0, 2.0, n, 65, 0.20)
            + _synth_harmonic_tone(sr, 0.0, 2.0, n, 69, 0.20)
            + _synth_harmonic_tone(sr, 0.0, 2.0, n, 72, 0.20)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 62, 0.22)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 65, 0.22)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 72, 0.18)
        )
        bg = BeatGrid(bpm=120.0, beat_times_s=tuple(0.5 * i for i in range(9)), downbeat_indices=(0, 4), meter=4)
        ct, hc1 = compute_harmonic_chroma(harm_no_cs, sr, hop_s=0.04)
        _, bc = compute_harmonic_chroma(bas, sr, hop_s=0.04, fmin_hz=36.0, fmax_hz=240.0)
        ch1 = decode_beat_chords_hmm(ct, hc1, bg, key_root=5, key_mode="major", bass_chroma=bc)
        for cb in ch1[4:]:
            self.assertNotIn(1, cb.chord_pcs, f"Hallucinated C# (pc=1) when stem has zero C#: {cb.symbol}")

        # Now replace Bar 2 with true A7 (A3 + C#4 + E4 + G4) -> C# (pc=1) MUST be licensed!
        harm_with_cs = (
            _synth_harmonic_tone(sr, 0.0, 2.0, n, 65, 0.20)
            + _synth_harmonic_tone(sr, 0.0, 2.0, n, 69, 0.20)
            + _synth_harmonic_tone(sr, 0.0, 2.0, n, 72, 0.20)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 57, 0.20)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 61, 0.24)  # C#4!
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 64, 0.20)
            + _synth_harmonic_tone(sr, 2.0, 4.0, n, 67, 0.18)
        )
        _, hc2 = compute_harmonic_chroma(harm_with_cs, sr, hop_s=0.04)
        ch2 = decode_beat_chords_hmm(ct, hc2, bg, key_root=5, key_mode="major", bass_chroma=bc)
        self.assertTrue(any(1 in cb.chord_pcs for cb in ch2[4:]), f"Expected A7 (C#) when explicit C# is played: {[c.symbol for c in ch2[4:]]}")

    def test_combo_v9_and_negative_gates_c7_c9(self) -> None:
        if not (
            DEFAULT_ELECTRIC_BASS_ROOT.is_dir()
            and DEFAULT_SHINY_ELECTRIC_GTR_ROOT.is_dir()
            and DEFAULT_SALAMANDER_ROOT.is_dir()
            and DEFAULT_VIRTUOSITY_ROOT.is_dir()
        ):
            self.skipTest("Optional local SFZ libraries not installed")
        sr = 44100
        bpm = 120.0
        beat_s = 0.5
        bar_s = 2.0
        n_bars = 6
        dur = n_bars * bar_s
        n = int(dur * sr)

        pno = np.zeros(n, dtype=np.float64)
        gtr = np.zeros(n, dtype=np.float64)
        bas = np.zeros(n, dtype=np.float64)
        drm = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(7)

        # Bars 0..1: intimate quiet piano+bass verse (drums silent!). Bars 2..5: full 4-piece groove (F - Dm - Bb - C)
        prog = [(41, (65, 69, 72)), (38, (62, 65, 69)), (46, (62, 65, 70)), (48, (60, 64, 67))]
        for b in range(n_bars):
            bs = b * bar_s
            b_midi, triad = prog[b % 4]
            amp_scale = 0.45 if b < 2 else 1.0
            bas += _synth_harmonic_tone(sr, bs, bs + bar_s - 0.05, n, b_midi, 0.26 * amp_scale)
            for q in range(4):
                qs = bs + q * beat_s
                for mp in triad:
                    pno += _synth_harmonic_tone(sr, qs, qs + 0.44, n, mp, 0.16 * amp_scale)
                if b >= 2:
                    # Crisp 8th strums on electric guitar
                    for sub in (0.0, 0.25):
                        gs = qs + sub
                        for gi, mp in enumerate(triad):
                            gtr += _synth_harmonic_tone(sr, gs + 0.008 * gi, gs + 0.20, n, mp, 0.15)
                    # Kick on 1 & 3, Snare on 2 & 4
                    k_i0 = int(round(qs * sr))
                    k_t = np.arange(int(0.12 * sr)) / float(sr)
                    if q in (0, 2):
                        kick = 0.42 * np.sin(2.0 * math.pi * 62.0 * k_t) * np.exp(-k_t * 26.0)
                        drm[k_i0 : k_i0 + len(kick)] += kick
                    else:
                        sn = 0.36 * (rng.normal(0.0, 0.6, len(k_t)) + 0.5 * np.sin(2.0 * math.pi * 185.0 * k_t)) * np.exp(-k_t * 28.0)
                        drm[k_i0 : k_i0 + len(sn)] += sn

        stems = {
            "piano": pno,
            "guitar": gtr,
            "bass": bas,
            "drums": drm,
            "vocals": np.zeros(n),
            "other": 0.015 * (pno + gtr),
        }

        res = transcribe_and_render_combo_band_v9(stems, sr, sr_out=48000)
        self.assertEqual(res.profile_report.profile, EnsembleProfile.COMBO_BAND)
        self.assertTrue(res.gates_c7_c9.passed, f"Expected clean v9 combo render to pass C7..C9: {res.gates_c7_c9}")
        self.assertEqual(res.gates_c7_c9.unlicensed_note_count, 0)

        bar_wins = res.bar_windows_s
        pitched_mix = res.piano_bus_48k + res.guitar_bus_48k + res.bass_bus_48k

        # Negative Test 1 (C7): Injecting unlicensed v8 brass fanfare notes MUST FAIL C7!
        bad_brass_tracks = dict(res.midi_tracks)
        bad_brass_tracks["rotary_tpt_sustacc"] = [GateNote(1.0, 1.8, 74, 114, "marcato")]
        g_bad_c7 = evaluate_perceptual_gates_c7_c9(
            bad_brass_tracks, pitched_mix, res.drums_bus_48k, stems, sr, 48000, bar_wins, res.profile_report
        )
        self.assertFalse(g_bad_c7.c7_stem_license_and_pitch_ok)
        self.assertFalse(g_bad_c7.passed)

        # Negative Test 2 (C8): Artificial 2.0 s vacuum dropout hole while reference plays MUST FAIL C8!
        hole_pitched = pitched_mix.copy()
        hole_pitched[int(1.0 * 48000) : int(3.2 * 48000)] = 0.0
        g_bad_c8 = evaluate_perceptual_gates_c7_c9(
            res.midi_tracks, hole_pitched, res.drums_bus_48k, stems, sr, 48000, bar_wins, res.profile_report
        )
        self.assertFalse(g_bad_c8.c8_dynamics_and_comping_ok)
        self.assertFalse(g_bad_c8.passed)

        # Negative Test 3 (C9): Early drum hits in quiet drum-free Verse 1 + snare-coincident fake tom MUST FAIL C9!
        bad_drum_tracks = dict(res.midi_tracks)
        bad_drum_tracks["studio_drums"] = list(res.midi_tracks["studio_drums"]) + [
            GateNote(0.5, 0.6, 38, 95, "snare"),
            GateNote(0.5, 0.6, 45, 92, "fake_tom"),
            GateNote(1.0, 1.1, 36, 95, "early_kick"),
            GateNote(1.5, 1.6, 38, 95, "early_snare"),
            GateNote(2.0, 2.1, 36, 95, "early_kick2"),
        ]
        g_bad_c9 = evaluate_perceptual_gates_c7_c9(
            bad_drum_tracks, pitched_mix, res.drums_bus_48k, stems, sr, 48000, bar_wins, res.profile_report
        )
        self.assertFalse(g_bad_c9.c9_drum_groove_discipline_ok)
        self.assertFalse(g_bad_c9.passed)

    def test_physical_strum_keeps_picks_and_drops_ripple(self) -> None:
        sr = 22050
        dur = 2.0
        n = int(dur * sr)
        y = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(3)
        for k in range(int(dur / 0.11)):
            i0 = int(k * 0.11 * sr)
            m = int(0.012 * sr)
            if i0 + m < n:
                y[i0 : i0 + m] += 0.04 * rng.normal(0.0, 1.0, m)
        for k in range(4):
            i0 = int((0.08 + k * 0.45) * sr)
            t = np.arange(int(0.18 * sr)) / float(sr)
            burst = 0.55 * np.sin(2.0 * math.pi * 196.0 * t) * np.exp(-t * 8.0)
            y[i0 : i0 + len(burst)] += burst
        times = _physical_strum_times(y, sr, active_floor_db=-36.0)
        self.assertGreaterEqual(len(times), 3)
        self.assertLessEqual(len(times), 5)
        if len(times) >= 2:
            self.assertGreater(float(np.min(np.diff(times))), 0.30)


if __name__ == "__main__":
    unittest.main()
