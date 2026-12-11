"""Controlled Synthetic Polyphonic Torture Suite for `voice_stream_ear.py` (`v8` Core Ear).

Tests the 5 exact physical polyphonic failure modes that broke `Basic Pitch` + single-bar-archetype `v7`:
  0. Runtime purity & license hygiene (zero song names, zero GPL/NC/`librosa`/`soxr`/`pretty_midi`).
  1. Simultaneous multi-timescale polyphony: `1.45 s` sustained `F4` Horn + constant-RMS legato
     trumpet triplet `D5 -> Eb5 -> F5` (`0.27 s` each) in the same bar (`F4` unchopped `>= 1.15 s`,
     all 3 legato pitches `74 -> 75 -> 77` recovered).
  2. Dual-stem low-brass/bass chromatic triplet + ripple-immune sustained half-note:
     `Eb2 -> D2 -> Db2` present ONLY in `other.wav` (`bass.wav` silent!) resolving to a `0.80 s`
     `C2` half-note in `bass.wav` with 5 Hz kick-ripple modulation (`0` `< 160 ms` stutter chops!).
  3. 4-voice Half-Diminished Seventh (`Cø7`: `C + Gb + Bb + Eb`, `0.80 s` Beat-3 swell) — all 4
     chord pitch classes `{0, 6, 10, 3}` recovered with sustained durations `>= 0.58 s`.
  4. Plunger-formant (`+7.5 dB` `2*f0` & `3*f0` boost!) + `220 Hz` modulated-overtone wah negative
     control: true fundamental `Bb4 (70)` recovered (`is_muted_plunger=True`), `0` false woodwinds!
  5. Vocal harmonic bleed cancellation: `A4 (440 Hz)` singer in `vocals.wav` bleeding `-9 dB` into
     `other.wav` alongside a real `F4 (349.23 Hz)` horn -> `F4 (65)` survives, `A4 (69)` stripped!
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from bandleader.music_kernel.cryo_ear_refiner import AcousticRegime
from bandleader.music_kernel.functional_ear import BeatGrid
from bandleader.music_kernel.orchestral_layer_ear import SegmentedClockReport, transcribe_and_orchestrate_cryo_v8
from bandleader.music_kernel.voice_stream_ear import decompose_polyphonic_voice_streams

REPO_ROOT = Path(__file__).resolve().parents[1]
VSE_SRC = REPO_ROOT / "src" / "bandleader" / "music_kernel" / "voice_stream_ear.py"


def _synth_harmonic_tone(
    t: np.ndarray,
    midi: float,
    harm_amps: tuple[float, ...],
    t0: float,
    t1: float,
    *,
    fade_s: float = 0.008,
) -> np.ndarray:
    """Synthesize a band-limited multi-harmonic instrumental note on `[t0, t1]` with smooth cosine fades."""
    sr = 1.0 / float(t[1] - t[0])
    y = np.zeros_like(t, dtype=np.float64)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(t), int(round(t1 * sr)))
    if i1 - i0 < 16:
        return y
    tt = t[i0:i1]
    f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
    sig = np.zeros_like(tt)
    for h_idx, amp in enumerate(harm_amps, start=1):
        fh = f0 * h_idx
        if fh < 0.46 * sr and amp > 0.0:
            sig += amp * np.sin(2.0 * np.pi * fh * tt + 0.17 * h_idx)
    env = np.ones_like(tt)
    nf = min(len(tt) // 3, max(4, int(round(fade_s * sr))))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, nf))
    env[:nf] *= ramp
    env[-nf:] *= ramp[::-1]
    y[i0:i1] = sig * env
    return y


class TestVoiceStreamEar(unittest.TestCase):
    def test_00_zero_song_hardcoding_and_zero_banned_imports(self) -> None:
        src_text = VSE_SRC.read_text(encoding="utf-8").lower()
        for forbidden in ("magic_in_you", "cody fry", "cody_fry", "bluedevils", "blue devils", "gt_full_notes"):
            self.assertNotIn(forbidden, src_text)

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "import bandleader.music_kernel.voice_stream_ear as m; "
                    "bad = [k for k in ('librosa','soxr','resampy','pretty_midi','madmom') if k in sys.modules]; "
                    "assert not bad, bad"
                ),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_01_simultaneous_held_horn_and_constant_rms_legato_trumpet_triplet(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)

        # 1.48 s unbroken French Horn F4 (MIDI 65)
        horn_f4 = _synth_harmonic_tone(t, 65, (0.24, 0.16, 0.10, 0.05), 0.0, 1.48, fade_s=0.015)

        # Simultaneous constant-RMS slurred/legato trumpet triplet D5 (74) -> Eb5 (75) -> F5 (77) on Beats 1-2!
        tr_step = 1.64 / 6.0  # quarter-note triplet (~0.2733 s)
        tpt = (
            _synth_harmonic_tone(t, 74, (0.22, 0.20, 0.15, 0.08), 0.00, tr_step + 0.006, fade_s=0.008)
            + _synth_harmonic_tone(t, 75, (0.22, 0.20, 0.15, 0.08), tr_step, 2 * tr_step + 0.006, fade_s=0.008)
            + _synth_harmonic_tone(t, 77, (0.22, 0.20, 0.15, 0.08), 2 * tr_step, 3 * tr_step, fade_s=0.008)
        )

        stems = {
            "other": horn_f4 + tpt,
            "bass": _synth_harmonic_tone(t, 34, (0.28, 0.18, 0.10), 0.0, 1.56),
            "drums": np.zeros_like(t),
            "vocals": np.zeros_like(t),
        }
        dec = decompose_polyphonic_voice_streams(
            stems,
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(3, "minor")],
        )

        # 1) Horn F4 (MIDI 65) must survive as ONE sustained choir voice >= 1.15 s (NOT chopped into quarters/triplets!)
        f4_sustains = [n for n in dec.choir_notes if (n.midi % 12) == (65 % 12) and n.duration_s >= 1.15]
        self.assertGreaterEqual(
            len(f4_sustains),
            1,
            f"Expected unbroken >=1.15s F4 sustain in choir_notes, got {dec.choir_notes}",
        )

        # 2) Moving lead must recover all 3 constant-RMS legato triplet pitches D5 (74) -> Eb5 (75) -> F5 (77)!
        lead_seq = [ev.midi for ev in sorted(dec.lead_notes, key=lambda x: x.start_s) if ev.start_s < 0.85]
        for target_m in (74, 75, 77):
            self.assertIn(target_m, lead_seq, f"Missing legato triplet pitch {target_m} in lead_notes={dec.lead_notes}")

    def test_02_dual_stem_chromatic_bass_triplet_and_ripple_immune_half_note(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)
        tr_step = 1.64 / 6.0  # 0.2733 s quarter-note triplets on Beats 1-2

        # Demucs failure simulation: Eb2 (39) -> D2 (38) -> Db2 (37) routed 100% into `other.wav`, `bass.wav` = 0!
        other_low = (
            _synth_harmonic_tone(t, 39, (0.24, 0.20, 0.14, 0.08), 0.00, tr_step - 0.01)
            + _synth_harmonic_tone(t, 38, (0.24, 0.20, 0.14, 0.08), tr_step, 2 * tr_step - 0.01)
            + _synth_harmonic_tone(t, 37, (0.24, 0.20, 0.14, 0.08), 2 * tr_step, 3 * tr_step - 0.01)
        )
        # Beat-3 half-note C2 (36, 0.82..1.62 s) in `bass.wav` with 35% 6 Hz amplitude ripple (which chopped Basic Pitch!)
        c2_base = _synth_harmonic_tone(t, 36, (0.30, 0.22, 0.12, 0.06), 0.82, 1.62, fade_s=0.012)
        ripple = 1.0 - 0.32 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 6.0 * t))
        bass_sig = c2_base * ripple

        stems = {
            "other": other_low,
            "bass": bass_sig,
            "drums": np.zeros_like(t),
            "vocals": np.zeros_like(t),
        }
        dec = decompose_polyphonic_voice_streams(
            stems,
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(3, "minor")],
        )

        pcs = [n.midi % 12 for n in sorted(dec.bass_notes, key=lambda x: x.start_s)]
        self.assertEqual(pcs[:4], [3, 2, 1, 0], f"Expected Eb->D->Db->C ([3,2,1,0]), got {dec.bass_notes}")
        short_blips = [n for n in dec.bass_notes if n.duration_s < 0.16]
        self.assertEqual(len(short_blips), 0, f"Zero <160ms stutter blips allowed! Got {short_blips}")
        c_notes = [n for n in dec.bass_notes if (n.midi % 12) == 0]
        self.assertEqual(len(c_notes), 1)
        self.assertGreaterEqual(c_notes[0].duration_s, 0.65, f"Half-note C2 was chopped: {c_notes}")

    def test_03_four_voice_half_diminished_seventh_swell_preserved(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)

        # Beat-3 half-note swell (0.82..1.62 s): Cø7 = C2(36)/C4(60) + Gb4(66) + Bb4(70) + Eb5(75)
        other_swell = (
            _synth_harmonic_tone(t, 60, (0.22, 0.14, 0.08), 0.82, 1.62)
            + _synth_harmonic_tone(t, 66, (0.21, 0.14, 0.08), 0.82, 1.62)
            + _synth_harmonic_tone(t, 70, (0.22, 0.15, 0.09), 0.82, 1.62)
            + _synth_harmonic_tone(t, 75, (0.23, 0.15, 0.09), 0.82, 1.62)
        )
        bass_swell = _synth_harmonic_tone(t, 36, (0.30, 0.20, 0.10), 0.82, 1.62)

        dec = decompose_polyphonic_voice_streams(
            {"other": other_swell, "bass": bass_swell, "drums": np.zeros_like(t), "vocals": np.zeros_like(t)},
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(3, "minor")],
        )

        sustained_pcs = {
            n.midi % 12
            for n in (list(dec.bass_notes) + list(dec.choir_notes) + [ev.to_gate_note() for ev in dec.lead_notes])
            if n.start_s >= 0.72 and n.duration_s >= 0.58
        }
        self.assertTrue(
            {0, 6, 10, 3}.issubset(sustained_pcs),
            f"All 4 Cø7 pitch classes {{0, 6, 10, 3}} must sustain >=0.58s, got {sustained_pcs} from choir={dec.choir_notes}",
        )

    def test_04_plunger_formant_and_220hz_wah_emit_zero_false_woodwinds(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)

        # 220 Hz (A3 = MIDI 57) brass with fast 170 ms wah-modulated 6th, 7th, 8th harmonics
        f_a3 = 220.0
        wah6 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / 0.17) * t)
        wah7 = 0.5 + 0.5 * np.cos(2.0 * np.pi * (1.0 / 0.19) * t)
        wah8 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / 0.15) * t + 0.9)
        a3_wah = (
            0.22 * np.sin(2 * np.pi * f_a3 * t)
            + 0.15 * np.sin(2 * np.pi * (2 * f_a3) * t)
            + 0.11 * np.sin(2 * np.pi * (3 * f_a3) * t)
            + 0.08 * wah6 * np.sin(2 * np.pi * (6 * f_a3) * t)
            + 0.07 * wah7 * np.sin(2 * np.pi * (7 * f_a3) * t)
            + 0.06 * wah8 * np.sin(2 * np.pi * (8 * f_a3) * t)
        )

        # Plunger-muted trumpet Bb4 (MIDI 70, 466.16 Hz) on 0.0..0.50s whose 2*f0 (932 Hz) and 3*f0 (1398 Hz)
        # are +7.5 dB (2.37x amplitude!) LOUDER than f0 — exact physical measurement from Blue Devils Bar 20!
        plunger_bb4 = _synth_harmonic_tone(t, 70, (0.11, 0.26, 0.25, 0.09), 0.0, 0.50)

        dec = decompose_polyphonic_voice_streams(
            {"other": a3_wah + plunger_bb4, "bass": np.zeros_like(t), "drums": np.zeros_like(t), "vocals": np.zeros_like(t)},
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(9, "minor")],
        )

        self.assertEqual(
            len(dec.woodwind_notes),
            0,
            f"Plunger 2*f0/3*f0 formant + 220Hz wah MUST emit 0 false woodwind notes! Got {dec.woodwind_notes}",
        )
        bb4_leads = [ev for ev in dec.lead_notes if ev.midi == 70]
        self.assertGreaterEqual(len(bb4_leads), 1, f"Expected true fundamental Bb4(70) in lead_notes, got {dec.lead_notes}")
        self.assertTrue(bb4_leads[0].is_muted_plunger, f"Expected is_muted_plunger=True on +7.5dB formant trumpet: {bb4_leads[0]}")

    def test_05_vocal_harmonic_bleed_stripped_while_accompaniment_horn_survives(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)

        # Loud singer on A4 (MIDI 69, 440 Hz) in `vocals.wav`, bleeding at 0.36 (-8.9 dB) into `other.wav`
        vocal_a4 = _synth_harmonic_tone(t, 69, (0.34, 0.28, 0.22, 0.15, 0.10, 0.07), 0.05, 1.55)
        horn_f4 = _synth_harmonic_tone(t, 65, (0.22, 0.16, 0.10, 0.06), 0.00, 1.58)

        dec = decompose_polyphonic_voice_streams(
            {
                "other": horn_f4 + 0.36 * vocal_a4,
                "bass": np.zeros_like(t),
                "drums": np.zeros_like(t),
                "vocals": vocal_a4,
            },
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(5, "major")],
        )

        emitted_pcs = {
            n.midi % 12
            for n in (list(dec.choir_notes) + [ev.to_gate_note() for ev in dec.lead_notes] + list(dec.woodwind_notes))
        }
        self.assertIn(5, emitted_pcs, f"True accompaniment Horn F4 (pc=5) must survive! Got choir={dec.choir_notes}")
        self.assertNotIn(9, emitted_pcs, f"Vocal bleed A4 (pc=9) must be stripped! Got choir={dec.choir_notes}, lead={dec.lead_notes}")

    def test_06_extreme_15db_plunger_mute_and_exact_power_domain_reconstruction(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)

        # Extreme +15 dB plunger formant (`2*f0` and `3*f0` = 5.62x fundamental amplitude!)
        extreme_plunger_bb4 = _synth_harmonic_tone(t, 70, (0.045, 0.255, 0.250, 0.08), 0.10, 0.70)
        dec = decompose_polyphonic_voice_streams(
            {"other": extreme_plunger_bb4, "bass": np.zeros_like(t)},
            sr,
            bar_windows_s=bars,
            bar_regimes=regs,
            key_by_bar=[(3, "minor")],
        )
        bb4_leads = [ev for ev in dec.lead_notes if ev.midi == 70]
        self.assertGreaterEqual(len(bb4_leads), 1, f"Extreme +15 dB plunger Bb4 must survive f0 gate: {dec.lead_notes}")
        self.assertTrue(bb4_leads[0].is_muted_plunger)
        self.assertGreater(dec.forward_residual_db_gain, 0.5)
        self.assertLess(dec.forward_residual_db_gain, 12.0, "Physical (W @ sqrt(H))**2 power gain must not over-subtract")

    def test_07_mps_vs_numpy_cpu_fallback_numerical_parity(self) -> None:
        sr = 24000
        dur = 1.64
        t = np.arange(int(dur * sr), dtype=np.float64) / sr
        bars = ((0.0, 1.64),)
        regs = (AcousticRegime.GROOVE_PULSE,)
        sig = (
            _synth_harmonic_tone(t, 65, (0.20, 0.14, 0.09, 0.05), 0.0, 1.50)
            + _synth_harmonic_tone(t, 74, (0.18, 0.13, 0.08, 0.04), 0.0, 0.52)
            + _synth_harmonic_tone(t, 75, (0.18, 0.13, 0.08, 0.04), 0.52, 1.04)
            + _synth_harmonic_tone(t, 77, (0.18, 0.13, 0.08, 0.04), 1.04, 1.50)
        )
        dec_mps = decompose_polyphonic_voice_streams(
            {"other": sig, "bass": np.zeros_like(t)}, sr, bar_windows_s=bars, bar_regimes=regs, key_by_bar=[(5, "major")], prefer_mps=True
        )
        dec_cpu = decompose_polyphonic_voice_streams(
            {"other": sig, "bass": np.zeros_like(t)}, sr, bar_windows_s=bars, bar_regimes=regs, key_by_bar=[(5, "major")], prefer_mps=False
        )
        self.assertEqual(dec_cpu.device_used, "numpy_cpu")
        self.assertAlmostEqual(dec_mps.forward_residual_db_gain, dec_cpu.forward_residual_db_gain, places=2)
        self.assertEqual([ev.midi for ev in dec_mps.lead_notes], [ev.midi for ev in dec_cpu.lead_notes])

    def test_08_window_length_invariance_short_slice_vs_padded_long_track(self) -> None:
        sr = 24000
        bar_len = 1.64
        t_short = np.arange(int(bar_len * sr), dtype=np.float64) / sr
        # Chromatic low-brass walkdown in `other` (`Eb2->D2->Db2`) + `C2` arrival in `bass`
        ot_short = (
            _synth_harmonic_tone(t_short, 39, (0.16, 0.22, 0.18, 0.12), 0.00, 0.26)
            + _synth_harmonic_tone(t_short, 38, (0.15, 0.21, 0.17, 0.11), 0.27, 0.53)
            + _synth_harmonic_tone(t_short, 49, (0.12, 0.24, 0.22, 0.10), 0.54, 0.80)
        )
        bs_short = _synth_harmonic_tone(t_short, 36, (0.28, 0.20, 0.12), 0.82, 1.60)
        dec_short = decompose_polyphonic_voice_streams(
            {"other": ot_short, "bass": bs_short},
            sr,
            bar_windows_s=((0.0, bar_len),),
            bar_regimes=(AcousticRegime.GROOVE_PULSE,),
            key_by_bar=[(3, "minor")],
        )

        # Embed exact same bar inside a 10x longer track with 8s quiet pad before and 6.5s digital silence after!
        pad_pre = int(5 * bar_len * sr)
        pad_post = int(4 * bar_len * sr)
        t_pre = np.arange(pad_pre, dtype=np.float64) / sr
        quiet_pad = 0.015 * np.sin(2.0 * np.pi * 261.63 * t_pre)
        ot_long = np.concatenate([quiet_pad, ot_short, np.zeros(pad_post, dtype=np.float64)])
        bs_long = np.concatenate([np.zeros(pad_pre, dtype=np.float64), bs_short, np.zeros(pad_post, dtype=np.float64)])
        long_bars = tuple((i * bar_len, (i + 1) * bar_len) for i in range(10))
        long_regs = tuple(AcousticRegime.GROOVE_PULSE for _ in range(10))
        dec_long = decompose_polyphonic_voice_streams(
            {"other": ot_long, "bass": bs_long},
            sr,
            bar_windows_s=long_bars,
            bar_regimes=long_regs,
            key_by_bar=[(3, "minor")] * 10,
        )
        short_pcs = [n.midi % 12 for n in dec_short.bass_notes]
        off_s = 5 * bar_len
        long_pcs = [n.midi % 12 for n in dec_long.bass_notes if off_s - 0.08 <= n.start_s <= off_s + bar_len - 0.08]
        self.assertEqual(short_pcs, [3, 2, 1, 0])
        self.assertEqual(long_pcs, [3, 2, 1, 0], f"Long track lost walkdown invariance: {long_pcs} vs {short_pcs}")

    def test_09_fail_closed_on_nan_inf_and_graceful_unequal_stem_lengths(self) -> None:
        sr = 24000
        n = int(1.64 * sr)
        t = np.arange(n, dtype=np.float64) / sr
        good_ot = _synth_harmonic_tone(t, 65, (0.20, 0.12, 0.06), 0.0, 1.50)

        bad_nan = good_ot.copy()
        bad_nan[100] = np.nan
        with self.assertRaises(ValueError):
            decompose_polyphonic_voice_streams(
                {"other": bad_nan, "bass": np.zeros(n)}, sr, bar_windows_s=((0.0, 1.64),), bar_regimes=(AcousticRegime.GROOVE_PULSE,), key_by_bar=[(5, "major")]
            )

        bad_inf = np.zeros(n)
        bad_inf[50] = np.inf
        with self.assertRaises(ValueError):
            decompose_polyphonic_voice_streams(
                {"other": good_ot, "bass": np.zeros(n), "vocals": bad_inf},
                sr,
                bar_windows_s=((0.0, 1.64),),
                bar_regimes=(AcousticRegime.GROOVE_PULSE,),
                key_by_bar=[(5, "major")],
            )

        # Shorter `piano`, `drums`, `vocals` and longer `guitar` must NOT crash and must NOT zero out `vocals`!
        voc_short = _synth_harmonic_tone(t[: n - 37], 69, (0.34, 0.26, 0.18, 0.12), 0.05, 1.40)
        ot_with_bleed = good_ot.copy()
        ot_with_bleed[: len(voc_short)] += 0.35 * voc_short
        dec_unequal = decompose_polyphonic_voice_streams(
            {
                "other": ot_with_bleed,
                "bass": np.zeros(n),
                "vocals": voc_short,
                "drums": np.zeros(n - 19),
                "piano": np.zeros(n // 2),
                "guitar": np.zeros(n + 123),
            },
            sr,
            bar_windows_s=((0.0, 1.64),),
            bar_regimes=(AcousticRegime.GROOVE_PULSE,),
            key_by_bar=[(5, "major")],
        )
        pcs = {x.midi % 12 for x in dec_unequal.choir_notes}
        self.assertIn(5, pcs)
        self.assertNotIn(9, pcs, "Shorter vocals stem was silently zeroed instead of padded/aligned!")

    def test_10_guitar_piano_stems_with_empty_other_and_subbar_stop_time_void(self) -> None:
        sr = 24000
        dur_s = 4.0
        t = np.arange(int(dur_s * sr), dtype=np.float64) / sr

        # Simulate `htdemucs_6s` on a piano+guitar pop-rock song: `other` is completely silent (-90 dBFS),
        # `piano + guitar + bass` play F major [0.0..2.45 s], slam into a dramatic stop-time break [2.50..3.15 s]
        # while solo vocals sing, and re-enter on [3.20..3.95 s]!
        other = np.zeros_like(t)
        bass = _synth_harmonic_tone(t, 41, (0.30, 0.20, 0.10), 0.0, 2.44) + _synth_harmonic_tone(t, 41, (0.32, 0.22, 0.11), 3.20, 3.95)
        piano = (
            _synth_harmonic_tone(t, 60, (0.20, 0.12, 0.06), 0.0, 2.44)
            + _synth_harmonic_tone(t, 65, (0.22, 0.14, 0.07), 0.0, 2.44)
            + _synth_harmonic_tone(t, 65, (0.24, 0.15, 0.08), 3.20, 3.95)
        )
        guitar = _synth_harmonic_tone(t, 69, (0.18, 0.11, 0.06), 0.0, 2.44) + _synth_harmonic_tone(t, 69, (0.20, 0.12, 0.06), 3.20, 3.95)
        vocals = _synth_harmonic_tone(t, 65, (0.35, 0.22, 0.14), 2.52, 3.12)
        drums = np.zeros_like(t)

        bg = BeatGrid(bpm=120.0, beat_times_s=tuple(0.5 * i for i in range(9)), downbeat_indices=(0, 4))
        clk = SegmentedClockReport(
            beat_grid=bg,
            clock_source="unit_test_clock",
            fast_tempo_bpm=120.0,
            bar_windows_s=((0.0, 2.0), (2.0, 4.0)),
            bar_subdivisions=("quarter_4", "quarter_4"),
            bar_regimes=(AcousticRegime.GROOVE_PULSE, AcousticRegime.GROOVE_PULSE),
        )
        orch = transcribe_and_orchestrate_cryo_v8(
            {"other": other, "bass": bass, "piano": piano, "guitar": guitar, "vocals": vocals, "drums": drums},
            sr,
            forced_key=(5, "major"),
            precomputed_clock=clk,
        )
        # 1. Even with `other == 0`, bass and orchestral harmony MUST be active (never thrown into `tacet_breath`!)
        self.assertGreaterEqual(len(orch.preset_tracks["berlin_basses"]), 1, "Empty other.wav falsely muted V1 bass!")
        mid_orch_cnt = sum(
            len(orch.preset_tracks[k]) for k in ("berlin_violas_a5", "berlin_horns", "rotary_brass_sustacc", "berlin_trombones_a3")
        )
        self.assertGreaterEqual(mid_orch_cnt, 2, "Empty other.wav falsely muted orchestral accompaniment!")

        # 2. Inside the verified full-band stop-time void [2.56..3.10 s], ZERO pitched notes may keep ringing!
        smeared = [
            (k, n)
            for k, ns in orch.preset_tracks.items()
            if not k.startswith(("dynamo_", "gearbox_"))
            for n in ns
            if n.start_s < 3.10 and n.end_s > 2.56
        ]
        self.assertEqual(len(smeared), 0, f"Notes smeared across sub-bar stop-time break [2.50..3.15s]: {smeared}")


if __name__ == "__main__":
    unittest.main()
