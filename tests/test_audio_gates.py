"""Calibration and negative-fault tests for Anti-Delusion Audio Gates.

Verifies the mandatory 6-case calibration matrix from Council #1 + @advocate:
  1. FAIL: wrong pitch / vocal clash (caught by G4_KERNEL_P3_VOCAL_COLLISION)
  2. FAIL: missing brass stab (caught by G3_MISSING_STAB)
  3. FAIL: digital click / loop splice (caught by G2_DIGITAL_CLICK)
  4. FAIL: hard clip > -1.4 dBTP (caught by G1_TRUE_PEAK)
  5. PASS: legal musical suspension (licensed `suspension` token + clean audio)
  6. PASS: legal loud real Virtuosity snare accent (must NOT false-alarm G2_DIGITAL_CLICK!)
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from bandleader.music_kernel.audio_gates import evaluate_audio_gates
from bandleader.music_kernel.schema import ChordContext, ScoreIR, ScoreNote, VocalEvent

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_sine_audio(sr: int = 48000, dur_s: float = 2.0, freq: float = 440.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / float(sr)
    env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (dur_s - t) / 0.025)
    sig = (amp * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.stack([sig, sig], axis=-1)


class TestAudioGatesCalibration(unittest.TestCase):
    def test_1_fail_wrong_pitch_vocal_clash(self) -> None:
        pcm = _clean_sine_audio()
        bad_ir = ScoreIR(
            track_id="fault_pitch",
            profile="vocal_support",
            duration_s=2.0,
            chords=[ChordContext(0.0, 2.0, 1, 1.0, "Bbmaj7", 10, (10, 2, 5, 9))],
            vocals=[VocalEvent(0.2, 1.4, 1, 1.0, 58)],  # Bb3
            notes=[ScoreNote("horn_1", "horn", 0.2, 1.4, 1, 1.0, 59, 90)],  # B3 semitone clash!
        )
        rep = evaluate_audio_gates(pcm, sr=48000, score_ir=bad_ir)
        self.assertFalse(rep.passed)
        self.assertTrue(any("VOCAL_COLLISION" in f.gate_id for f in rep.findings))

    def test_2_fail_missing_stab(self) -> None:
        pcm = _clean_sine_audio()
        # Mute window [0.8, 1.2]s where a stab was expected!
        pcm[int(0.8 * 48000) : int(1.2 * 48000)] = 0.0
        rep = evaluate_audio_gates(pcm, sr=48000, expected_stab_windows_s=[(0.85, 1.15)])
        self.assertFalse(rep.passed)
        self.assertIn("G3_MISSING_STAB", {f.gate_id for f in rep.findings})

    def test_3_fail_digital_loop_click(self) -> None:
        pcm = _clean_sine_audio(amp=0.22)
        # Inject an instantaneous 1-sample loop-splice discontinuity (+0.45 jump) at 0.75s.
        idx = int(0.75 * 48000)
        pcm[idx:] += 0.45
        pcm = np.clip(pcm, -0.75, 0.75)
        rep = evaluate_audio_gates(pcm, sr=48000)
        self.assertFalse(rep.passed)
        self.assertIn("G2_DIGITAL_CLICK", {f.gate_id for f in rep.findings})

    def test_4_fail_clipping_true_peak(self) -> None:
        pcm = _clean_sine_audio(amp=0.98)
        rep = evaluate_audio_gates(pcm, sr=48000)
        self.assertFalse(rep.passed)
        self.assertIn("G1_TRUE_PEAK", {f.gate_id for f in rep.findings})

    def test_5_pass_legal_suspension(self) -> None:
        pcm = _clean_sine_audio(amp=0.28)
        legal_ir = ScoreIR(
            track_id="legal_susp",
            profile="vocal_support",
            duration_s=2.0,
            chords=[ChordContext(0.0, 2.0, 1, 1.0, "F7", 5, (5, 9, 0, 3), is_dominant=True)],
            vocals=[VocalEvent(0.2, 1.2, 1, 1.0, 69)],  # A4
            notes=[
                ScoreNote("bass_1", "bass", 0.0, 1.8, 1, 1.0, 41, 90, role="bass_root"),
                # Bb4 (MIDI 70) held as an explicit licensed suspension against A4 vocal -> MUST PASS!
                ScoreNote("horn_1", "horn", 0.2, 0.7, 1, 1.0, 70, 78, role="allowed_tension", license_token="suspension"),
            ],
        )
        rep = evaluate_audio_gates(pcm, sr=48000, expected_stab_windows_s=[(0.2, 0.8)], score_ir=legal_ir)
        self.assertTrue(rep.passed, msg=f"Legal suspension falsely rejected: {rep.findings}")

    def test_6_pass_real_loud_virtuosity_snare_accent(self) -> None:
        snare_path = (
            REPO_ROOT
            / "soundfonts"
            / "sfz"
            / "virtuosity_drums"
            / "Samples"
            / "snaremic"
            / "snare"
            / "snaremic_snare_rimshot_vl10.flac"
        )
        if not snare_path.is_file():
            self.skipTest("Optional local Virtuosity SFZ library not installed")
        y, sr = sf.read(str(snare_path), dtype="float32", always_2d=True)
        # Scale peak cleanly to -2.5 dBFS (loud, real acoustic rimshot accent!).
        pk = float(np.max(np.abs(y)))
        y = (y / max(pk, 1e-6)) * 0.72
        rep = evaluate_audio_gates(y, sr=int(sr))
        self.assertTrue(rep.passed, msg=f"Real loud snare accent falsely rejected: {rep.findings}")

    def test_7_fail_dead_static_pad_in_pulsing_window(self) -> None:
        """G5A negative test: a flat sustained pad in a rhythmic/pulsing window MUST fail."""
        sr = 48000
        t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
        pad = 0.18 * (np.sin(2.0 * np.pi * 220.0 * t) + 0.6 * np.sin(2.0 * np.pi * 330.0 * t))
        rep = evaluate_audio_gates(pad.astype(np.float32), sr=sr, pulsing_windows=[(0.2, 3.8, 0.80)])
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.gate_id == "G5A_DEAD_PULSE" for f in rep.findings))

    def test_8_fail_missed_shared_anticipation_hit(self) -> None:
        """G5B negative test: shared anticipation hit at 1.80s missed (arrives 240 ms late at 2.04s)."""
        sr = 48000
        y = np.zeros(int(3.0 * sr), dtype=np.float64)
        # Put hit at 2.04s instead of expected 1.80s
        i0 = int(2.04 * sr)
        n = int(0.4 * sr)
        tt = np.arange(n) / sr
        y[i0 : i0 + n] = 0.35 * np.sin(2.0 * np.pi * 311.13 * tt) * np.exp(-3.0 * tt)
        rep = evaluate_audio_gates(y.astype(np.float32), sr=sr, shared_hit_times_s=[1.80])
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.gate_id == "G5B_MISSED_SHARED_HIT" for f in rep.findings))

    def test_9_pass_pulsed_arpeggio_and_locked_hits_and_hard_cut(self) -> None:
        """G5 positive test: crisp 8th-note pulsed arpeggio + locked hit + clean hard cut PASS."""
        sr = 48000
        dur = 4.0
        y = np.zeros(int(dur * sr), dtype=np.float64)
        freqs = [311.13, 369.99, 466.16, 622.25]
        # Pulsed arpeggio notes every 0.30s from 0.20s to 2.90s
        for k in range(10):
            t0 = 0.20 + k * 0.28
            i0 = int(t0 * sr)
            n = int(0.24 * sr)
            tt = np.arange(n) / sr
            env = np.minimum(1.0, tt / 0.008) * np.exp(-8.0 * tt)
            f = freqs[k % len(freqs)]
            y[i0 : i0 + n] += 0.28 * (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(4 * np.pi * f * tt)) * env
        # Strong shared hit at 3.10s that hard-cuts cleanly at 3.45s
        i_hit = int(3.10 * sr)
        n_hit = int(0.35 * sr)
        tt = np.arange(n_hit) / sr
        env = np.minimum(1.0, tt / 0.006) * np.minimum(1.0, (0.35 - tt) / 0.015)
        y[i_hit : i_hit + n_hit] += 0.40 * (
            np.sin(2 * np.pi * 155.56 * tt) + 0.6 * np.sin(2 * np.pi * 466.16 * tt)
        ) * env
        rep = evaluate_audio_gates(
            y.astype(np.float32),
            sr=sr,
            pulsing_windows=[(0.15, 2.95, 0.80)],
            shared_hit_times_s=[3.10],
            hard_cut_times_s=[3.45],
        )
        self.assertTrue(rep.passed, msg=f"Clean pulsed rhythm + locked hit rejected: {rep.findings}")

    def test_10_regression_v1_rejected_fails_g5(self) -> None:
        """Real-data anti-delusion regression: our rejected Milestone 1 v1 ballad & stems MUST fail G5."""
        v1 = REPO_ROOT / "out" / "milestone1" / "v1_rejected" / "02_OUR_Accompaniment_Only_0m20_0m36_48k24b.wav"
        ref = REPO_ROOT / "out" / "milestone1" / "renders" / "01_REF_Original_0m20_0m36_48k24b.wav"
        v1_brass = REPO_ROOT / "out" / "milestone1" / "v1_rejected" / "stems" / "m1_brass_48k.wav"
        v1_bass = REPO_ROOT / "out" / "milestone1" / "v1_rejected" / "stems" / "m1_bass_48k.wav"
        if not (v1.is_file() and ref.is_file() and v1_brass.is_file() and v1_bass.is_file()):
            self.skipTest("Local Milestone 1 WAV fixtures not present")
        rep_ref = evaluate_audio_gates(ref, pulsing_windows=[(0.2, 7.5, 0.80)], max_true_peak_dbtp=1.0)
        self.assertFalse(any(f.gate_id == "G5A_DEAD_PULSE" for f in rep_ref.findings))
        rep_v1 = evaluate_audio_gates(
            v1,
            pulsing_windows=[(0.2, 7.5, 0.80)],
            shared_hit_times_s=[13.80],
            stems_by_name={"brass": v1_brass, "bass": v1_bass},
        )
        self.assertFalse(rep_v1.passed)
        self.assertTrue(any(f.gate_id == "G5A_DEAD_PULSE" for f in rep_v1.findings))
        self.assertTrue(any(f.gate_id == "G5B_MISSED_SHARED_HIT" for f in rep_v1.findings))

    def test_11_fail_sewing_machine_in_legato_window_and_v2_regression(self) -> None:
        """G5D negative test: choppy 8th-note spiccato in a legato window MUST fail (including v2 WAV)."""
        sr = 48000
        y = np.zeros(int(4.0 * sr), dtype=np.float64)
        for k in range(16):
            i0 = int((0.15 + k * 0.22) * sr)
            n = int(0.14 * sr)
            tt = np.arange(n) / sr
            y[i0 : i0 + n] += 0.28 * np.sin(2 * np.pi * (311.13 + (k % 3) * 55.0) * tt) * np.exp(-12.0 * tt)
        rep = evaluate_audio_gates(y.astype(np.float32), sr=sr, legato_windows=[(0.1, 3.8, 1.50)])
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.gate_id == "G5D_SEWING_MACHINE" for f in rep.findings))

        v2 = REPO_ROOT / "out" / "milestone1" / "renders_v2" / "02_OUR_v2_RhythmLocked_Accompaniment_0m20_0m36_48k24b.wav"
        if v2.is_file():
            rep_v2 = evaluate_audio_gates(v2, legato_windows=[(0.2, 7.5, 1.50)])
            self.assertFalse(rep_v2.passed)
            self.assertTrue(any(f.gate_id == "G5D_SEWING_MACHINE" for f in rep_v2.findings))

    def test_12_swell_gate_fails_flat_pad_and_passes_crescendo(self) -> None:
        """G5E contrastive test: flat sustain fails; smooth +12 dB legato crescendo passes G5D + G5E."""
        sr = 48000
        t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
        flat = 0.16 * np.sin(2.0 * np.pi * 311.13 * t)
        rep_flat = evaluate_audio_gates(flat.astype(np.float32), sr=sr, swell_windows=[(0.3, 2.8, 5.5)])
        self.assertFalse(rep_flat.passed)
        self.assertTrue(any(f.gate_id == "G5E_NO_SWELL" for f in rep_flat.findings))

        gain = np.interp(t, [0.0, 0.4, 2.8, 3.8], [0.05, 0.06, 0.32, 0.08])
        swell = gain * (np.sin(2.0 * np.pi * 311.13 * t) + 0.4 * np.sin(2.0 * np.pi * 466.16 * t))
        rep_swell = evaluate_audio_gates(
            swell.astype(np.float32),
            sr=sr,
            legato_windows=[(0.2, 3.6, 1.50)],
            swell_windows=[(0.3, 2.8, 5.5)],
        )
        self.assertTrue(rep_swell.passed, msg=f"Smooth legato crescendo falsely rejected: {rep_swell.findings}")


if __name__ == "__main__":
    unittest.main()
