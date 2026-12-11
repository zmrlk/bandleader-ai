"""Unit, negative, tuning-calibration, loop-seam, and license-isolation tests for sfz_orchestra."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pretty_midi

from bandleader.sfz_orchestra import MTGSaxophone, StringEnsemble, VSCOInstrument, apply_room_bus

REPO_ROOT = Path(__file__).resolve().parents[1]


def _measure_autocorr_midi(stereo: np.ndarray, sr: int, t0: float = 0.25, t1: float = 0.85) -> float:
    mono = stereo.mean(axis=0)[int(t0 * sr) : int(t1 * sr)]
    ac = np.fft.irfft(np.abs(np.fft.rfft(mono, n=65536)) ** 2)[: sr // 40]
    lo, hi = int(sr / 1500), min(len(ac) - 1, int(sr / 55))
    lag = lo + int(np.argmax(ac[lo:hi]))
    f0 = sr / float(lag)
    return float(69.0 + 12.0 * np.log2(f0 / 440.0))


class TestSfzOrchestra(unittest.TestCase):
    def test_mtg_tenor_exact_tuning_calibration_and_loop_seam(self) -> None:
        try:
            sax = MTGSaxophone("tenor", sr=44100)
        except FileNotFoundError:
            self.skipTest("Optional local MTG Solo Saxophones SFZ library not installed")

        # Direct calibration check: Tenor C4 forte (`key=60`, `tune=-12` cents) must shift by -0.12 semitones.
        picked = sax._pick_region(60, 108)
        self.assertIsNotNone(picked)
        reg, shift = picked
        self.assertEqual(reg.key, 60)
        self.assertAlmostEqual(shift, -0.12, delta=0.05)

        # Render 3.6s sustained note (forces crossfade looping beyond raw ~2.2s sample).
        inst = pretty_midi.Instrument(66, name="Tenor Sax")
        inst.notes.append(pretty_midi.Note(velocity=108, pitch=60, start=0.05, end=3.65))
        audio = sax.render_instrument(inst, duration_s=4.0)
        self.assertEqual(audio.shape, (2, int(round(4.0 * 44100))))

        # Verify sustained RMS and absence of abrupt click/dropout across the loop seam (1.0s..3.2s).
        mono = audio.mean(axis=0)
        seg = mono[int(1.0 * 44100) : int(3.2 * 44100)]
        win_rms = np.sqrt(np.mean(seg.reshape(-1, 2205) ** 2, axis=1))
        self.assertGreater(float(np.min(win_rms)), 0.008)
        max_step = float(np.max(np.abs(np.diff(seg))))
        peak_amp = float(np.max(np.abs(seg)))
        self.assertLess(max_step, 0.35 * peak_amp)

        measured_midi = _measure_autocorr_midi(audio, 44100, 0.35, 0.95)
        self.assertLess(abs(measured_midi - 60.0), 0.30)

    def test_vsco_strings_and_brass_exact_tuning_and_ensemble(self) -> None:
        sr = 44100
        try:
            VSCOInstrument("violin", sr=sr)
        except FileNotFoundError:
            self.skipTest("Optional local VSCO-2-CE SFZ library not installed")
        for section, target_pitch in [("violin", 72), ("viola", 60), ("cello", 48), ("trumpet", 67), ("trombone", 53)]:
            eng = VSCOInstrument(section, sr=sr)
            inst = pretty_midi.Instrument(0, name=section)
            inst.notes.append(pretty_midi.Note(velocity=92, pitch=target_pitch, start=0.05, end=1.35))
            audio = eng.render_instrument(inst, duration_s=1.6)
            self.assertGreater(float(np.max(np.abs(audio))), 0.02, f"{section} silent")
            measured = _measure_autocorr_midi(audio, sr, 0.30, 0.95)
            self.assertLess(abs(measured - target_pitch), 0.45, f"{section} pitch {measured:.2f} vs {target_pitch}")

        ens = StringEnsemble(sr=sr)
        ch = pretty_midi.Instrument(48, name="Strings")
        for p in (48, 55, 64, 72):
            ch.notes.append(pretty_midi.Note(velocity=82, pitch=p, start=0.05, end=1.8))
        out = ens.render_instrument(ch, duration_s=2.2)
        self.assertGreater(float(np.sqrt(np.mean(out[:, int(0.3 * sr) : int(1.5 * sr)] ** 2))), 0.01)

    def test_bigband_brass_staccato_expressive_sax_family_and_room_bus(self) -> None:
        sr = 44100
        try:
            VSCOInstrument("trumpet_stac", sr=sr)
            MTGSaxophone("tenor", sr=sr)
        except FileNotFoundError:
            self.skipTest("Optional local VSCO-2-CE / MTG SFZ libraries not installed")
        for section, pitch in [
            ("trumpet_stac", 67),
            ("trombone_stac", 50),
            ("horn_stac", 50),
            ("horn_sus", 50),
            ("trumpet_harmon", 63),
            ("trombone_vib", 55),
        ]:
            eng = VSCOInstrument(section, sr=sr)
            inst = pretty_midi.Instrument(56, name=section)
            end_s = 0.45 if section.endswith("_stac") else 1.15
            inst.notes.append(pretty_midi.Note(velocity=110, pitch=pitch, start=0.05, end=end_s))
            audio = eng.render_instrument(inst, duration_s=1.4, dynamic_timbre=True, timing_jitter_s=0.004, seed=7)
            self.assertGreater(float(np.max(np.abs(audio))), 0.015, f"{section} silent")
            self.assertEqual(eng.rejected_out_of_range, 0)

        # Verify alto, tenor, baritone expressive mode with vibrato/scoop/breath and brighter forte timbre.
        for variant, pitch in [("alto", 64), ("tenor", 60), ("baritone", 48)]:
            sax = MTGSaxophone(variant, sr=sr)
            inst = pretty_midi.Instrument(66, name=variant)
            inst.notes.append(pretty_midi.Note(velocity=112, pitch=pitch, start=0.12, end=1.10))
            audio = sax.render_instrument(inst, duration_s=1.4, expressive=True, seed=3)
            self.assertGreater(float(np.max(np.abs(audio))), 0.02, f"{variant} expressive silent")
            measured = _measure_autocorr_midi(audio, sr, 0.35, 0.90)
            self.assertLess(abs(measured - pitch), 0.55, f"{variant} pitch {measured:.2f} vs {pitch}")

        # Room bus adds realistic hall tail after dry impulse stops and rejects invalid inputs fail-closed.
        dry = np.zeros((2, sr), dtype=np.float32)
        dry[:, int(0.05 * sr) : int(0.10 * sr)] = 0.4
        glued = apply_room_bus({"brass": dry}, sr=sr, wet_map={"brass": 0.30})
        self.assertEqual(glued.shape, dry.shape)
        self.assertGreater(float(np.sqrt(np.mean(glued[:, int(0.20 * sr) : int(0.45 * sr)] ** 2))), 0.003)

        with self.assertRaises(ValueError):
            apply_room_bus({}, sr=sr)
        with self.assertRaises(ValueError):
            apply_room_bus({"a": dry, "b": dry[:, :100]}, sr=sr)
        with self.assertRaises(FileNotFoundError):
            apply_room_bus({"a": dry}, sr=sr, ir_path=Path("/nonexistent/ir.wav"))

    def test_negative_guards_unknown_section_range_empty_and_negative_start(self) -> None:
        with self.assertRaises(ValueError):
            VSCOInstrument("nonexistent_horn")
        with self.assertRaises(ValueError):
            MTGSaxophone("invalid_variant")

        try:
            sax = MTGSaxophone("tenor", sr=44100)
        except FileNotFoundError:
            return
        # Empty instrument -> clean silence, 0 rejected.
        empty = sax.render_instrument(pretty_midi.Instrument(66), duration_s=1.0)
        self.assertEqual(float(np.max(np.abs(empty))), 0.0)
        self.assertEqual(sax.rejected_out_of_range, 0)

        # Out-of-range pitch (MIDI 12) and negative start (-0.5) must be safely ignored/rejected.
        bad = pretty_midi.Instrument(66)
        bad.notes.append(pretty_midi.Note(velocity=90, pitch=12, start=0.1, end=0.8))
        bad.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=-0.5, end=0.5))
        audio_bad = sax.render_instrument(bad, duration_s=1.2)
        self.assertEqual(float(np.max(np.abs(audio_bad))), 0.0)
        self.assertEqual(sax.rejected_out_of_range, 1)

        trp = VSCOInstrument("trumpet", sr=44100)
        trp_bad = pretty_midi.Instrument(56)
        trp_bad.notes.append(pretty_midi.Note(velocity=90, pitch=20, start=0.1, end=0.8))
        self.assertEqual(float(np.max(np.abs(trp.render_instrument(trp_bad, duration_s=1.2)))), 0.0)
        self.assertEqual(trp.rejected_out_of_range, 1)

    def test_fresh_subprocess_loads_zero_forbidden_libraries(self) -> None:
        """Verify sfz_orchestra and sfz_engine never import LGPL/GPL libs."""
        code = (
            "import sys\n"
            "import bandleader.sfz_orchestra\n"
            "import bandleader.sfz_engine\n"
            "bad = [m for m in ('soxr', 'pedalboard', 'fluidsynth') if m in sys.modules]\n"
            "assert not bad, f'Forbidden modules loaded: {bad}'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Subprocess failed: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
