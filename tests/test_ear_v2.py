"""Unit and fail-closed negative tests for AI Ear v2 (drumless PMR)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from bandleader.drum_director.ear_v2 import (
    FORBIDDEN_MODULES,
    analyze_drumless_backing,
    build_drumless_mix,
)


def _synthetic_beat_fn(bpm: float = 120.0):
    """Deterministic 50 Hz beat/downbeat activations for fast offline unit tests."""
    ibi = 60.0 / bpm

    def _fn(audio_mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        dur_s = len(audio_mono) / float(sr)
        fps = 50.0
        n = int(round(dur_s * fps))
        t = np.arange(n, dtype=np.float64) / fps
        bp = np.full(n, 0.02, dtype=np.float32)
        dp = np.full(n, 0.01, dtype=np.float32)
        k = 0
        while k * ibi < dur_s:
            bt = k * ibi
            # Simulate weak pulse clarity during a 0..8s chorale intro.
            amp = 0.22 if bt < 7.8 else 0.92
            bp = np.maximum(bp, (amp * np.exp(-0.5 * ((t - bt) / 0.025) ** 2)).astype(np.float32))
            if k % 4 == 0:
                dp = np.maximum(
                    dp, (amp * 0.95 * np.exp(-0.5 * ((t - bt) / 0.025) ** 2)).astype(np.float32)
                )
            k += 1
        return bp, dp

    return _fn


def _make_synthetic_stems(root: Path, sr: int = 22050, dur_s: float = 32.0) -> tuple[Path, dict[str, Path]]:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Other (chorale 0-8s, fuller brass 8-16s, stop gap at 16.5-17.8s, bright finale 18-32s).
    other = np.zeros(n, dtype=np.float64)
    m_intro = t < 8.0
    m_mid = (t >= 8.0) & (t < 16.0)
    m_stop_bar = (t >= 16.0) & (t < 18.0)
    m_fin = t >= 18.0
    other[m_intro] = 0.08 * np.sin(2 * np.pi * 261.6 * t[m_intro])
    other[m_mid] = 0.22 * np.sin(2 * np.pi * 440.0 * t[m_mid])
    # Sharp drop leaving >1.1s silence inside bar 8 (16-18s).
    m_stop_hit = (t >= 16.0) & (t < 16.35)
    other[m_stop_hit] = 0.25 * np.sin(2 * np.pi * 523.25 * t[m_stop_hit])
    other[m_fin] = (
        0.26 * np.sin(2 * np.pi * 880.0 * t[m_fin])
        + 0.18 * np.sin(2 * np.pi * 1760.0 * t[m_fin])
    )
    # Add sharp brass stabs every beat in finale.
    for bt in np.arange(18.0, 31.5, 0.5):
        i0 = int(round(bt * sr))
        i1 = min(n, i0 + int(0.06 * sr))
        env = np.exp(-np.linspace(0.0, 6.0, i1 - i0))
        other[i0:i1] += 0.35 * env * np.sin(2 * np.pi * 1320.0 * t[i0:i1])

    # Bass absent in intro (0-8s), strong from 8-32s except stop gap.
    bass = np.zeros(n, dtype=np.float64)
    bass[m_mid] = 0.25 * np.sin(2 * np.pi * 82.4 * t[m_mid])
    bass[m_fin] = 0.30 * np.sin(2 * np.pi * 98.0 * t[m_fin])

    # Vocals pitched singing during 8-16s only.
    vocals = np.zeros(n, dtype=np.float64)
    vocals[m_mid] = 0.20 * np.sin(2 * np.pi * 330.0 * t[m_mid])

    # Loud decoy drums.wav that MUST NEVER leak into build_drumless_mix.
    drums_decoy = 0.90 * np.sin(2 * np.pi * 1000.0 * t)

    def _write(name: str, sig: np.ndarray) -> Path:
        p = root / name
        stereo = np.stack([sig, sig], axis=-1).astype(np.float32)
        sf.write(str(p), stereo, sr, subtype="PCM_24")
        return p

    _write("drums.wav", drums_decoy)
    _write("other.wav", other)
    _write("bass.wav", bass)
    _write("vocals.wav", vocals)
    _write("piano.wav", np.zeros(n, dtype=np.float64))
    _write("guitar.wav", np.zeros(n, dtype=np.float64))

    no_drums_wav, stems = build_drumless_mix(root, root / "no_drums.wav")
    return no_drums_wav, stems


class TestEarV2(unittest.TestCase):
    def test_build_drumless_mix_excludes_drums_wav(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            no_drums_wav, stems = _make_synthetic_stems(root)
            self.assertNotIn("drums", stems)
            y, _ = sf.read(str(no_drums_wav), dtype="float32")
            # Decoy drums.wav has 0.90 peak; intro (0-8s) of no_drums must stay near 0.08.
            intro_peak = float(np.max(np.abs(y[: 22050 * 4])))
            self.assertLess(intro_peak, 0.15)

    def test_strict_blind_rejects_drum_stem_path_and_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            no_drums_wav, stems = _make_synthetic_stems(root)
            with self.assertRaises(ValueError):
                analyze_drumless_backing(
                    backing_wav=root / "drums.wav",
                    track_name="bad",
                    strict_blind=True,
                    neural_beat_fn=_synthetic_beat_fn(),
                )
            bad_stems = dict(stems)
            bad_stems["drums"] = root / "drums.wav"
            with self.assertRaises(ValueError):
                analyze_drumless_backing(
                    backing_wav=no_drums_wav,
                    track_name="bad_key",
                    stem_paths=bad_stems,
                    strict_blind=True,
                    neural_beat_fn=_synthetic_beat_fn(),
                )

    def test_rejects_too_short_and_silent_audio_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sr = 22050
            short_wav = root / "short_no_drums.wav"
            sf.write(str(short_wav), np.zeros((sr * 2, 2), dtype=np.float32), sr)
            with self.assertRaises(ValueError):
                analyze_drumless_backing(
                    short_wav, "short", strict_blind=True, neural_beat_fn=_synthetic_beat_fn()
                )

            silent_wav = root / "silent_no_drums.wav"
            sf.write(str(silent_wav), np.zeros((sr * 8, 2), dtype=np.float32), sr)
            with self.assertRaises(ValueError):
                analyze_drumless_backing(
                    silent_wav, "silent", strict_blind=True, neural_beat_fn=_synthetic_beat_fn()
                )

    def test_detects_tacet_bass_stop_and_sections_blindly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            no_drums_wav, stems = _make_synthetic_stems(root)
            dmap = analyze_drumless_backing(
                backing_wav=no_drums_wav,
                track_name="Synthetic Test",
                stem_paths=stems,
                strict_blind=True,
                neural_beat_fn=_synthetic_beat_fn(120.0),
            )
            self.assertTrue(dmap.drums_excluded)
            self.assertEqual(dmap.forbidden_imports_loaded, [])
            self.assertAlmostEqual(dmap.median_bpm, 120.0, delta=3.0)
            self.assertGreaterEqual(len(dmap.bars), 14)
            self.assertGreaterEqual(len(dmap.sections), 2)

            # Intro bars (0-6s) have absent bass; mid bars (10-14s) have active bass & vocals.
            intro_bars = [b for b in dmap.bars if b.end_s <= 7.5]
            self.assertTrue(intro_bars)
            self.assertTrue(all(b.bass_level == "absent" for b in intro_bars))

            mid_bars = [b for b in dmap.bars if b.start_s >= 8.5 and b.end_s <= 15.5]
            self.assertTrue(mid_bars)
            self.assertTrue(all(b.vocal_active for b in mid_bars))
            self.assertTrue(all(b.bass_level != "absent" for b in mid_bars))

            # Stop bar around 16-18s must trigger stop_candidate and silence_window_beats.
            stop_bars = [b for b in dmap.bars if b.start_s <= 17.0 <= b.end_s]
            self.assertTrue(stop_bars)
            self.assertTrue(any(b.stop_candidate and b.silence_window_beats >= 0.45 for b in stop_bars))

            # Verify JSON round-trip and Basal-required symbolic fields.
            out_json = dmap.save_json(root / "dramaturgy_map.json")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            b0 = payload["bars"][0]
            for key in (
                "phrase_pos_4",
                "phrase_pos_8",
                "delta4_backing_db",
                "bass_level",
                "vocal_level",
                "ensemble_level",
                "energy_trend_4bar",
                "silence_window_beats",
                "stop_candidate",
                "brass_hit_strength",
                "vocal_active",
            ):
                self.assertIn(key, b0)

    def test_zero_forbidden_imports_in_clean_subprocess(self) -> None:
        code = (
            "import sys; "
            "import bandleader.drum_director.ear_v2 as e; "
            "bad = [m for m in (*e.FORBIDDEN_MODULES, 'librosa') if m in sys.modules]; "
            "assert not bad, f'Forbidden loaded: {bad}'"
        )
        repo_root = str(Path(__file__).resolve().parents[1])
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env={"PYTHONPATH": "src", "PATH": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertEqual(len(FORBIDDEN_MODULES), 4)


if __name__ == "__main__":
    unittest.main()
