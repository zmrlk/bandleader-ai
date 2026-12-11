"""Unit and fail-closed negative tests for Rudiment Engine & CC0 SFZ Percussion Renderer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap, SectionSummary
from bandleader.drum_director.percussion_sfz import (
    MultiKitPercussionRenderer,
    limit_true_peak,
    measure_true_peak_dbtp,
)
from bandleader.drum_director.rudiment_engine import (
    ALLOWED_MODES,
    KIT_HAND_VOICES,
    BarDecision,
    DrumHit,
    enforce_hand_physics,
    generate_baseline_fsm_decisions,
    generate_drum_performance,
    load_decisions_json,
    save_decisions_json,
    validate_decisions,
)


def _make_dummy_dmap(n_bars: int = 12) -> DramaturgyMap:
    bars: list[BarDramaturgy] = []
    for i in range(n_bars):
        t0 = i * 2.0
        t1 = t0 + 2.0
        bass_absent = i < 2
        bars.append(
            BarDramaturgy(
                bar_index=i,
                section_id=i // 4,
                start_s=t0,
                end_s=t1,
                bpm=120.0,
                beats_per_bar=4,
                phrase_pos_4=(i % 4) + 1,
                phrase_pos_8=(i % 8) + 1,
                beat_times_s=[t0, t0 + 0.5, t0 + 1.0, t0 + 1.5],
                pulse_clarity=0.2 if bass_absent else 0.8,
                downbeat_confidence=0.8,
                backing_rms_db=-26.0 if bass_absent else -15.0,
                energy_delta_db=11.0 if i == 2 else 0.0,
                delta4_backing_db=0.0,
                energy_tier="p" if bass_absent else "mf",
                energy_trend_4bar="steady",
                vocal_rms_db=-18.0 if 2 <= i < 6 else -60.0,
                delta4_vocal_db=0.0,
                vocal_level="mid" if 2 <= i < 6 else "absent",
                vocal_active_ratio=0.7 if 2 <= i < 6 else 0.0,
                vocal_active=2 <= i < 6,
                vocal_bleed_suspect=False,
                vocal_breath_slots=[7, 15],
                bass_rms_db=-88.0 if bass_absent else (-42.0 if i == 9 else -18.0),
                delta4_bass_db=0.0,
                bass_level="absent" if bass_absent else ("low" if i == 9 else "high"),
                bass_onset_slots=[0, 6, 10],
                ensemble_rms_db=-45.0 if i == 9 else (-16.0 if i >= 6 else -24.0),
                delta4_ensemble_db=0.0,
                ensemble_level="low" if i == 9 else ("high" if i >= 6 else "mid"),
                spectral_centroid_hz=2400.0 if i >= 6 else 1200.0,
                ensemble_hit_slots=[{"slot": 0, "strength": 0.95}, {"slot": 8, "strength": 0.90}],
                brass_hit_strength=0.95 if i >= 6 else 0.4,
                subdivision_syncopation=0.48,
                silence_window_beats=2.0 if i == 9 else 0.0,
                stop_candidate=i == 9,
                stop_strength=1.0 if i == 9 else 0.0,
                novelty_score=0.5,
                is_drop_or_stop=i == 9,
                is_impact_entry=i == 2,
            )
        )
    return DramaturgyMap(
        schema_version="ear_v2.2",
        track_name="Dummy",
        source_path="dummy_no_drums.wav",
        source_sha256="0" * 64,
        sample_rate=44100,
        duration_s=n_bars * 2.0,
        drums_excluded=True,
        median_bpm=120.0,
        beats_per_bar=4,
        beat_times_s=[k * 0.5 for k in range(n_bars * 4)],
        downbeat_times_s=[k * 2.0 for k in range(n_bars)],
        sections=[
            SectionSummary(
                section_id=0,
                start_bar=0,
                end_bar=n_bars - 1,
                start_s=0.0,
                end_s=n_bars * 2.0,
                bar_count=n_bars,
                median_bpm=120.0,
                mean_backing_db=-18.0,
                mean_pulse_clarity=0.7,
                mean_vocal_active_ratio=0.3,
                mean_bass_db=-24.0,
                mean_ensemble_db=-20.0,
                mean_centroid_hz=1800.0,
                mean_syncopation=0.48,
                character_tags=[],
            )
        ],
        bars=bars,
        forbidden_imports_loaded=[],
    )


class TestRudimentAndSfz(unittest.TestCase):
    def test_validate_decisions_fail_closed_on_invalid_inputs(self) -> None:
        dmap = _make_dummy_dmap(4)
        good = [BarDecision(bar_index=i, mode="tacet", intensity=0.0) for i in range(4)]
        self.assertEqual(len(validate_decisions(dmap, good)), 4)

        # Wrong length -> fail closed.
        with self.assertRaises(ValueError):
            validate_decisions(dmap, good[:3])

        # Unknown mode from untrusted LLM/Basal -> fail closed.
        bad_mode = list(good)
        bad_mode[1] = BarDecision(bar_index=1, mode="invalid_jazz_blast", intensity=0.5)
        with self.assertRaises(ValueError):
            validate_decisions(dmap, bad_mode)

        # Out-of-range intensity -> fail closed.
        bad_int = list(good)
        bad_int[2] = BarDecision(bar_index=2, mode="stadium_chorus", intensity=1.5)
        with self.assertRaises(ValueError):
            validate_decisions(dmap, bad_int)

        # Unknown fill -> fail closed.
        bad_fill = list(good)
        bad_fill[3] = BarDecision(bar_index=3, mode="stadium_chorus", intensity=0.8, fill_end="laser_fill")
        with self.assertRaises(ValueError):
            validate_decisions(dmap, bad_fill)

    def test_hand_physics_never_allows_three_simultaneous_kit_hands(self) -> None:
        # Inject 3 simultaneous kit-hand hits + 1 foot hit at t=1.0s.
        hits = [
            DrumHit(1.000, "snare_rim", 0.95, "L", 0, 0.0),
            DrumHit(1.002, "crash", 0.90, "R", 0, 0.0),
            DrumHit(1.003, "tom_1", 0.50, "R", 0, 0.0),  # physically impossible 3rd hand!
            DrumHit(1.000, "kick", 0.92, "F", 0, 0.0),   # foot is allowed!
        ]
        cleaned = enforce_hand_physics(hits)
        kit_hands = [h for h in cleaned if h.voice in KIT_HAND_VOICES]
        feet = [h for h in cleaned if h.voice == "kick"]
        self.assertEqual(len(kit_hands), 2)
        self.assertEqual(len(feet), 1)
        # Lowest velocity 3rd hand (tom_1) must be dropped.
        self.assertNotIn("tom_1", {h.voice for h in kit_hands})

    def test_all_seven_modes_generate_valid_hits_and_roundtrip_json(self) -> None:
        dmap = _make_dummy_dmap(len(ALLOWED_MODES))
        decs = [
            BarDecision(
                bar_index=i,
                mode=m,
                intensity=0.0 if m == "tacet" else 0.85,
                fill_end="quad_cascade" if m == "dci_battery_feature" else "none",
            )
            for i, m in enumerate(ALLOWED_MODES)
        ]
        with tempfile.TemporaryDirectory() as td:
            p = save_decisions_json(decs, Path(td) / "decisions.json")
            reloaded = load_decisions_json(p, dmap)
            self.assertEqual(len(reloaded), len(ALLOWED_MODES))
        hits = generate_drum_performance(dmap, decs, seed=7)
        voices = {h.voice for h in hits}
        # Verify DCI battery voices and BellTree outro actually emit.
        self.assertIn("marching_snare", voices)
        self.assertIn("quad_1", voices)
        self.assertIn("mbass_5", voices)
        self.assertIn("bell_tree", voices)

    def test_sfz_renderer_all_cc0_voices_exist_and_render_clean_true_peak(self) -> None:
        renderer = MultiKitPercussionRenderer(sr=44100)
        try:
            counts = renderer.verify_voices_available()
        except FileNotFoundError:
            self.skipTest("Optional local CC0 SFZ percussion libraries not installed")
        if not counts or not all(c > 0 for c in counts.values()):
            self.skipTest("Optional local CC0 SFZ percussion libraries not installed")
        self.assertGreaterEqual(len(counts), 28)

        # Render a 3s multi-voice showcase including open->closed hi-hat choke & DCI splits.
        hits = [
            DrumHit(0.10, "kick", 0.90, "F", 0, 0.0),
            DrumHit(0.10, "hh_open", 0.80, "R", 0, 0.0, choke_group="hihat"),
            DrumHit(0.35, "hh_tc", 0.70, "R", 0, 4.0, choke_group="hihat"),
            DrumHit(0.50, "marching_rim", 0.95, "R", 0, 8.0),
            DrumHit(0.75, "quad_1", 0.88, "R", 0, 10.0),
            DrumHit(0.90, "mbass_1", 0.85, "E", 0, 12.0),
            DrumHit(1.05, "mbass_5", 0.95, "E", 0, 14.0),
            DrumHit(1.30, "concert_bd", 0.96, "E", 1, 0.0),
            DrumHit(1.30, "piatti", 0.85, "E", 1, 0.0),
            DrumHit(1.80, "bell_tree", 0.65, "E", 1, 8.0),
        ]
        pcm = renderer.render_hits(hits, duration_s=3.0, room_wet=0.18, target_dbtp=-1.6)
        self.assertEqual(pcm.shape, (44100 * 3, 2))
        dbtp = measure_true_peak_dbtp(pcm, oversample=4)
        self.assertLessEqual(dbtp, -1.55)
        self.assertGreater(dbtp, -20.0)

    def test_true_peak_limiter_tames_overdriven_signal(self) -> None:
        hot = np.ones((4410, 2), dtype=np.float32) * 3.5
        limited = limit_true_peak(hot, target_dbtp=-1.6)
        self.assertLessEqual(measure_true_peak_dbtp(limited, oversample=4), -1.55)

    def test_zero_forbidden_imports_in_clean_subprocess(self) -> None:
        code = (
            "import sys; "
            "from bandleader.drum_director import ear_v2, rudiment_engine, percussion_sfz, director_qwen; "
            "bad = ear_v2.check_forbidden_imports(); "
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

    def test_baseline_fsm_respects_tacet_and_generates_contrast(self) -> None:
        dmap = _make_dummy_dmap(12)
        decs = generate_baseline_fsm_decisions(dmap, min_dwell=2)
        self.assertEqual(decs[0].mode, "tacet")
        self.assertEqual(decs[1].mode, "tacet")
        self.assertNotEqual(decs[2].mode, "tacet")
        self.assertTrue(decs[9].stop_bar)


if __name__ == "__main__":
    unittest.main()
