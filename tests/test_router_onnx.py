"""Unit, negative, license-isolation, and ONNX CPU integration tests for router_onnx."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap, SectionSummary
from bandleader.drum_director.router_onnx import (
    DEFAULT_MODEL_DIR,
    ROLE_LABELS,
    ContinuityGuardFSM,
    OnnxMusicRouter,
    serialize_bar_for_router,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_bar(
    idx: int,
    *,
    bass_db: float = -20.0,
    voc_act: float = 0.2,
    ens_db: float = -21.0,
    cent_hz: float = 2200.0,
    stop_str: float = 0.0,
    sil_beats: float = 0.0,
) -> BarDramaturgy:
    t0 = idx * 1.65
    t1 = (idx + 1) * 1.65
    return BarDramaturgy(
        bar_index=idx,
        section_id=0 if idx < 4 else 1,
        start_s=t0,
        end_s=t1,
        bpm=145.0,
        beats_per_bar=4,
        phrase_pos_4=(idx % 4) + 1,
        phrase_pos_8=(idx % 8) + 1,
        beat_times_s=[t0, t0 + 0.41, t0 + 0.82, t0 + 1.23],
        pulse_clarity=0.75,
        downbeat_confidence=0.95,
        backing_rms_db=-17.5,
        energy_delta_db=0.0,
        delta4_backing_db=0.0,
        energy_tier="mf",
        energy_trend_4bar="steady",
        vocal_rms_db=-22.0 if voc_act >= 0.4 else -55.0,
        delta4_vocal_db=0.0,
        vocal_level="high" if voc_act >= 0.4 else "absent",
        vocal_active_ratio=voc_act,
        vocal_active=voc_act >= 0.4,
        vocal_bleed_suspect=False,
        vocal_breath_slots=list(range(8)) if voc_act < 0.5 else [0, 1],
        bass_rms_db=bass_db,
        delta4_bass_db=0.0,
        bass_level="absent" if bass_db <= -55.0 else "high",
        bass_onset_slots=[] if bass_db <= -55.0 else [0, 4, 8, 12],
        ensemble_rms_db=ens_db,
        delta4_ensemble_db=0.0,
        ensemble_level="high" if ens_db > -22.0 else "mid",
        spectral_centroid_hz=cent_hz,
        ensemble_hit_slots=[{"slot": 0, "strength": 0.9}, {"slot": 8, "strength": 0.85}],
        brass_hit_strength=0.9,
        subdivision_syncopation=0.4,
        silence_window_beats=sil_beats,
        stop_candidate=stop_str >= 0.5,
        stop_strength=stop_str,
        novelty_score=0.3,
        is_drop_or_stop=stop_str >= 0.7,
        is_impact_entry=idx == 4,
    )


def _make_dmap(*, drums_excluded: bool = True) -> DramaturgyMap:
    bars = [_make_bar(i, bass_db=-88.0 if i < 2 else -20.0) for i in range(8)]
    sec = SectionSummary(
        section_id=0,
        start_bar=0,
        end_bar=7,
        start_s=0.0,
        end_s=13.2,
        bar_count=8,
        median_bpm=145.0,
        mean_backing_db=-18.0,
        mean_pulse_clarity=0.75,
        mean_vocal_active_ratio=0.2,
        mean_bass_db=-35.0,
        mean_ensemble_db=-21.0,
        mean_centroid_hz=2200.0,
        mean_syncopation=0.4,
        character_tags=["mid_energy"],
    )
    return DramaturgyMap(
        schema_version="ear_v2.2",
        track_name="unit_test_track",
        source_path="/tmp/unit.wav",
        source_sha256="deadbeef",
        sample_rate=44100,
        duration_s=13.2,
        drums_excluded=drums_excluded,
        median_bpm=145.0,
        beats_per_bar=4,
        beat_times_s=[i * 0.41 for i in range(32)],
        downbeat_times_s=[i * 1.65 for i in range(8)],
        sections=[sec],
        bars=bars,
        forbidden_imports_loaded=[],
    )


class TestRouterOnnxUnitAndNegativeGates(unittest.TestCase):
    def test_continuity_fsm_rejects_illegal_role_fail_closed(self) -> None:
        fsm = ContinuityGuardFSM()
        with self.assertRaises(ValueError):
            fsm.step({"untrusted_role": 1.0})

    def test_continuity_fsm_rejects_nan_probability_fail_closed(self) -> None:
        fsm = ContinuityGuardFSM()
        with self.assertRaises(ValueError):
            fsm.step({"tacet": float("nan")})

    def test_continuity_fsm_holds_on_abstain_and_hysteresis(self) -> None:
        fsm = ContinuityGuardFSM(min_dwell_bars=4, initial_mode="tight_syncopated_16th")
        probs_abstain = {k: (0.8 if k == "ABSTAIN" else 0.02) for k in ROLE_LABELS}
        mode, reason = fsm.step(probs_abstain)
        self.assertEqual(mode, "tight_syncopated_16th")
        self.assertEqual(reason, "hold_abstain")

        probs_switch = {k: (0.7 if k == "stadium_chorus" else 0.02) for k in ROLE_LABELS}
        mode2, reason2 = fsm.step(probs_switch)
        self.assertEqual(mode2, "tight_syncopated_16th")
        self.assertEqual(reason2, "hold_hysteresis")

    def test_serializer_rejects_unknown_style(self) -> None:
        bar = _make_bar(0)
        with self.assertRaises(ValueError):
            serialize_bar_for_router(bar, duration_s=100.0, style="invalid_style", next_section_change=False)

    def test_tacet_cymbal_swell_only_on_section_exit(self) -> None:
        from bandleader.drum_director.router_onnx import _select_fill

        self.assertEqual(
            _select_fill("tacet", "stop_or_hit", "rest_on_brass_cut", 0.0, next_section_change=False),
            "none",
        )
        self.assertEqual(
            _select_fill("tacet", "stop_or_hit", "rest_on_brass_cut", 0.0, next_section_change=True),
            "cymbal_swell",
        )

    def test_missing_model_dir_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            OnnxMusicRouter(Path("/tmp/nonexistent_music_router_dir_xyz"))

    def test_subprocess_license_isolation_zero_torch_and_zero_forbidden(self) -> None:
        code = (
            "import sys; "
            "from bandleader.drum_director.router_onnx import OnnxMusicRouter; "
            "from bandleader.drum_director.ear_v2 import check_forbidden_imports; "
            "assert check_forbidden_imports() == [], check_forbidden_imports(); "
            "assert 'torch' not in sys.modules, 'PyTorch must not load in router_onnx'; "
            "print('ISOLATION_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ISOLATION_OK", proc.stdout)

    @unittest.skipUnless((DEFAULT_MODEL_DIR / "music_router_v3_int8.onnx").is_file(), "Local ONNX weights absent")
    def test_live_onnx_abstain_negative_gate_and_drums_excluded_guard(self) -> None:
        router = OnnxMusicRouter(DEFAULT_MODEL_DIR, intra_op_threads=4)

        # Negative gate: corrupted input must yield ABSTAIN.
        out = router.infer_text("ERR sensor_underrun B:NaN V:NaN O:NaN ST:unknown")
        self.assertEqual(out["raw_role"], "ABSTAIN")
        self.assertGreater(out["role_probs"]["ABSTAIN"], 0.50)

        # Negative gate: DramaturgyMap with drums_excluded=False must be rejected fail-closed.
        bad_map = _make_dmap(drums_excluded=False)
        with self.assertRaises(ValueError):
            router.route_track(bad_map, style="marching")

        # Positive gate: valid drumless map routes cleanly with validated decisions.
        good_map = _make_dmap(drums_excluded=True)
        res = router.route_track(good_map, style="marching")
        self.assertEqual(len(res.decisions), len(good_map.bars))
        self.assertGreaterEqual(res.shortcuts_0ms, 1)


if __name__ == "__main__":
    unittest.main()
