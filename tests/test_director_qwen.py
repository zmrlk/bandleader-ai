"""Unit and fail-closed negative tests for Qwen4 System 2 Director & half-time meter."""

from __future__ import annotations

import json
import unittest

from bandleader.drum_director.director_qwen import (
    SectionPlan,
    direct_track_with_qwen4,
    expand_section_plans_to_bars,
    parse_and_validate_section_plans,
)
from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap, SectionSummary
from bandleader.drum_director.rudiment_engine import BarDecision, generate_drum_performance


def _make_multisection_dmap(median_bpm: float = 146.0) -> DramaturgyMap:
    """Create a synthetic 4-section drumless track: intro tacet, vocal verse, brass climax, quiet outro."""
    bars: list[BarDramaturgy] = []
    sec_defs = [
        (0, 0, 3, -24.0, -88.0, -34.0, 0.75, 1300.0),   # intro no bass
        (1, 4, 7, -19.0, -24.0, -30.0, 0.80, 1150.0),   # vocal verse
        (2, 8, 11, -15.5, -19.0, -19.5, 0.08, 3300.0),  # instrumental brass climax
        (3, 12, 15, -29.0, -88.0, -40.0, 0.20, 2100.0), # quiet no-bass outro
    ]
    bar_dur = 240.0 / median_bpm
    sections: list[SectionSummary] = []
    for sid, sb, eb, back_db, bass_db, ens_db, vox_r, cent in sec_defs:
        sections.append(
            SectionSummary(
                section_id=sid,
                start_bar=sb,
                end_bar=eb,
                start_s=sb * bar_dur,
                end_s=(eb + 1) * bar_dur,
                bar_count=eb - sb + 1,
                median_bpm=median_bpm,
                mean_backing_db=back_db,
                mean_pulse_clarity=0.2 if bass_db < -50 else 0.75,
                mean_vocal_active_ratio=vox_r,
                mean_bass_db=bass_db,
                mean_ensemble_db=ens_db,
                mean_centroid_hz=cent,
                mean_syncopation=0.48,
                character_tags=[],
            )
        )
        for bi in range(sb, eb + 1):
            t0 = bi * bar_dur
            t1 = t0 + bar_dur
            bars.append(
                BarDramaturgy(
                    bar_index=bi,
                    section_id=sid,
                    start_s=t0,
                    end_s=t1,
                    bpm=median_bpm,
                    beats_per_bar=4,
                    phrase_pos_4=((bi - sb) % 4) + 1,
                    phrase_pos_8=((bi - sb) % 8) + 1,
                    beat_times_s=[t0 + k * (bar_dur / 4.0) for k in range(4)],
                    pulse_clarity=0.2 if bass_db < -50 else 0.75,
                    downbeat_confidence=0.9,
                    backing_rms_db=back_db,
                    energy_delta_db=0.0,
                    delta4_backing_db=0.0,
                    energy_tier="mp",
                    energy_trend_4bar="steady",
                    vocal_rms_db=-18.0 if vox_r > 0.5 else -55.0,
                    delta4_vocal_db=0.0,
                    vocal_level="high" if vox_r > 0.5 else "absent",
                    vocal_active_ratio=vox_r,
                    vocal_active=vox_r > 0.45,
                    vocal_bleed_suspect=False,
                    vocal_breath_slots=[7, 15],
                    bass_rms_db=bass_db,
                    delta4_bass_db=0.0,
                    bass_level="absent" if bass_db < -50 else "high",
                    bass_onset_slots=[] if bass_db < -50 else [0, 6, 10],
                    ensemble_rms_db=ens_db,
                    delta4_ensemble_db=0.0,
                    ensemble_level="high" if ens_db > -23 else "low",
                    spectral_centroid_hz=cent,
                    ensemble_hit_slots=[{"slot": 0, "strength": 0.92}],
                    brass_hit_strength=0.95 if ens_db > -23 else 0.2,
                    subdivision_syncopation=0.48,
                    silence_window_beats=0.0,
                    stop_candidate=False,
                    stop_strength=0.0,
                    novelty_score=0.5,
                    is_drop_or_stop=False,
                    is_impact_entry=(bi == 4),
                )
            )
    return DramaturgyMap(
        schema_version="ear_v2.2",
        track_name="Synthetic",
        source_path="synth_no_drums.wav",
        source_sha256="a" * 64,
        sample_rate=44100,
        duration_s=16 * bar_dur,
        drums_excluded=True,
        median_bpm=median_bpm,
        beats_per_bar=4,
        beat_times_s=[k * (bar_dur / 4.0) for k in range(64)],
        downbeat_times_s=[k * bar_dur for k in range(16)],
        sections=sections,
        bars=bars,
        forbidden_imports_loaded=[],
    )


class TestDirectorQwen(unittest.TestCase):
    def test_parser_fails_closed_on_malformed_or_hallucinated_llm_output(self) -> None:
        dmap = _make_multisection_dmap()
        with self.assertRaises(ValueError):
            parse_and_validate_section_plans("{not json", dmap)
        with self.assertRaises(ValueError):
            parse_and_validate_section_plans(json.dumps({"sections": []}), dmap)

        # Hallucinated mode -> rejected fail-closed.
        bad_mode = {
            "sections": [
                {"section_id": 0, "mode": "tacet"},
                {"section_id": 1, "mode": "blast_beat_metal"},
                {"section_id": 2, "mode": "epic_finale"},
                {"section_id": 3, "mode": "shimmer_outro"},
            ]
        }
        with self.assertRaises(ValueError):
            parse_and_validate_section_plans(json.dumps(bad_mode), dmap)

        # Hallucinated fill -> rejected fail-closed.
        bad_fill = {
            "sections": [
                {"section_id": 0, "mode": "tacet", "transition_fill": "nuclear_explosion"},
                {"section_id": 1, "mode": "tight_syncopated_16th"},
                {"section_id": 2, "mode": "epic_finale"},
                {"section_id": 3, "mode": "shimmer_outro"},
            ]
        }
        with self.assertRaises(ValueError):
            parse_and_validate_section_plans(json.dumps(bad_fill), dmap)

    def test_acoustic_safety_guards_clamp_hostile_llm_choices(self) -> None:
        dmap = _make_multisection_dmap()
        # Hostile LLM tries to put stadium_chorus in no-bass intro, DCI solo over vocal verse,
        # and stadium_chorus in quiet no-bass outro.
        hostile_plans = [
            SectionPlan(0, "stadium_chorus", 0.0, "none", "bad intro"),
            SectionPlan(1, "dci_battery_feature", 0.0, "none", "drowns singer"),
            SectionPlan(2, "epic_finale", 0.1, "none", "climax"),
            SectionPlan(3, "stadium_chorus", 0.0, "tom_fill_2beat", "ruins outro"),
        ]
        decs = expand_section_plans_to_bars(dmap, hostile_plans)
        # Intro clamped to tacet; vocal verse clamped to tight_syncopated_16th; outro clamped to shimmer_outro.
        self.assertEqual(decs[0].mode, "tacet")
        self.assertEqual(decs[5].mode, "tight_syncopated_16th")
        self.assertEqual(decs[9].mode, "epic_finale")
        self.assertEqual(decs[13].mode, "shimmer_outro")
        self.assertEqual(decs[15].fill_end, "none")

    def test_halftime_pocket_puts_snare_on_beat_3_at_146_bpm(self) -> None:
        dmap_fast = _make_multisection_dmap(median_bpm=146.0)
        decs = [BarDecision(bar_index=i, mode="tight_syncopated_16th", intensity=0.8) for i in range(16)]
        hits = generate_drum_performance(dmap_fast, decs, seed=1)
        bar5_snares = sorted(h.slot_16th for h in hits if h.bar_index == 5 and h.voice == "snare_center")
        self.assertEqual(bar5_snares, [8.0])

        # Standard tempo (100 BPM) keeps backbeat on Beats 2 and 4 (slots 4.0 and 12.0).
        dmap_std = _make_multisection_dmap(median_bpm=100.0)
        hits_std = generate_drum_performance(dmap_std, decs, seed=1)
        bar5_std_snares = sorted(h.slot_16th for h in hits_std if h.bar_index == 5 and h.voice == "snare_center")
        self.assertEqual(bar5_std_snares, [4.0, 12.0])

    def test_unreachable_ollama_fails_closed_or_uses_clean_fallback(self) -> None:
        dmap = _make_multisection_dmap()
        bad_url = "http://127.0.0.1:1/api/generate"
        with self.assertRaises(RuntimeError):
            direct_track_with_qwen4(dmap, ollama_url=bad_url, allow_fallback=False)
        decs, meta = direct_track_with_qwen4(dmap, ollama_url=bad_url, allow_fallback=True)
        self.assertEqual(len(decs), 16)
        self.assertEqual(meta["model"], "deterministic_section_fallback")
        self.assertEqual(decs[0].mode, "tacet")
        self.assertEqual(decs[13].mode, "shimmer_outro")


if __name__ == "__main__":
    unittest.main()
