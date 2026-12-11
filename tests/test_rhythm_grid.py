"""Unit, negative (fail-closed), Anti-Casio-Clone, and Formal Kernel tests for 8-family `rhythm_grid.py`."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from bandleader.music_kernel.checker import check_score
from bandleader.music_kernel.rhythm_grid import (
    ORCHESTRA_FAMILIES,
    BarRhythmGrid,
    EnsembleRhythmPlan,
    SectionRhythmRule,
    grid_from_ear_bar,
    make_ballad_arpeggio_bar,
    make_dci_pickup_bar,
    make_fanfare_syncopated_bar,
    normalize_family,
    realize_bar_events,
    realize_section_to_score_events,
    validate_anti_casio_clone,
)
from bandleader.music_kernel.schema import ChordContext, ScoreIR, ScoreNote, ScoreRest, VocalEvent


class TestRhythmGrid(unittest.TestCase):
    def test_eight_families_and_legacy_aliases_resolve_cleanly(self) -> None:
        self.assertEqual(len(ORCHESTRA_FAMILIES), 8)
        self.assertEqual(normalize_family("bass"), "bass_low")
        self.assertEqual(normalize_family("harp_keys"), "guitar_keys")
        self.assertEqual(normalize_family("brass"), "brass_harm")
        self.assertEqual(normalize_family("strings"), "strings_high")
        self.assertEqual(normalize_family("sax"), "woodwinds_sax")
        with self.assertRaises(ValueError):
            normalize_family("kazoo")

    def test_anti_casio_clone_passes_idiomatic_bars_and_catches_all_five_violations(self) -> None:
        ballad = make_ballad_arpeggio_bar(
            bar_index=2,
            start_s=0.0,
            end_s=2.0,
            breath_slots=(10, 12, 14),
            include_woodwind_counter=True,
        )
        self.assertEqual(validate_anti_casio_clone(ballad, vocal_active=True), [])

        fanfare = make_fanfare_syncopated_bar(bar_index=19, start_s=12.16, end_s=14.04)
        self.assertEqual(validate_anti_casio_clone(fanfare, vocal_active=False), [])
        # When vocals are active, brass_lead FOREGROUND must be caught by AC2
        ac2 = validate_anti_casio_clone(fanfare, vocal_active=True)
        self.assertTrue(any(v.code == "AC2_FOREGROUND_EXCLUSIVITY" for v in ac2))

        # Construct a classic CASIO_CLONE bar: 5 pitched families playing identical sustained pad
        casio_rules = {
            "drums": SectionRhythmRule("drums", "kick_lock", active_slots=(0, 8)),
        }
        for fam in (
            "bass_low",
            "guitar_keys",
            "brass_lead",
            "brass_harm",
            "strings_high",
            "strings_low",
            "woodwinds_sax",
        ):
            casio_rules[fam] = SectionRhythmRule(
                fam,
                "swell_into_hit",
                active_slots=(0,),
                articulation="legato",
                functional_layer="HARMONIC_BED",
            )
        casio_grid = BarRhythmGrid(
            bar_index=5,
            start_s=0.0,
            end_s=2.0,
            hit_slots=(0,),
            section_rules=casio_rules,
        )
        v_codes = {v.code for v in validate_anti_casio_clone(casio_grid, vocal_active=False)}
        self.assertIn("AC1_MAX_SUSTAIN_BED", v_codes)
        self.assertIn("AC4_BREATHING_ORCHESTRATION", v_codes)
        self.assertIn("AC5_CASIO_CLONE_POCKET", v_codes)

    def test_joint_pocket_anticipation_and_hard_cut_alignment(self) -> None:
        """All locked families must land on the exact same millisecond on beat 4& and stop on hard cut."""
        bar19 = make_fanfare_syncopated_bar(
            bar_index=19,
            start_s=12.16,
            end_s=14.04,
            kick_slots=(0, 14),
            backbeat_slots=(8,),
            hit_slots=(0, 8),
            syncopation_slots=(4,),
            anticipation_slots=(14,),
        )
        bar21 = make_fanfare_syncopated_bar(
            bar_index=21,
            start_s=15.44,
            end_s=16.50,
            kick_slots=(0, 6, 12),
            backbeat_slots=(14,),
            hit_slots=(0,),
            syncopation_slots=(),
            anticipation_slots=(),
            cut_slots=(6,),
        )
        plan = EnsembleRhythmPlan(track_id="magic_m1_v2_test", bars=(bar19, bar21))
        self.assertEqual(plan.verify_joint_pocket(tolerance_s=0.001), [])

        expected_antic_t = bar19.slot_time_s(14)
        for sec in ("drums", "bass_low", "brass_lead", "brass_harm", "guitar_keys", "strings_low"):
            evs = [e for e in realize_bar_events(bar19, sec) if not e.is_cut and e.slot == 14]
            self.assertEqual(len(evs), 1, f"Family {sec} missing anticipation on slot 14")
            self.assertAlmostEqual(evs[0].start_s, expected_antic_t, places=3)
            self.assertTrue(evs[0].is_anticipation, f"Family {sec} must flag anticipation")

        cut_t = bar21.slot_time_s(6)
        for sec in ("bass_low", "brass_lead", "brass_harm", "strings_low"):
            evs = realize_bar_events(bar21, sec)
            sounding_before = [e for e in evs if not e.is_cut and e.start_s < cut_t]
            self.assertTrue(sounding_before, f"{sec} should have an attack before the cut")
            for e in sounding_before:
                self.assertLessEqual(
                    e.end_s,
                    cut_t - 0.015,
                    f"{sec} leaked past hard cut {cut_t}: end_s={e.end_s}",
                )
            cuts = [e for e in evs if e.is_cut and abs(e.start_s - cut_t) < 0.005]
            self.assertEqual(len(cuts), 1, f"{sec} missing explicit cut rest marker")

    def test_ballad_arpeggio_and_dci_triplet_pickup_pass_formal_kernel(self) -> None:
        """Full 3-part slice passes check_score() and backward-compatible legacy aliases."""
        bar_ballad = make_ballad_arpeggio_bar(bar_index=12, start_s=0.0, end_s=1.60)
        bar_pickup = make_dci_pickup_bar(bar_index=18, start_s=10.52, end_s=12.16, feel="triplet_12")
        bar_fanfare = make_fanfare_syncopated_bar(
            bar_index=19,
            start_s=12.16,
            end_s=14.04,
            kick_slots=(0, 14),
            backbeat_slots=(8,),
            hit_slots=(0, 8),
            syncopation_slots=(4,),
            anticipation_slots=(14,),
            cut_slots=(),
        )
        plan = EnsembleRhythmPlan(
            track_id="m1_v2_kernel_check",
            bars=(bar_ballad, bar_pickup, bar_fanfare),
        )

        pickup_drums = realize_bar_events(bar_pickup, "drums")
        self.assertEqual(len(pickup_drums), 12)
        dt = pickup_drums[1].start_s - pickup_drums[0].start_s
        self.assertAlmostEqual(dt, (12.16 - 10.52) / 12.0, places=2)

        antic_t = bar_fanfare.slot_time_s(14)
        chords = [
            ChordContext(0.0, 1.60, 12, 1.0, "Ebm", 3, (3, 6, 10)),
            ChordContext(10.52, antic_t - 0.01, 19, 1.0, "Ebm", 3, (3, 6, 10)),
            ChordContext(antic_t - 0.01, 14.10, 19, 4.5, "Bb7", 10, (10, 2, 5, 8), is_dominant=True),
        ]
        vocals = [VocalEvent(0.20, 1.40, 12, 1.5, midi_pitch=70, confidence=1.0)]

        def harp_voicing(bar_idx: int, _is_antic: bool, _t: float):
            if bar_idx == 12:
                return [
                    ("harp_1", "keys", 51, "bass_root"),
                    ("harp_1", "keys", 58, "chord_tone"),
                    ("harp_1", "keys", 66, "chord_tone"),
                    ("harp_1", "keys", 75, "chord_tone"),
                ]
            return []

        def brass_voicing(bar_idx: int, is_antic: bool, _t: float):
            if bar_idx != 19:
                return []
            if is_antic:
                return [
                    ("brass_tbn1", "trombone", 53, "chord_tone"),
                    ("brass_tpt2", "trumpet", 62, "chord_tone"),
                    ("brass_tpt1", "trumpet", 65, "chord_tone"),
                ]
            return [
                ("brass_tbn1", "trombone", 58, "chord_tone"),
                ("brass_tpt2", "trumpet", 66, "chord_tone"),
                ("brass_tpt1", "trumpet", 70, "chord_tone"),
            ]

        def bass_voicing(bar_idx: int, is_antic: bool, _t: float):
            if bar_idx != 19:
                return []
            return [("bass_1", "bass", 34 if is_antic else 39, "bass_root")]

        notes: list[ScoreNote] = []
        rests: list[ScoreRest] = []

        for sec, resolver, players in (
            ("guitar_keys", harp_voicing, [("harp_1", "keys")]),
            (
                "brass_lead",
                brass_voicing,
                [("brass_tbn1", "trombone"), ("brass_tpt2", "trumpet"), ("brass_tpt1", "trumpet")],
            ),
            ("bass_low", bass_voicing, [("bass_1", "bass")]),
        ):
            sn, sr = realize_section_to_score_events(
                plan.realize_section(sec),
                voicing_resolver=resolver,
                section_players=players,
                arpeggio_pattern="up_down",
            )
            notes.extend(sn)
            rests.extend(sr)

        harp_ballad_notes = [n for n in notes if n.player_id == "harp_1" and n.bar == 12]
        self.assertEqual(len(harp_ballad_notes), 8)
        self.assertGreater(len({n.midi_pitch for n in harp_ballad_notes}), 2)

        antic_bass = [n for n in notes if n.player_id == "bass_1" and abs(n.start_s - antic_t) < 0.005]
        self.assertEqual(len(antic_bass), 1)
        self.assertEqual(antic_bass[0].midi_pitch, 34)

        score = ScoreIR(
            track_id="m1_v2_kernel_check",
            profile="vocal_support",
            duration_s=14.10,
            chords=chords,
            vocals=vocals,
            notes=notes,
            rests=rests,
        )
        res = check_score(score)
        self.assertTrue(res.passed, f"Kernel rejected rhythm_grid ScoreIR: {res.witnesses}")

    def test_non_uniform_beat_times_rubato_interpolation_and_roundtrip(self) -> None:
        grid = make_ballad_arpeggio_bar(
            bar_index=0,
            start_s=0.0,
            end_s=2.40,
            beat_times_s=(0.0, 0.50, 1.00, 1.60),
        )
        self.assertAlmostEqual(grid.slot_time_s(14), 2.00, places=3)
        reloaded = BarRhythmGrid.from_dict(grid.to_dict())
        self.assertEqual(reloaded, grid)

    def test_grid_from_real_ear_v2_dramaturgy_map_if_present(self) -> None:
        dm_path = Path(__file__).resolve().parents[1] / "out" / "magic_in_you" / "dramaturgy_map.json"
        if not dm_path.is_file():
            self.skipTest("dramaturgy_map.json not generated locally")
        data = json.loads(dm_path.read_text(encoding="utf-8"))
        bars = data["bars"]
        self.assertGreater(len(bars), 25)

        g0 = grid_from_ear_bar(bars[0], profile="vocal_support")
        self.assertEqual(g0.rule_for("drums").lock_mode, "tacet")
        self.assertEqual(g0.rule_for("guitar_keys").lock_mode, "arpeggio_pulse")
        self.assertEqual(validate_anti_casio_clone(g0, vocal_active=bool(bars[0]["vocal_active"])), [])

        g20 = grid_from_ear_bar(bars[20], profile="fanfare_unison")
        self.assertIsNotNone(g20.rule_for("brass_lead"))
        self.assertEqual(validate_anti_casio_clone(g20, vocal_active=bool(bars[20]["vocal_active"])), [])

    def test_fail_closed_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            BarRhythmGrid(bar_index=0, start_s=0.0, end_s=2.0, hit_slots=(16,))
        with self.assertRaises(ValueError):
            BarRhythmGrid(
                bar_index=0,
                start_s=0.0,
                end_s=2.0,
                subdivision_feel="triplet_12",
                hit_slots=(12,),
            )
        with self.assertRaises(ValueError):
            BarRhythmGrid(bar_index=0, start_s=2.0, end_s=1.0)
        with self.assertRaises(ValueError):
            BarRhythmGrid(bar_index=0, start_s=math.nan, end_s=2.0)
        with self.assertRaises(ValueError):
            BarRhythmGrid(bar_index=0, start_s=0.0, end_s=2.0, micro_timing_ms={0: 90.0})
        with self.assertRaises(ValueError):
            SectionRhythmRule("brass_lead", "unknown_mode")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EnsembleRhythmPlan(
                track_id="overlap",
                bars=(
                    BarRhythmGrid(bar_index=0, start_s=0.0, end_s=2.0),
                    BarRhythmGrid(bar_index=1, start_s=1.5, end_s=3.5),
                ),
            )


if __name__ == "__main__":
    unittest.main()
