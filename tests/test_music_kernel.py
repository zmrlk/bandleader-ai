"""Unit and formal witness tests for Music Theory Kernel (v0.1).

Verifies all mandatory fixtures from Councils #2 & #3:
  1. PASS fixture with explicit licensed `dominant_b9` tension.
  2. FAIL fixture: out-of-range instrument pitch.
  3. FAIL fixture: joint multi-instrument (`L_ensemble`) Berklee Low-Interval Limit violation
     (bass + keys crossing LIL even though each voice alone is valid!).
  4. FAIL fixture: sustained vocal semitone collision without valid license.
  5. FAIL fixture: `SustainPrevious` held across a chord change becomes illegal (proving ONLY
     `Rest` is unconditionally legal: `Rest in Legal`).
  6. FAIL fixture: wind breath budget violation & excessive sample pitch-shift (>2st).
"""

from __future__ import annotations

import unittest

from bandleader.music_kernel.checker import check_score, is_rest_unconditionally_legal, load_rules
from bandleader.music_kernel.schema import ChordContext, ScoreIR, ScoreNote, ScoreRest, VocalEvent


class TestMusicKernel(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = load_rules()

    def test_pass_with_licensed_dominant_b9_and_clean_voicing(self) -> None:
        # F7 dominant chord (root F=5, chord F-A-C-Eb = 5,9,0,3) with licensed Gb (b9, pc=6) on trumpet!
        score = ScoreIR(
            track_id="fixture_pass_b9",
            profile="vocal_support",
            duration_s=4.0,
            chords=[ChordContext(0.0, 4.0, 1, 1.0, "F7(b9)", 5, (5, 9, 0, 3), (7,), is_dominant=True)],
            vocals=[VocalEvent(0.5, 2.0, 1, 2.0, 69)],  # A4
            notes=[
                ScoreNote("bass_1", "bass", 0.0, 3.5, 1, 1.0, 41, 95, role="bass_root"),  # F2
                ScoreNote("trombone_1", "trombone", 0.0, 3.0, 1, 1.0, 57, 85, role="chord_tone"),  # A3
                ScoreNote("horn_1", "horn", 0.0, 3.0, 1, 1.0, 63, 82, role="chord_tone"),  # Eb4
                ScoreNote("trumpet_1", "trumpet", 0.0, 2.5, 1, 1.0, 78, 88, role="allowed_tension", license_token="dominant_b9"),  # Gb5
            ],
        )
        res = check_score(score, self.rules)
        self.assertTrue(res.passed, msg=f"Unexpected witnesses: {res.witnesses}")
        self.assertEqual(res.octave_convention, "scientific_C4_60")

    def test_fail_witness_out_of_range_and_excessive_transpose(self) -> None:
        score = ScoreIR(
            track_id="fixture_fail_range",
            profile="fanfare_unison",
            duration_s=2.0,
            chords=[ChordContext(0.0, 2.0, 1, 1.0, "Bb", 10, (10, 2, 5))],
            notes=[
                ScoreNote("trumpet_1", "trumpet", 0.0, 1.0, 1, 1.0, 94, 100, sample_transpose_st=5.0),
            ],
        )
        res = check_score(score, self.rules)
        self.assertFalse(res.passed)
        ids = {w.rule_id for w in res.witnesses}
        self.assertIn("S2_INSTRUMENT_RANGE", ids)
        self.assertIn("S4_SAMPLE_TRANSPOSE", ids)

    def test_fail_witness_joint_ensemble_low_interval_limit(self) -> None:
        # Bass plays Bb1 (34) + Keys plays D2 (38) = major 3rd (4st) below limit 55 -> L_ensemble catches it!
        score = ScoreIR(
            track_id="fixture_fail_joint_lil",
            profile="shout_tutti",
            duration_s=2.0,
            chords=[ChordContext(0.0, 2.0, 1, 1.0, "Bb", 10, (10, 2, 5))],
            notes=[
                ScoreNote("bass_1", "bass", 0.0, 1.5, 1, 1.0, 34, 95, role="bass_root"),
                ScoreNote("keys_lh", "keys", 0.0, 1.5, 1, 1.0, 38, 85, role="chord_tone"),
            ],
        )
        res = check_score(score, self.rules)
        self.assertFalse(res.passed)
        lil = [w for w in res.witnesses if w.rule_id == "P2_LOW_INTERVAL_LIMIT"]
        self.assertEqual(len(lil), 1)
        self.assertEqual(lil[0].players, ("bass_1", "keys_lh"))
        self.assertEqual(lil[0].pitches, (34, 38))

    def test_fail_witness_sustained_vocal_semitone_collision(self) -> None:
        # Vocal holds D5 (74) on Bbmaj7; Trumpet 2 holds Eb5 (75) -> unlicensed 1st clash!
        score = ScoreIR(
            track_id="fixture_fail_vocal_clash",
            profile="vocal_support",
            duration_s=2.0,
            chords=[ChordContext(0.0, 2.0, 1, 1.0, "Bbmaj7", 10, (10, 2, 5, 9), (0, 3))],
            vocals=[VocalEvent(0.0, 1.8, 1, 1.0, 74)],
            notes=[
                ScoreNote("trumpet_2", "trumpet", 0.0, 1.5, 1, 1.0, 75, 85, role="allowed_tension"),
            ],
        )
        res = check_score(score, self.rules)
        self.assertFalse(res.passed)
        vc = [w for w in res.witnesses if w.rule_id == "P3_VOCAL_COLLISION"]
        self.assertEqual(len(vc), 1)
        self.assertEqual(vc[0].pitches, (75, 74))

    def test_rest_is_unconditionally_legal_while_sustain_previous_fails_chord_change(self) -> None:
        # Empty-mask invariant from Council #3: Rest is always legal; holding previous note across chord change is NOT!
        rest = ScoreRest("horn_1", "horn", 0.0, 4.0, 1, 1.0)
        self.assertTrue(is_rest_unconditionally_legal(rest, 4.0, self.rules))

        # Note starts legal on Bbmaj7 (D4=62) then sustains blindly into Ebm7 (Eb-Gb-Bb-Db) -> MUST FAIL!
        score = ScoreIR(
            track_id="fixture_sustain_prev_fail",
            profile="ballad_chorale",
            duration_s=4.0,
            chords=[
                ChordContext(0.0, 2.0, 1, 1.0, "Bbmaj7", 10, (10, 2, 5, 9)),
                ChordContext(2.0, 4.0, 2, 1.0, "Ebm7", 3, (3, 6, 10, 1)),
            ],
            notes=[
                ScoreNote("horn_1", "horn", 0.0, 3.8, 1, 1.0, 62, 78, role="chord_tone"),
            ],
        )
        res = check_score(score, self.rules)
        self.assertFalse(res.passed)
        self.assertIn("P1_ROLE_OR_LICENSE", {w.rule_id for w in res.witnesses})

    def test_fail_witness_wind_breath_budget(self) -> None:
        score = ScoreIR(
            track_id="fixture_fail_breath",
            profile="fanfare_unison",
            duration_s=10.0,
            chords=[ChordContext(0.0, 10.0, 1, 1.0, "Bb", 10, (10, 2, 5))],
            notes=[
                ScoreNote("trumpet_1", "trumpet", 0.0, 4.5, 1, 1.0, 70, 90),
                ScoreNote("trumpet_1", "trumpet", 4.55, 9.0, 3, 1.0, 74, 90),  # only 0.05s gap -> 9.0s > 7.5s max!
            ],
        )
        res = check_score(score, self.rules)
        self.assertFalse(res.passed)
        self.assertIn("P4_BREATH_BUDGET", {w.rule_id for w in res.witnesses})


if __name__ == "__main__":
    unittest.main()
