"""Unit tests for 3-stage Phrase Composer & Multi-Stage Orchestration Layer."""

from __future__ import annotations

import unittest

from bandleader.music_kernel.phrase_composer import (
    DrumStroke,
    DynamicArc,
    VoicePart,
    compose_and_orchestrate_ensemble,
    realize_drum_phrase,
    rolled_harp_chord,
)
from bandleader.music_kernel.schema import ChordContext, ScoreNote, VocalEvent


class TestPhraseComposer(unittest.TestCase):
    def test_dynamic_arc_primes_and_interpolates_cc1_cc11(self) -> None:
        arc = DynamicArc(breakpoints=((1.0, 20, 40), (2.0, 100, 120)))
        events = arc.compile_cc(step_s=0.1, prime_lead_s=0.04)
        cc1 = [(ev.time_s, ev.value) for ev in events if ev.cc == 1]
        cc11 = [(ev.time_s, ev.value) for ev in events if ev.cc == 11]
        self.assertAlmostEqual(cc1[0][0], 0.96, places=3)
        self.assertEqual(cc1[0][1], 20)
        self.assertEqual(cc1[-1][1], 100)
        self.assertEqual(cc11[-1][1], 120)
        self.assertGreaterEqual(len(cc1), 10)

    def test_realize_drum_phrase_handles_flam_diddle_and_rest(self) -> None:
        strokes = [
            DrumStroke(time_s=1.000, voice="marching_rim", velocity=0.9, gesture="flam", hand="R", flam_voice="marching_snare", flam_lead_s=0.024),
            DrumStroke(time_s=1.200, voice="marching_snare", velocity=0.0, gesture="rest", hand="L"),
            DrumStroke(time_s=1.500, voice="marching_snare", velocity=0.8, gesture="diddle", hand="R", diddle_gap_s=0.060),
        ]
        hits = realize_drum_phrase(strokes)
        # 2 hits from flam + 0 from rest + 2 from diddle = 4 hits
        self.assertEqual(len(hits), 4)
        self.assertAlmostEqual(hits[0].time_s, 0.976, places=3)
        self.assertEqual(hits[0].voice, "marching_snare")
        self.assertAlmostEqual(hits[1].time_s, 1.000, places=3)
        self.assertEqual(hits[1].voice, "marching_rim")
        self.assertAlmostEqual(hits[2].time_s, 1.500, places=3)
        self.assertAlmostEqual(hits[3].time_s, 1.560, places=3)

    def test_rolled_harp_chord_arpeggiates_upwards(self) -> None:
        notes = rolled_harp_chord(
            player_id="harp_1",
            pitches=(51, 58, 63, 66),
            start_s=2.0,
            end_s=3.5,
            bar=1,
            beat=1.0,
            roll_step_s=0.030,
        )
        self.assertEqual(len(notes), 4)
        self.assertEqual([n.midi_pitch for n in notes], [51, 58, 63, 66])
        self.assertAlmostEqual(notes[0].start_s, 2.000, places=3)
        self.assertAlmostEqual(notes[3].start_s, 2.090, places=3)
        for n in notes:
            self.assertEqual(n.instrument, "keys")

    def test_compose_and_orchestrate_fails_closed_on_vocal_semitone_clash(self) -> None:
        chord = ChordContext(
            start_s=0.0,
            end_s=4.0,
            bar=1,
            beat=1.0,
            symbol="Ebm",
            root_pc=3,
            chord_pcs=(3, 6, 10),
        )
        vocal = VocalEvent(start_s=0.5, end_s=2.0, bar=1, beat=2.0, midi_pitch=58, confidence=0.95)
        bad_part = VoicePart(
            part_id="horn_test",
            instrument="horn",
            preset_key="berlin_horns",
            probe_note=58,
            mix_gain=1.0,
            notes=[
                ScoreNote(
                    player_id="horn_1",
                    instrument="horn",
                    start_s=0.6,
                    end_s=1.8,
                    bar=1,
                    beat=2.0,
                    midi_pitch=59,  # B3 semitone clash against Bb3 (58)
                    velocity=70,
                    role="chord_tone",
                )
            ],
        )
        with self.assertRaises(ValueError) as ctx:
            compose_and_orchestrate_ensemble(
                track_id="unit_test_clash",
                profile="vocal_support",
                duration_s=4.0,
                chords=[chord],
                vocals=[vocal],
                parts=[bad_part],
                drum_strokes=[],
            )
        self.assertIn("P3_VOCAL_COLLISION", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
