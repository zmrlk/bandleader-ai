"""Data contract tests including fail-closed negative tests on untrusted LLM output."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from bandleader.schema import ArrangementPatch, DirectedLeadSheet, ExpressionCurve, ValidationError

SONG_PATH = Path(__file__).resolve().parent / "fixtures" / "demo_lead_sheet.json"


class TestSchemaValidation(unittest.TestCase):
    def test_valid_demo_song_loads(self) -> None:
        raw = json.loads(SONG_PATH.read_text(encoding="utf-8"))
        sheet = DirectedLeadSheet.from_dict(raw)
        self.assertEqual(sheet.total_bars, 16)
        self.assertEqual(sheet.time_signature, (4, 4))
        self.assertEqual(sheet.bars[7].window_mode, "fermata_hold")

    def test_rejects_unknown_field_from_llm(self) -> None:
        bad = {
            "style": "jazz_swing",
            "hallucinated_field": "malicious",
            "directives": [],
        }
        with self.assertRaises(ValidationError):
            ArrangementPatch.from_dict(bad, max_bars=16)

    def test_rejects_invalid_instrument_and_bpm(self) -> None:
        bad_bpm = {"bpm_override": 999.0, "directives": []}
        with self.assertRaises(ValidationError):
            ArrangementPatch.from_dict(bad_bpm, max_bars=16)

        bad_inst = {
            "directives": [
                {"start_bar": 1, "active_instruments": ["theremin"]}
            ]
        }
        with self.assertRaises(ValidationError):
            ArrangementPatch.from_dict(bad_inst, max_bars=16)

    def test_rejects_empty_patch(self) -> None:
        with self.assertRaises(ValidationError):
            ArrangementPatch.from_dict({"directives": [], "summary": "nic"}, max_bars=16)

    def test_rejects_bar_overflow_in_lead_sheet(self) -> None:
        raw = json.loads(SONG_PATH.read_text(encoding="utf-8"))
        raw["bars"][0]["chords"][0]["duration_beats"] = 5.0
        with self.assertRaises(ValidationError):
            DirectedLeadSheet.from_dict(raw)

    def test_expression_curve_requires_explicit_time_domain(self) -> None:
        curve = ExpressionCurve(cc_number=11, domain="musical", points=((0.0, 50), (1.0, 90)))
        self.assertEqual(curve.domain, "musical")
        with self.assertRaises(ValidationError):
            ExpressionCurve(cc_number=11, domain="unknown_domain", points=((0.0, 50),))


if __name__ == "__main__":
    unittest.main()
