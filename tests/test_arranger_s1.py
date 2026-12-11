"""Unit, negative (fail-closed), ABSTAIN, self-bleed, and zero-PyTorch ONNX tests for `arranger_s1`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from bandleader.arranger_s1 import (
    DEFAULT_TCN_MODEL_DIR,
    FAMILY_ROLE_SPECS,
    FAMILY_ROLES,
    ORCHESTRA_FAMILIES,
    BarEarContext,
    CausalTCNArranger,
    RuleBaselineArranger,
    SelfBandState,
    arrange_bars,
    compute_family_logit_masks,
    decode_joint_ensemble_intent,
)
from bandleader.music_kernel.rhythm_grid import validate_anti_casio_clone


class TestArrangerS1(unittest.TestCase):
    def test_bar_ear_context_26_field_contract_and_fail_closed_guards(self) -> None:
        raw = {
            "bar_index": 4,
            "start_s": 6.4,
            "end_s": 8.0,
            "bpm": 146.0,
            "key_root": 3,
            "key_mode": "minor",
            "modulation_flag": False,
            "phrase_pos_4": 1,
            "phrase_pos_8": 5,
            "is_cadence_bar": False,
            "chord_symbol": "Ebm",
            "root_pc": 3,
            "chord_pcs": [3, 6, 10],
            "chord_change_slots": [0],
            "anticipation_slot": 14,
            "cut_slots": [],
            "vocal_active_ratio": 0.62,
            "vocal_breath_slots": [10, 12, 14],
            "vocal_contour": "rising",
            "guitar_rms_db": -22.9,
            "bass_rms_db": -19.5,
            "brass_band_rms_db": -21.0,
            "harmonic_flux": 1.15,
            "kick_slots": [0, 8, 14],
            "snare_slots": [4, 12],
            "tom_or_cym_slots": [14],
        }
        ctx = BarEarContext.from_dict(raw)
        self.assertTrue(ctx.vocal_active)
        self.assertEqual(ctx.anticipation_slot, 14)

        with self.assertRaises(ValueError):
            BarEarContext(bar_index=-1, start_s=0.0, end_s=2.0)
        with self.assertRaises(ValueError):
            BarEarContext(bar_index=0, start_s=0.0, end_s=2.0, guitar_rms_db=math.nan)
        with self.assertRaises(ValueError):
            BarEarContext(bar_index=0, start_s=2.0, end_s=1.5)
        with self.assertRaises(ValueError):
            BarEarContext(bar_index=0, start_s=0.0, end_s=2.0, kick_slots=(16,))
        with self.assertRaises(ValueError):
            BarEarContext(bar_index=0, start_s=0.0, end_s=2.0, vocal_contour="screaming")  # type: ignore[arg-type]

    def test_empty_mask_invariant_vocal_protection_and_wind_breath_budget(self) -> None:
        ctx = BarEarContext(
            bar_index=3,
            start_s=4.5,
            end_s=6.5,
            vocal_active_ratio=0.75,
            vocal_breath_slots=(),
            vocal_contour="held",
        )
        tired_state = SelfBandState(
            wind_continuous_s={"brass_lead": 5.8, "brass_harm": 5.9, "woodwinds_sax": 6.0},
            self_fill_active=True,
        )
        masks = compute_family_logit_masks(ctx, tired_state, profile="ballad_chorale")

        for fam in ORCHESTRA_FAMILIES:
            # Empty-mask impossibility invariant: index 0 (`tacet` / Rest) is ALWAYS 0.0!
            self.assertEqual(float(masks[fam][0]), 0.0, f"{fam} tacet must never be masked")

        # Vocal active -> FOREGROUND (`melody_shout`, `lead_solo`) and breathless COUNTER_LINE masked
        tpt_roles = FAMILY_ROLES["brass_lead"]
        self.assertLess(masks["brass_lead"][tpt_roles.index("melody_shout")], -1e6)
        self.assertLess(masks["brass_lead"][tpt_roles.index("call_answer_stab")], -1e6)

        # Wind breath budget -> continuous wind `warm_swell` masked after 5.9s + 2.0s > 6.2s
        horn_roles = FAMILY_ROLES["brass_harm"]
        self.assertLess(masks["brass_harm"][horn_roles.index("warm_swell")], -1e6)

        # Self-fill active + ballad_chorale -> both `fill_turnaround` and `dci_battery_feature` masked
        drum_roles = FAMILY_ROLES["drums"]
        self.assertLess(masks["drums"][drum_roles.index("fill_turnaround")], -1e6)
        self.assertLess(masks["drums"][drum_roles.index("dci_battery_feature")], -1e6)

    def test_pre_mask_legal_mass_abstain_and_nan_safety(self) -> None:
        """When pre-mask probability mass sits on an illegal option, family must ABSTAIN to tacet."""
        ctx = BarEarContext(
            bar_index=1,
            start_s=0.0,
            end_s=2.0,
            vocal_active_ratio=0.80,
            vocal_breath_slots=(12, 14),
            vocal_contour="held",
            bass_rms_db=-22.0,
            brass_band_rms_db=-20.0,
        )
        fam_logits = {
            fam: np.zeros(len(FAMILY_ROLES[fam]), dtype=np.float32) for fam in ORCHESTRA_FAMILIES
        }
        # Put overwhelming pre-mask mass (+14.0) on `melody_shout` (illegal while vocal sings!)
        tpt_idx = FAMILY_ROLES["brass_lead"].index("melody_shout")
        fam_logits["brass_lead"] = np.full(len(FAMILY_ROLES["brass_lead"]), -3.0, dtype=np.float32)
        fam_logits["brass_lead"][tpt_idx] = 14.0

        # Inject NaN into woodwinds_sax to verify fail-closed per-family fallback without crashing clock
        fam_logits["woodwinds_sax"][1] = np.nan

        intent = decode_joint_ensemble_intent(
            ctx,
            SelfBandState(),
            fam_logits,
            np.array([0.0, 0.0, 0.0, 2.0], dtype=np.float32),
            np.array([0.0, 2.0, 0.0, 0.0], dtype=np.float32),
        )
        self.assertIn("brass_lead", intent.abstained_families)
        self.assertEqual(intent.family_roles["brass_lead"], "tacet")
        self.assertLess(intent.legal_mass_pre_mask["brass_lead"], 0.01)

        self.assertIn("woodwinds_sax", intent.abstained_families)
        self.assertEqual(intent.family_roles["woodwinds_sax"], "tacet")
        self.assertEqual(validate_anti_casio_clone(intent.rhythm_grid, vocal_active=True), [])

    def test_self_bleed_never_triggers_fill_cascade_gate_k4(self) -> None:
        """Gate K4: self-fill bleed on stemless mic must never trigger back-to-back fill_turnaround."""
        turnaround_ctx = BarEarContext(
            bar_index=7,
            start_s=12.0,
            end_s=13.8,
            phrase_pos_4=4,
            phrase_pos_8=8,
            is_cadence_bar=True,
            bass_rms_db=-21.0,
            brass_band_rms_db=-22.0,
            kick_slots=(0, 8),
            snare_slots=(4, 12),
            tom_or_cym_slots=(12, 13, 14, 15),
            is_mix_stemless=True,
        )
        bleed_echo_ctx = BarEarContext(
            bar_index=8,
            start_s=13.8,
            end_s=15.6,
            phrase_pos_4=1,
            phrase_pos_8=1,
            is_cadence_bar=False,
            bass_rms_db=-20.0,
            brass_band_rms_db=-19.0,
            kick_slots=(0, 8),
            snare_slots=(4, 12),
            tom_or_cym_slots=(0, 2, 12, 14),  # simulated echo of our own fill
            is_mix_stemless=True,
        )
        baseline = RuleBaselineArranger()
        out7 = baseline.step(turnaround_ctx)
        out8 = baseline.step(bleed_echo_ctx)
        self.assertEqual(out7.family_roles["drums"], "fill_turnaround")
        self.assertNotEqual(out8.family_roles["drums"], "fill_turnaround")

        if (DEFAULT_TCN_MODEL_DIR / "arranger_tcn_v4.onnx").is_file():
            tcn = CausalTCNArranger()
            t7 = tcn.step(turnaround_ctx)
            t8 = tcn.step(bleed_echo_ctx)
            self.assertFalse(
                t7.family_roles["drums"] == "fill_turnaround"
                and t8.family_roles["drums"] == "fill_turnaround"
            )

    def test_live_tcn_onnx_zero_pytorch_latency_if_model_present(self) -> None:
        onnx_file = DEFAULT_TCN_MODEL_DIR / "arranger_tcn_v4.onnx"
        if not onnx_file.is_file():
            self.skipTest("Optional local TCN ONNX model not installed")
        self.assertLess(onnx_file.stat().st_size, 2 * 1024 * 1024, "Model must be < 2 MB")

        # Subprocess runtime isolation: verify zero `torch` and zero forbidden modules!
        code = (
            "import sys; "
            "from bandleader.arranger_s1 import BarEarContext, CausalTCNArranger; "
            "r = CausalTCNArranger(); "
            "out = r.step(BarEarContext(bar_index=0, start_s=0.0, end_s=1.8)); "
            "bad = [m for m in ('torch', 'soxr', 'pedalboard', 'fluidsynth', 'basic_pitch', 'librosa') if m in sys.modules]; "
            "assert not bad, f'Forbidden runtime modules: {bad}'; "
            "assert len(out.family_roles) == 8"
        )
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": src_dir},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess isolation failed: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
