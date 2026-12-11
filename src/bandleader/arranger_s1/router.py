"""Day-1 Rule Baseline Arranger and `<2 ms` CPU ONNX Causal 1D-TCN Arranger (`arranger_s1`).

Runtime hygiene:
  - Pure `numpy` + `onnxruntime` CPUExecutionProvider (ZERO PyTorch in production runtime).
  - Both routers emit the exact same `EnsembleIntent` + 8-family `BarRhythmGrid` validated
    against `validate_anti_casio_clone()` (0 violations allowed).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from bandleader.arranger_s1.feature_mask import (
    CausalFeatureBuffer,
    decode_joint_ensemble_intent,
)
from bandleader.arranger_s1.schema import (
    FAMILY_ROLES,
    VALID_CC11_ARCS,
    VALID_INTERACTIONS,
    BarEarContext,
    EnsembleIntent,
    ProfileName,
    SelfBandState,
)
from bandleader.music_kernel.rhythm_grid import ORCHESTRA_FAMILIES, OrchestraFamily

DEFAULT_TCN_MODEL_DIR = (
    Path(__file__).resolve().parents[3] / "out" / "models" / "arranger_tcn_v4"
)

# Exact logit slice layout produced by the single shared 1D-TCN forward pass (48 logits total):
#   drums(6) + bass_low(5) + guitar_keys(5) + brass_lead(5) + brass_harm(5)
#   + strings_high(5) + strings_low(4) + woodwinds_sax(5) = 40 family logits
#   + interaction(4) + cc11_arc(4) = 48 total logits.
HEAD_SLICES: dict[str, tuple[int, int]] = {}
_offset = 0
for _fam in ORCHESTRA_FAMILIES:
    _n = len(FAMILY_ROLES[_fam])
    HEAD_SLICES[_fam] = (_offset, _offset + _n)
    _offset += _n
HEAD_SLICES["interaction"] = (_offset, _offset + len(VALID_INTERACTIONS))
_offset += len(VALID_INTERACTIONS)
HEAD_SLICES["cc11"] = (_offset, _offset + len(VALID_CC11_ARCS))
TOTAL_LOGITS = _offset + len(VALID_CC11_ARCS)


def split_flat_logits(
    flat: np.ndarray,
) -> tuple[dict[OrchestraFamily, np.ndarray], np.ndarray, np.ndarray]:
    arr = np.asarray(flat, dtype=np.float32).reshape(-1)
    if arr.shape[0] != TOTAL_LOGITS:
        raise ValueError(f"Expected {TOTAL_LOGITS} flat logits, got {arr.shape[0]}")
    fam_logits: dict[OrchestraFamily, np.ndarray] = {}
    for fam in ORCHESTRA_FAMILIES:
        s0, s1 = HEAD_SLICES[fam]
        fam_logits[fam] = arr[s0:s1]
    i0, i1 = HEAD_SLICES["interaction"]
    c0, c1 = HEAD_SLICES["cc11"]
    return fam_logits, arr[i0:i1], arr[c0:c1]


def expert_arranger_logits(
    ctx: BarEarContext,
    self_state: SelfBandState,
    profile: ProfileName = "vocal_support",
) -> tuple[dict[OrchestraFamily, np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic orchestral-arranger scoring prior (used by RuleBaselineArranger)."""
    f_logits: dict[OrchestraFamily, np.ndarray] = {
        fam: np.full(len(FAMILY_ROLES[fam]), -1.5, dtype=np.float32)
        for fam in ORCHESTRA_FAMILIES
    }
    for fam in ORCHESTRA_FAMILIES:
        f_logits[fam][0] = 0.2  # Clean baseline preference for resting unless musically earned.

    has_drums = bool(ctx.kick_slots or ctx.snare_slots or ctx.tom_or_cym_slots)
    has_bass = ctx.bass_rms_db > -50.0
    has_guitar = ctx.guitar_rms_db > -34.0
    loud_brass = ctx.brass_band_rms_db > -23.0
    mid_brass = ctx.brass_band_rms_db > -34.0
    quiet_ballad = not has_bass and ctx.brass_band_rms_db < -26.0
    is_turnaround = ctx.is_cadence_bar or ctx.phrase_pos_8 == 8

    # 1. Drums
    if quiet_ballad and not has_drums:
        f_logits["drums"][0] = 4.0  # tacet
    elif profile == "solo_feature" or (len(ctx.tom_or_cym_slots) >= 5 and not ctx.vocal_active):
        f_logits["drums"][4] = 3.6  # dci_battery_feature
    elif is_turnaround and not self_state.self_fill_active and has_drums:
        f_logits["drums"][5] = 3.2  # fill_turnaround
    elif loud_brass and not ctx.vocal_active:
        f_logits["drums"][3] = 3.5  # fanfare_hits
    elif ctx.vocal_active and (len(ctx.kick_slots) + len(ctx.snare_slots) >= 4):
        f_logits["drums"][2] = 3.3  # tight_16th_groove
    elif has_drums or has_bass:
        f_logits["drums"][1] = 3.0  # halftime_pocket
    else:
        f_logits["drums"][0] = 3.5

    # 2. Bass Low (Contrabass + Tuba)
    if not has_bass and quiet_ballad:
        f_logits["bass_low"][0] = 3.8
    elif loud_brass and not ctx.vocal_active and (ctx.anticipation_slot is not None or len(ctx.kick_slots) >= 2):
        f_logits["bass_low"][4] = 3.4  # brass_unison_riff
    elif len(ctx.chord_change_slots) >= 2 and ctx.bpm < 138.0:
        f_logits["bass_low"][3] = 3.1  # walking_line
    elif ctx.kick_slots:
        f_logits["bass_low"][2] = 3.3  # kick_lock_stacc
    else:
        f_logits["bass_low"][1] = 2.6  # sub_pedal

    # 3. Guitar / Keys / Harp
    if quiet_ballad:
        f_logits["guitar_keys"][1] = 3.7  # arpeggio_pulse (living harp/piano 8ths!)
    elif has_guitar and loud_brass:
        f_logits["guitar_keys"][3] = 3.6  # drive_chops (electric guitar chorus drive!)
    elif has_guitar or (ctx.vocal_active and has_bass):
        f_logits["guitar_keys"][2] = 3.2  # offbeat_comp
    elif mid_brass and not loud_brass:
        f_logits["guitar_keys"][4] = 2.2  # swell_pad
    else:
        f_logits["guitar_keys"][0] = 2.8

    # 4. Brass Lead (Trumpets)
    if quiet_ballad or (ctx.vocal_active and not loud_brass):
        f_logits["brass_lead"][0] = 3.8  # rest while vocal sings softly
    elif ctx.cut_slots:
        f_logits["brass_lead"][4] = 3.7  # fall_cut into hard cut
    elif loud_brass and not ctx.vocal_active:
        f_logits["brass_lead"][3] = 3.8  # melody_shout (FOREGROUND fanfare/chorus)
    elif ctx.vocal_active and loud_brass and len(ctx.vocal_breath_slots) >= 3:
        f_logits["brass_lead"][2] = 3.1  # call_answer_stab in vocal breaths
    elif mid_brass:
        f_logits["brass_lead"][1] = 2.9  # staccato_hit

    # 5. Brass Harm (French Horns + Trombones)
    if ctx.cut_slots and mid_brass:
        f_logits["brass_harm"][4] = 3.5  # hard_cut
    elif loud_brass:
        f_logits["brass_harm"][2] = 3.4  # punch_shell (short horns + trombones!)
    elif quiet_ballad or profile == "ballad_chorale":
        f_logits["brass_harm"][1] = 2.8  # warm_swell
    elif has_bass and mid_brass and not ctx.vocal_active:
        f_logits["brass_harm"][3] = 2.7  # bass_counter
    else:
        f_logits["brass_harm"][0] = 2.8

    # 6. Strings High (Violins I/II + Violas)
    if loud_brass and not ctx.vocal_active and profile == "fanfare_unison":
        f_logits["strings_high"][0] = 3.6  # tacet in sharp DCI brass fanfare (zero mud!)
    elif profile == "shout_tutti" or (loud_brass and ctx.vocal_active):
        f_logits["strings_high"][2] = 3.4  # spiccato_ostinato (adds motion without sustain mud!)
    elif quiet_ballad:
        f_logits["strings_high"][1] = 3.5  # legato_bed
    elif ctx.vocal_active and len(ctx.vocal_breath_slots) >= 4 and not has_guitar:
        f_logits["strings_high"][3] = 2.9  # counter_melody
    else:
        f_logits["strings_high"][0] = 2.5

    # 7. Strings Low (Cellos + Arco/Spiccato Basses)
    if loud_brass and profile != "ballad_chorale":
        f_logits["strings_low"][2] = 3.1  # spiccato_drive
    elif quiet_ballad and ctx.phrase_pos_4 >= 3:
        f_logits["strings_low"][1] = 2.7  # legato_pedal
    elif ctx.anticipation_slot is not None and has_bass:
        f_logits["strings_low"][3] = 2.8  # rhythmic_unison
    else:
        f_logits["strings_low"][0] = 3.0

    # 8. Woodwinds / Sax (Flute, Clarinet, Alto/Tenor Sax)
    if ctx.vocal_active and len(ctx.vocal_breath_slots) >= 3 and not loud_brass:
        f_logits["woodwinds_sax"][1] = 3.5  # vocal_counter_fill (flute/clarinet in vocal breaths!)
    elif not ctx.vocal_active and mid_brass and not loud_brass and profile != "fanfare_unison":
        f_logits["woodwinds_sax"][4] = 3.2  # lead_solo (sax solo!)
    elif has_guitar and has_bass and not quiet_ballad:
        f_logits["woodwinds_sax"][2] = 2.9  # staccato_riff
    elif quiet_ballad and ctx.phrase_pos_8 >= 5:
        f_logits["woodwinds_sax"][3] = 2.4  # section_blend
    else:
        f_logits["woodwinds_sax"][0] = 3.2

    # Global interaction & CC11 arc heads
    int_logits = np.array([-0.5, -0.5, -0.5, 0.5], dtype=np.float32)
    if ctx.cut_slots:
        int_logits[2] = 3.5  # rest_on_brass_cut
    elif loud_brass and (ctx.anticipation_slot is not None or len(ctx.kick_slots) >= 2):
        int_logits[0] = 3.4  # unison_hit_lock
    elif is_turnaround or (ctx.vocal_active and len(ctx.vocal_breath_slots) >= 4):
        int_logits[1] = 2.8  # fill_brass_gap
    else:
        int_logits[3] = 3.0  # support_pocket

    cc_logits = np.array([0.0, 0.5, 0.0, -1.0], dtype=np.float32)
    if ctx.cut_slots:
        cc_logits[3] = 4.0  # cut
    elif ctx.vocal_contour == "rising" or ctx.phrase_pos_4 == 4:
        cc_logits[0] = 3.0  # swell_in
    elif ctx.vocal_active and not loud_brass:
        cc_logits[2] = 2.6  # pull_back
    else:
        cc_logits[1] = 2.8  # hold

    return f_logits, int_logits, cc_logits


class RuleBaselineArranger:
    """Zero-dependency deterministic 8-family arranger (`<0.2 ms`/bar CPU)."""

    def __init__(self) -> None:
        self.self_state = SelfBandState()

    def reset(self) -> None:
        self.self_state = SelfBandState()

    def step(
        self,
        ctx: BarEarContext,
        profile: ProfileName = "vocal_support",
    ) -> EnsembleIntent:
        t0 = time.perf_counter()
        fam_logits, int_logits, cc_logits = expert_arranger_logits(
            ctx, self.self_state, profile=profile
        )
        intent = decode_joint_ensemble_intent(
            ctx,
            self.self_state,
            fam_logits,
            int_logits,
            cc_logits,
            profile=profile,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.self_state = self.self_state.advance(intent.family_roles, ctx.duration_s)
        return intent

    def arrange_track(
        self,
        contexts: Sequence[BarEarContext],
        profile: ProfileName = "vocal_support",
    ) -> list[EnsembleIntent]:
        self.reset()
        return [self.step(c, profile=profile) for c in contexts]


class CausalTCNArranger:
    """Production CPU-only ONNX Causal 1D-TCN Arranger (`<2 MB`, `<2 ms` CPU, zero PyTorch)."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_TCN_MODEL_DIR,
        intra_op_threads: int = 2,
    ) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        onnx_path = self.model_dir / "arranger_tcn_v4.onnx"
        cal_path = self.model_dir / "calibration.json"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing Causal 1D-TCN ONNX model: {onnx_path}")
        if not cal_path.is_file():
            raise FileNotFoundError(f"Missing calibration metadata: {cal_path}")

        self.calibration: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
        self.temperatures: dict[str, float] = {
            k: float(v) for k, v in self.calibration.get("temperatures", {}).items()
        }
        self.tau_legal_mass = float(self.calibration.get("tau_legal_mass", 0.16))
        self.tau_post_conf = float(self.calibration.get("tau_post_conf", 0.24))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self.buffer = CausalFeatureBuffer(
            window_bars=int(self.calibration.get("window_bars", 12))
        )
        self.self_state = SelfBandState()

    def reset(self) -> None:
        self.buffer.reset()
        self.self_state = SelfBandState()

    def step(
        self,
        ctx: BarEarContext,
        profile: ProfileName = "vocal_support",
    ) -> EnsembleIntent:
        t0 = time.perf_counter()
        win = self.buffer.push(ctx, self.self_state)  # (W, 40) float32
        # 1D-TCN expects (batch=1, channels=40, time=W)
        x = np.transpose(win, (1, 0))[None, :, :].astype(np.float32)
        raw_out = self._session.run(None, {self._input_name: x})[0]
        fam_logits, int_logits, cc_logits = split_flat_logits(raw_out[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        intent = decode_joint_ensemble_intent(
            ctx,
            self.self_state,
            fam_logits,
            int_logits,
            cc_logits,
            profile=profile,
            temperatures=self.temperatures,
            tau_legal_mass=self.tau_legal_mass,
            tau_post_conf=self.tau_post_conf,
            inference_ms=elapsed_ms,
        )
        self.self_state = self.self_state.advance(intent.family_roles, ctx.duration_s)
        return intent

    def arrange_track(
        self,
        contexts: Sequence[BarEarContext],
        profile: ProfileName = "vocal_support",
    ) -> list[EnsembleIntent]:
        self.reset()
        return [self.step(c, profile=profile) for c in contexts]


def arrange_bars(
    contexts: Sequence[BarEarContext],
    *,
    profile: ProfileName = "vocal_support",
    prefer_tcn: bool = True,
    model_dir: Path = DEFAULT_TCN_MODEL_DIR,
) -> list[EnsembleIntent]:
    """Convenience entry point for the SINE Orchestrator (uses Causal 1D-TCN when present)."""
    if prefer_tcn and (Path(model_dir) / "arranger_tcn_v4.onnx").is_file():
        arranger: CausalTCNArranger | RuleBaselineArranger = CausalTCNArranger(model_dir=model_dir)
    else:
        arranger = RuleBaselineArranger()
    return arranger.arrange_track(contexts, profile=profile)
