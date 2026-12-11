"""CPU-only System 1 Music Decision Router powered by quantized ModernBERT ONNX INT8.

Produces fail-closed bar-by-bar `BarDecision` plans for `rudiment_engine.py` directly
from a drumless `DramaturgyMap` using only `onnxruntime` (MIT), `tokenizers` (Apache-2.0),
and `numpy` (BSD). Zero PyTorch or GPU dependencies at inference time.

Architecture (four-head readout + deterministic continuity guard):
  - Head 0..7   : Musical mode (`ALLOWED_MODES` + explicit `ABSTAIN`)
  - Head 8..10  : Tactical micro-action (`hold_pocket`, `fill_or_build`, `stop_or_hit`)
  - Head 11..14 : Ensemble interaction (`unison_hit_lock`, `fill_brass_gap`,
                  `rest_on_brass_cut`, `support_pocket`)
  - Head 15..16 : Auxiliary safety probabilities (`VOCAL_YIELD`, `EMERGENCY_STOP`)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap, check_forbidden_imports
from bandleader.drum_director.rudiment_engine import (
    ALLOWED_FILLS,
    ALLOWED_MODES,
    BarDecision,
    validate_decisions,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = REPO_ROOT / "out" / "models" / "music_router_v3"

ROLE_LABELS: tuple[str, ...] = ALLOWED_MODES + ("ABSTAIN",)
ACTION_LABELS: tuple[str, ...] = ("hold_pocket", "fill_or_build", "stop_or_hit")
INTERACTION_LABELS: tuple[str, ...] = (
    "unison_hit_lock",
    "fill_brass_gap",
    "rest_on_brass_cut",
    "support_pocket",
)
AUX_LABELS: tuple[str, ...] = ("VOCAL_YIELD", "EMERGENCY_STOP")
EXPECTED_OUTPUT_DIM = len(ROLE_LABELS) + len(ACTION_LABELS) + len(INTERACTION_LABELS) + len(AUX_LABELS)

VALID_STYLES: frozenset[str] = frozenset(
    {"marching", "ballad", "swing", "funk", "rock", "folk", "bigband"}
)


@dataclass(frozen=True)
class RouterBarTrace:
    """Per-bar diagnostic readout including Hit-Lock and Call-and-Response telemetry."""

    bar_index: int
    raw_role: str
    chosen_mode: str
    role_confidence: float
    abstain_prob: float
    action: str
    interaction: str
    interaction_confidence: float
    vocal_yield_prob: float
    emergency_stop_prob: float
    latency_ms: float
    guard_reason: str


@dataclass(frozen=True)
class RouterRunResult:
    """Validated bar decisions plus full latency and per-bar diagnostic trace."""

    decisions: list[BarDecision]
    traces: list[RouterBarTrace]
    style: str
    model_path: str
    shortcuts_0ms: int
    inferred_bars: int
    p50_ms: float
    p95_ms: float
    total_inference_s: float

    def to_metadata(self) -> dict[str, Any]:
        return {
            "backend": "music_router_modernbert_onnx_int8",
            "style": self.style,
            "model_path": self.model_path,
            "shortcuts_0ms": self.shortcuts_0ms,
            "inferred_bars": self.inferred_bars,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "total_inference_s": self.total_inference_s,
            "interaction_summary": _count_interactions(self.traces),
            "traces": [asdict(t) for t in self.traces],
        }


def _count_interactions(traces: list[RouterBarTrace]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tr in traces:
        counts[tr.interaction] = counts.get(tr.interaction, 0) + 1
    return counts


def _level_from_db(db: float, absent: float = -50.0) -> str:
    if db <= absent:
        return "abs"
    if db <= -29.0:
        return "low"
    if db <= -23.0:
        return "mid"
    if db <= -17.5:
        return "hi"
    return "pk"


def _cent_bucket(hz: float) -> str:
    if hz < 1350.0:
        return "dark"
    if hz < 2100.0:
        return "mid"
    if hz < 2900.0:
        return "bright"
    return "piercing"


def _delta_bucket(delta_db: float) -> str:
    if delta_db >= 10.0:
        return "surge"
    if delta_db >= 2.2:
        return "up"
    if delta_db <= -10.0:
        return "drop"
    if delta_db <= -2.2:
        return "dn"
    return "eq"


def _tier_from_db(db: float) -> str:
    if db <= -34.0:
        return "pp"
    if db <= -26.0:
        return "p"
    if db <= -21.0:
        return "mp"
    if db <= -17.5:
        return "mf"
    if db <= -14.5:
        return "f"
    return "ff"


def serialize_bar_for_router(
    bar: BarDramaturgy,
    *,
    duration_s: float,
    style: str,
    next_section_change: bool,
) -> str:
    """Serialize one drumless `BarDramaturgy` into the compact <=60-token router format."""
    if style not in VALID_STYLES:
        raise ValueError(f"Unsupported router style '{style}'. Valid: {sorted(VALID_STYLES)}")
    mid_s = 0.5 * (float(bar.start_s) + float(bar.end_s))
    pct = 100.0 * mid_s / max(1.0, float(duration_s))
    voc_act = float(bar.vocal_active_ratio)
    voc_b = "no" if voc_act < 0.18 else ("lo" if voc_act < 0.45 else ("md" if voc_act < 0.72 else "ld"))
    br_b = "op" if len(bar.vocal_breath_slots) >= 6 else "tg"
    brass_hit = float(bar.brass_hit_strength)
    hit_b = "hi" if brass_hit >= 0.80 else ("md" if brass_hit >= 0.45 else "lo")
    n_hits = len(bar.ensemble_hit_slots)
    nh_b = "0" if n_hits == 0 else ("1" if n_hits <= 2 else ("3" if n_hits <= 4 else "5"))
    stop_str = float(bar.stop_strength)
    sil_beats = float(bar.silence_window_beats)
    stop_cand = bool(bar.stop_candidate) or bool(bar.is_drop_or_stop)
    st_b = "hd" if (stop_str >= 0.60 or sil_beats >= 1.2) else ("sf" if (stop_cand or sil_beats >= 0.6) else "no")
    return (
        f"S:{style} P:{int(round(pct))} ph:{int(bar.phrase_pos_4)}/{int(bar.phrase_pos_8)} "
        f"nx:{int(next_section_change)} "
        f"B:{_level_from_db(float(bar.bass_rms_db))}/{_delta_bucket(float(bar.delta4_bass_db))} "
        f"V:{voc_b}/{br_b} "
        f"O:{_level_from_db(float(bar.ensemble_rms_db), -45.0)}/{_cent_bucket(float(bar.spectral_centroid_hz))}/"
        f"{_delta_bucket(float(bar.delta4_ensemble_db))} "
        f"E:{_tier_from_db(float(bar.backing_rms_db))}/{str(bar.energy_trend_4bar)[:2]} "
        f"H:{hit_b}/{nh_b} ST:{st_b} IM:{int(bool(bar.is_impact_entry))}"
    )


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - float(np.max(x))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class ContinuityGuardFSM:
    """Deterministic fail-closed hysteresis guard preventing bar-to-bar mode flicker."""

    def __init__(
        self,
        *,
        min_dwell_bars: int = 4,
        switch_prob: float = 0.50,
        emergency_prob: float = 0.78,
        abstain_threshold: float = 0.50,
        initial_mode: str = "tacet",
    ) -> None:
        if initial_mode not in ALLOWED_MODES:
            raise ValueError(f"Invalid initial_mode '{initial_mode}'.")
        self.min_dwell_bars = int(min_dwell_bars)
        self.switch_prob = float(switch_prob)
        self.emergency_prob = float(emergency_prob)
        self.abstain_threshold = float(abstain_threshold)
        self.current_mode = initial_mode
        self.dwell_bars = 0

    def step(
        self,
        role_probs: dict[str, float],
        *,
        emergency_stop_prob: float = 0.0,
    ) -> tuple[str, str]:
        if not role_probs:
            raise ValueError("Empty role_probs passed to ContinuityGuardFSM.")
        for key, val in role_probs.items():
            if key not in ROLE_LABELS:
                raise ValueError(f"Unknown role '{key}' outside whitelist.")
            if not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"Invalid probability {val!r} for role '{key}'.")

        abstain_p = float(role_probs.get("ABSTAIN", 0.0))
        if abstain_p >= self.abstain_threshold:
            self.dwell_bars += 1
            return self.current_mode, "hold_abstain"

        candidates = {k: v for k, v in role_probs.items() if k != "ABSTAIN"}
        best_mode = max(candidates, key=lambda k: candidates[k])
        best_p = float(candidates[best_mode])

        if best_mode == self.current_mode:
            self.dwell_bars += 1
            return self.current_mode, "stay"

        is_emergency = (
            (best_mode in ("tacet", "shimmer_outro") and best_p >= self.emergency_prob)
            or (self.current_mode == "tacet" and best_p >= 0.65)
            or (emergency_stop_prob >= 0.70 and best_p >= 0.55)
        )
        if is_emergency or (self.dwell_bars >= self.min_dwell_bars and best_p >= self.switch_prob):
            self.current_mode = best_mode
            self.dwell_bars = 1
            return self.current_mode, "switch_emergency" if is_emergency else "switch_dwell"

        self.dwell_bars += 1
        return self.current_mode, "hold_hysteresis"


def _select_fill(
    mode: str,
    action: str,
    interaction: str,
    vocal_yield_prob: float,
    *,
    next_section_change: bool = False,
) -> str:
    """Map tactical action and interaction head to a legal `ALLOWED_FILLS` token."""
    if mode in ("tacet", "shimmer_outro"):
        return "cymbal_swell" if (mode == "tacet" and next_section_change and action == "stop_or_hit") else "none"
    if vocal_yield_prob >= 0.65:
        return "none"
    if interaction == "rest_on_brass_cut":
        return "none"
    if interaction == "fill_brass_gap":
        if mode in ("dci_battery_feature", "epic_finale"):
            return "quad_cascade"
        return "tom_fill_2beat"
    if action == "fill_or_build":
        if mode in ("dci_battery_feature", "epic_finale"):
            return "snare_roll_cresc"
        if mode == "stadium_chorus":
            return "tom_fill_2beat"
        return "pickup_1beat"
    return "none"


def _compute_intensity(bar: BarDramaturgy, mode: str, interaction: str) -> float:
    """Continuous intensity in [0.0, 1.0] without binary on/off gating."""
    if mode == "tacet":
        return 0.0
    if mode == "shimmer_outro":
        return 0.25
    norm = (float(bar.backing_rms_db) + 36.0) / 24.0
    base = max(0.28, min(0.96, norm))
    if mode in ("stadium_chorus", "epic_finale"):
        base = min(1.0, base + 0.08)
    elif mode == "cinematic_halftime":
        base = max(0.32, min(0.88, base))
    if interaction == "rest_on_brass_cut":
        base = max(0.22, base - 0.12)
    return round(float(max(0.0, min(1.0, base))), 3)


class OnnxMusicRouter:
    """CPU-only ONNX Runtime wrapper for the calibrated ModernBERT music decision router."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        *,
        intra_op_threads: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.onnx_path = self.model_dir / "music_router_v3_int8.onnx"
        self.cal_path = self.model_dir / "calibration.json"
        self.tok_path = self.model_dir / "tokenizer.json"

        for required in (self.onnx_path, self.cal_path, self.tok_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing required ONNX router asset: {required}")

        cal = json.loads(self.cal_path.read_text(encoding="utf-8"))
        self.t_role = float(cal["T_role"])
        self.t_action = float(cal["T_action"])
        self.t_interaction = float(cal["T_interaction"])
        self.max_len = int(cal.get("max_len", 64))
        if self.t_role <= 0 or self.t_action <= 0 or self.t_interaction <= 0:
            raise ValueError("Calibration temperatures must be strictly positive.")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(self.tok_path))
        self.tokenizer.enable_truncation(max_length=self.max_len)
        self.tokenizer.enable_padding(length=self.max_len, pad_id=self._resolve_pad_id())

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _resolve_pad_id(self) -> int:
        for token in ("[PAD]", "<pad>"):
            tid = self.tokenizer.token_to_id(token)
            if tid is not None:
                return int(tid)
        return 0

    def infer_text(self, text: str) -> dict[str, Any]:
        """Run one CPU-only ONNX forward pass and return calibrated probabilities."""
        t0 = time.perf_counter()
        encoded = self.tokenizer.encode(text)
        input_ids = np.asarray([encoded.ids], dtype=np.int64)
        attention_mask = np.asarray([encoded.attention_mask], dtype=np.int64)
        logits = self.session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0][0]
        if logits.shape[0] != EXPECTED_OUTPUT_DIM:
            raise ValueError(
                f"ONNX output dimension mismatch: got {logits.shape[0]}, expected {EXPECTED_OUTPUT_DIM}."
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        p_role = _softmax(logits[:8] / self.t_role)
        p_action = _softmax(logits[8:11] / self.t_action)
        p_inter = _softmax(logits[11:15] / self.t_interaction)
        p_aux = _sigmoid(logits[15:17])

        return {
            "role_probs": {ROLE_LABELS[i]: float(p_role[i]) for i in range(8)},
            "raw_role": ROLE_LABELS[int(np.argmax(p_role))],
            "role_confidence": float(np.max(p_role)),
            "action_probs": {ACTION_LABELS[i]: float(p_action[i]) for i in range(3)},
            "action": ACTION_LABELS[int(np.argmax(p_action))],
            "interaction_probs": {INTERACTION_LABELS[i]: float(p_inter[i]) for i in range(4)},
            "interaction": INTERACTION_LABELS[int(np.argmax(p_inter))],
            "interaction_confidence": float(np.max(p_inter)),
            "vocal_yield_prob": float(p_aux[0]),
            "emergency_stop_prob": float(p_aux[1]),
            "latency_ms": elapsed_ms,
        }

    def route_track(
        self,
        dmap: DramaturgyMap,
        *,
        style: str = "marching",
        min_dwell_bars: int = 4,
    ) -> RouterRunResult:
        """Route an entire drumless `DramaturgyMap` into validated `BarDecision` objects."""
        if not dmap.drums_excluded:
            raise ValueError("Refusing to route: DramaturgyMap does not guarantee drums_excluded=True.")
        if style not in VALID_STYLES:
            raise ValueError(f"Unsupported router style '{style}'. Valid: {sorted(VALID_STYLES)}")
        forbidden = check_forbidden_imports()
        if forbidden:
            raise RuntimeError(f"Forbidden modules loaded in router path: {forbidden}")

        fsm = ContinuityGuardFSM(min_dwell_bars=min_dwell_bars)
        decisions: list[BarDecision] = []
        traces: list[RouterBarTrace] = []
        latencies_ms: list[float] = []
        shortcuts = 0
        dur = float(dmap.duration_s)

        for idx, bar in enumerate(dmap.bars):
            mid_s = 0.5 * (float(bar.start_s) + float(bar.end_s))
            pct = 100.0 * mid_s / max(1.0, dur)
            bass_db = float(bar.bass_rms_db)
            nxt = dmap.bars[idx + 1] if idx + 1 < len(dmap.bars) else None
            next_sec_change = nxt is not None and int(nxt.section_id) != int(bar.section_id)

            # Mask 1 acoustic hard short-circuit for bassless opening chorale and outro tail.
            if bass_db <= -55.0 and pct < 22.0:
                shortcuts += 1
                rp = {r: (1.0 if r == "tacet" else 0.0) for r in ROLE_LABELS}
                chosen, reason = fsm.step(rp, emergency_stop_prob=0.9 if float(bar.stop_strength) >= 0.6 else 0.0)
                act = "stop_or_hit" if float(bar.stop_strength) >= 0.7 else "hold_pocket"
                inter = "rest_on_brass_cut" if float(bar.stop_strength) >= 0.6 else "support_pocket"
                fill = _select_fill(
                    chosen,
                    act,
                    inter,
                    vocal_yield_prob=0.0,
                    next_section_change=next_sec_change,
                )
                decisions.append(
                    BarDecision(
                        bar_index=idx,
                        mode=chosen,
                        intensity=_compute_intensity(bar, chosen, inter),
                        fill_end=fill,
                        accent_lock=False,
                        stop_bar=bool(float(bar.stop_strength) >= 0.65),
                        source="router_onnx_v3",
                        confidence=1.0,
                        reason=f"mask1_0ms|inter={inter}|act={act}",
                    )
                )
                traces.append(
                    RouterBarTrace(
                        bar_index=idx,
                        raw_role="tacet",
                        chosen_mode=chosen,
                        role_confidence=1.0,
                        abstain_prob=0.0,
                        action=act,
                        interaction=inter,
                        interaction_confidence=1.0,
                        vocal_yield_prob=0.0,
                        emergency_stop_prob=0.9 if float(bar.stop_strength) >= 0.6 else 0.0,
                        latency_ms=0.0,
                        guard_reason=reason,
                    )
                )
                continue

            if bass_db <= -55.0 and pct > 80.0:
                shortcuts += 1
                rp = {r: (1.0 if r == "shimmer_outro" else 0.0) for r in ROLE_LABELS}
                chosen, reason = fsm.step(rp, emergency_stop_prob=0.9)
                decisions.append(
                    BarDecision(
                        bar_index=idx,
                        mode=chosen,
                        intensity=_compute_intensity(bar, chosen, "rest_on_brass_cut"),
                        fill_end="none",
                        accent_lock=False,
                        stop_bar=bool(float(bar.stop_strength) >= 0.65),
                        source="router_onnx_v3",
                        confidence=1.0,
                        reason="mask1_0ms|inter=rest_on_brass_cut|act=hold_pocket",
                    )
                )
                traces.append(
                    RouterBarTrace(
                        bar_index=idx,
                        raw_role="shimmer_outro",
                        chosen_mode=chosen,
                        role_confidence=1.0,
                        abstain_prob=0.0,
                        action="hold_pocket",
                        interaction="rest_on_brass_cut",
                        interaction_confidence=1.0,
                        vocal_yield_prob=0.0,
                        emergency_stop_prob=0.9,
                        latency_ms=0.0,
                        guard_reason=reason,
                    )
                )
                continue

            text = serialize_bar_for_router(
                bar,
                duration_s=dur,
                style=style,
                next_section_change=next_sec_change,
            )
            out = self.infer_text(text)
            latencies_ms.append(round(out["latency_ms"], 2))

            chosen, reason = fsm.step(
                out["role_probs"],
                emergency_stop_prob=out["emergency_stop_prob"],
            )
            action = out["action"]
            interaction = out["interaction"]
            voc_yield_p = out["vocal_yield_prob"]
            em_stop_p = out["emergency_stop_prob"]

            if action == "fill_or_build" and voc_yield_p >= 0.65:
                action = "hold_pocket"
            fill = _select_fill(
                chosen,
                action,
                interaction,
                voc_yield_p,
                next_section_change=next_sec_change,
            )
            if fill not in ALLOWED_FILLS:
                fill = "none"

            stop_bar = bool(
                action == "stop_or_hit"
                or interaction == "rest_on_brass_cut"
                or em_stop_p >= 0.60
            )
            accent_lock = bool(interaction in ("unison_hit_lock", "fill_brass_gap"))
            decisions.append(
                BarDecision(
                    bar_index=idx,
                    mode=chosen,
                    intensity=_compute_intensity(bar, chosen, interaction),
                    fill_end=fill,
                    accent_lock=accent_lock,
                    stop_bar=stop_bar,
                    source="router_onnx_v3",
                    confidence=round(float(out["role_confidence"]), 4),
                    reason=f"{reason}|inter={interaction}|act={action}",
                )
            )
            traces.append(
                RouterBarTrace(
                    bar_index=idx,
                    raw_role=out["raw_role"],
                    chosen_mode=chosen,
                    role_confidence=round(float(out["role_confidence"]), 4),
                    abstain_prob=round(float(out["role_probs"]["ABSTAIN"]), 4),
                    action=action,
                    interaction=interaction,
                    interaction_confidence=round(float(out["interaction_confidence"]), 4),
                    vocal_yield_prob=round(float(voc_yield_p), 4),
                    emergency_stop_prob=round(float(em_stop_p), 4),
                    latency_ms=round(float(out["latency_ms"]), 2),
                    guard_reason=reason,
                )
            )

        validated = validate_decisions(dmap, decisions)
        sorted_lats = sorted(latencies_ms) if latencies_ms else [0.0]
        return RouterRunResult(
            decisions=validated,
            traces=traces,
            style=style,
            model_path=str(self.onnx_path),
            shortcuts_0ms=shortcuts,
            inferred_bars=len(latencies_ms),
            p50_ms=sorted_lats[len(sorted_lats) // 2],
            p95_ms=sorted_lats[min(len(sorted_lats) - 1, int(len(sorted_lats) * 0.95))],
            total_inference_s=round(sum(latencies_ms) / 1000.0, 2),
        )
