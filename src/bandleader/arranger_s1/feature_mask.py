"""Causal numerical feature buffer, Formal float32 Logit Masking, and Joint L_ensemble Decoder.

Implements all Council #3 safety requirements:
  1. Strictly causal rolling EMA normalization (zero whole-song percentiles, zero future leak).
  2. Explicit `SelfBandState[t-1]` input features + anti-self-bleed fill cascade suppression.
  3. Float32 additive `-1e9` logit masking with `tacet` (index 0) unconditionally legal (`Rest in Legal`).
  4. Pre-mask probability mass `ABSTAIN` (`legal_mass_pre_mask < tau_legal`), avoiding the single-option
     post-mask `p = 1.0` confidence illusion.
  5. Sequential joint ensemble decoding (`L_ensemble != L_1 x ... x L_8`) enforcing all 5
     `ANTI_CASIO_CLONE` orchestral layering invariants (`AC1..AC5`) by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from bandleader.arranger_s1.schema import (
    FAMILY_ROLE_SPECS,
    MAX_CONTINUOUS_WIND_S,
    VALID_CC11_ARCS,
    VALID_INTERACTIONS,
    WIND_FAMILIES,
    BarEarContext,
    CC11ArcTarget,
    EnsembleIntent,
    EnsembleInteraction,
    ProfileName,
    RoleSpec,
    SelfBandState,
    get_role_spec,
)
from bandleader.music_kernel.rhythm_grid import (
     MAX_IDENTICAL_PITCHED_POCKETS,
    MAX_SUSTAIN_FAMILIES,
    ORCHESTRA_FAMILIES,
    SUSTAIN_ARTICULATIONS,
    BarRhythmGrid,
    FunctionalLayer,
    OrchestraFamily,
    SectionRhythmRule,
    SubdivisionFeel,
    validate_anti_casio_clone,
)

FEATURE_DIM = 40
WINDOW_BARS = 12
MASK_NEG_INF = -1.0e9

# Priority order in which an orchestral arranger allocates roles per bar.
DECODE_PRIORITY: tuple[OrchestraFamily, ...] = (
    "drums",
    "bass_low",
    "brass_lead",
    "woodwinds_sax",
    "guitar_keys",
    "strings_high",
    "brass_harm",
    "strings_low",
)


def _softmax_f32(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64) / max(1e-3, float(temperature))
    arr = arr - np.max(arr)
    ex = np.exp(np.clip(arr, -80.0, 80.0))
    denom = float(np.sum(ex))
    if not np.isfinite(denom) or denom <= 0.0:
        out = np.zeros_like(arr, dtype=np.float32)
        out[0] = 1.0
        return out
    return (ex / denom).astype(np.float32)


def _norm_db(db: float) -> float:
    return float(np.clip((db + 68.0) / 56.0, 0.0, 1.0))


@dataclass
class CausalFeatureBuffer:
    """Strictly causal rolling window of continuous bar features (shape `(W, 40)` float32)."""

    window_bars: int = WINDOW_BARS
    ema_alpha: float = 0.25
    _ema_mean: np.ndarray = field(
        default_factory=lambda: np.array([-42.0, -45.0, -36.0, 0.35], dtype=np.float64)
    )
    _ema_var: np.ndarray = field(
        default_factory=lambda: np.array([100.0, 100.0, 100.0, 0.16], dtype=np.float64)
    )
    _raw_energy_hist: list[np.ndarray] = field(default_factory=list)
    _window: list[np.ndarray] = field(default_factory=list)

    def reset(self) -> None:
        self._ema_mean = np.array([-42.0, -45.0, -36.0, 0.35], dtype=np.float64)
        self._ema_var = np.array([100.0, 100.0, 100.0, 0.16], dtype=np.float64)
        self._raw_energy_hist.clear()
        self._window.clear()

    def push(self, ctx: BarEarContext, self_state: SelfBandState) -> np.ndarray:
        """Append one causal bar observation and return tensor `(window_bars, FEATURE_DIM)`."""
        raw4 = np.array(
            [
                max(-85.0, ctx.bass_rms_db),
                max(-85.0, ctx.guitar_rms_db),
                max(-85.0, ctx.brass_band_rms_db),
                float(np.clip(ctx.harmonic_flux, 0.0, 4.0)),
            ],
            dtype=np.float64,
        )

        # Causal z-score computed against prior EMA before updating with large outliers.
        std = np.sqrt(self._ema_var + 1e-4)
        z4 = np.clip((raw4 - self._ema_mean) / std, -3.5, 3.5)

        diff = raw4 - self._ema_mean
        self._ema_mean = self._ema_mean + self.ema_alpha * diff
        self._ema_var = (1.0 - self.ema_alpha) * (self._ema_var + self.ema_alpha * (diff**2))

        if self._raw_energy_hist:
            d1 = np.clip((raw4[:3] - self._raw_energy_hist[-1][:3]) / 18.0, -1.5, 1.5)
            prev4 = np.mean(np.stack(self._raw_energy_hist[-4:], axis=0)[:, :3], axis=0)
            d4_sum = float(np.clip(np.mean(raw4[:3] - prev4) / 15.0, -1.5, 1.5))
        else:
            d1 = np.zeros(3, dtype=np.float64)
            d4_sum = 0.0
        self._raw_energy_hist.append(raw4)

        bass_n = _norm_db(raw4[0])
        guit_n = _norm_db(raw4[1])
        bras_n = _norm_db(raw4[2])
        flux_n = float(np.clip(raw4[3] / 1.8, 0.0, 1.5))

        bal_gb = float(np.clip((raw4[1] - raw4[2]) / 24.0, -1.5, 1.5))
        bal_bb = float(np.clip((raw4[0] - raw4[2]) / 24.0, -1.5, 1.5))
        bal_gba = float(np.clip((raw4[1] - raw4[0]) / 24.0, -1.5, 1.5))

        kick_d = min(1.5, len(ctx.kick_slots) / 6.0)
        snare_d = min(1.5, len(ctx.snare_slots) / 4.0)
        tom_d = min(1.5, len(ctx.tom_or_cym_slots) / 6.0)
        has_half_bb = 1.0 if (8 in ctx.snare_slots and 4 not in ctx.snare_slots) else 0.0
        has_antic = 1.0 if ctx.anticipation_slot is not None else 0.0
        has_cut = 1.0 if len(ctx.cut_slots) > 0 else 0.0

        bpm_n = float(np.clip((ctx.bpm - 60.0) / 110.0, 0.0, 1.5))
        p4_end = 1.0 if ctx.phrase_pos_4 == 4 else 0.0
        p8_end = 1.0 if ctx.phrase_pos_8 == 8 else 0.0
        cadence = 1.0 if ctx.is_cadence_bar else 0.0
        mod_f = 1.0 if ctx.modulation_flag else 0.0
        chg_d = min(1.0, len(ctx.chord_change_slots) / 4.0)

        vox_r = float(ctx.vocal_active_ratio)
        br_r = len(ctx.vocal_breath_slots) / 16.0
        c_rise = 1.0 if ctx.vocal_contour == "rising" else 0.0
        c_fall = 1.0 if ctx.vocal_contour == "falling" else 0.0
        c_held = 1.0 if ctx.vocal_contour == "held" else 0.0

        pr = self_state.prev_roles
        p_drm = 0.0 if pr.get("drums", "tacet") == "tacet" else 1.0
        p_bas = 0.0 if pr.get("bass_low", "tacet") == "tacet" else 1.0
        p_brs = (
            0.0
            if (pr.get("brass_lead", "tacet") == "tacet" and pr.get("brass_harm", "tacet") == "tacet")
            else 1.0
        )
        p_str = (
            0.0
            if (pr.get("strings_high", "tacet") == "tacet" and pr.get("strings_low", "tacet") == "tacet")
            else 1.0
        )
        p_ww = 0.0 if pr.get("woodwinds_sax", "tacet") == "tacet" else 1.0
        max_wind = max(self_state.wind_continuous_s.values(), default=0.0)
        wind_press = float(np.clip(max_wind / MAX_CONTINUOUS_WIND_S, 0.0, 1.5))
        self_fill = 1.0 if self_state.self_fill_active else 0.0
        stemless = 1.0 if ctx.is_mix_stemless else 0.0

        vec = np.array(
            [
                z4[0],
                z4[1],
                z4[2],
                z4[3],
                bass_n,
                guit_n,
                bras_n,
                flux_n,
                d1[0],
                d1[1],
                d1[2],
                d4_sum,
                bal_gb,
                bal_bb,
                bal_gba,
                kick_d,
                snare_d,
                tom_d,
                has_half_bb,
                has_antic,
                has_cut,
                bpm_n,
                p4_end,
                p8_end,
                cadence,
                mod_f,
                chg_d,
                vox_r,
                br_r,
                c_rise,
                c_fall,
                c_held,
                p_drm,
                p_bas,
                p_brs,
                p_str,
                p_ww,
                wind_press,
                self_fill,
                stemless,
            ],
            dtype=np.float32,
        )
        if vec.shape != (FEATURE_DIM,):
            raise AssertionError(f"Expected feature vector ({FEATURE_DIM},), got {vec.shape}")

        self._window.append(vec)
        if len(self._window) > self.window_bars:
            self._window = self._window[-self.window_bars :]

        # Left-pad causal startup with zeros (never leak future bars).
        pad_len = self.window_bars - len(self._window)
        if pad_len > 0:
            pad = [np.zeros(FEATURE_DIM, dtype=np.float32) for _ in range(pad_len)]
            return np.stack(pad + self._window, axis=0)
        return np.stack(self._window, axis=0)


def compute_family_logit_masks(
    ctx: BarEarContext,
    self_state: SelfBandState,
    profile: ProfileName = "vocal_support",
) -> dict[OrchestraFamily, np.ndarray]:
    """Compute per-family local float32 logit masks (`0.0` legal, `MASK_NEG_INF` illegal).

    Guarantees `mask[0] == 0.0` (`tacet` / `Rest in Legal`) for every family.
    """
    masks: dict[OrchestraFamily, np.ndarray] = {}
    vox_on = ctx.vocal_active
    has_breaths = len(ctx.vocal_breath_slots) >= 2

    for fam in ORCHESTRA_FAMILIES:
        specs = FAMILY_ROLE_SPECS[fam]
        m = np.zeros(len(specs), dtype=np.float32)

        for idx, spec in enumerate(specs):
            if idx == 0:
                continue  # Empty-mask invariant: Rest (`tacet`) is unconditionally legal.

            # 1. Active vocal blocks instrumental FOREGROUND solos.
            if vox_on and spec.layer == "FOREGROUND":
                m[idx] = MASK_NEG_INF

            # 2. Counter-lines require vocal breath openings when vocals lead.
            if vox_on and spec.layer == "COUNTER_LINE" and not has_breaths:
                m[idx] = MASK_NEG_INF

            # 3. Wind breath budget guard (`P4_BREATH_BUDGET` from rules.json).
            if fam in WIND_FAMILIES and spec.is_continuous_wind:
                elapsed = self_state.wind_continuous_s.get(fam, 0.0)
                if elapsed + ctx.duration_s > MAX_CONTINUOUS_WIND_S:
                    m[idx] = MASK_NEG_INF

            # 4. Anti-feedback-loop guard: never chain drum fills on self-fill bleed.
            if fam == "drums" and spec.role == "fill_turnaround" and self_state.self_fill_active:
                m[idx] = MASK_NEG_INF

            # 5. Ballad chorale profile forbids marching DCI battery soloing.
            if profile == "ballad_chorale" and fam == "drums" and spec.role == "dci_battery_feature":
                m[idx] = MASK_NEG_INF

        m[0] = 0.0
        masks[fam] = m
    return masks


def _slots_for_role(
    spec: RoleSpec,
    ctx: BarEarContext,
    feel: SubdivisionFeel,
    pulse_slots: tuple[int, ...],
    kick_slots: tuple[int, ...],
    backbeat_slots: tuple[int, ...],
    hit_slots: tuple[int, ...],
    sync_slots: tuple[int, ...],
    antic_slots: tuple[int, ...],
) -> tuple[int, ...]:
    """Deterministically assign idiomatic sub-bar slots per orchestral role so sections never clone."""
    if spec.role == "tacet":
        return ()

    n_slots = 16 if feel == "straight_16" else 12
    fam = spec.family
    role = spec.role

    if fam == "drums":
        if role == "dci_battery_feature":
            return tuple(range(n_slots))
        if role == "tight_16th_groove":
            return tuple(sorted(set(range(0, n_slots, 2)) | set(kick_slots) | set(backbeat_slots) | set(antic_slots)))
        if role == "fill_turnaround":
            tail = tuple(range(max(0, n_slots - 6), n_slots))
            return tuple(sorted(set(kick_slots[:2]) | set(tail)))
        return tuple(sorted(set(kick_slots) | set(backbeat_slots) | set(hit_slots) | set(antic_slots))) or (0, 8)

    if fam == "bass_low":
        if role == "sub_pedal":
            return (0,)
        if role == "walking_line":
            spb = 4 if feel == "straight_16" else 3
            return tuple(range(0, n_slots, spb))
        if role == "brass_unison_riff":
            return tuple(sorted(set(hit_slots) | set(sync_slots[:2]) | set(antic_slots))) or (0,)
        return tuple(sorted(set(kick_slots) | set(antic_slots))) or (0,)

    if fam == "guitar_keys":
        if role == "arpeggio_pulse":
            return pulse_slots
        if role == "offbeat_comp":
            off = (2, 6, 10, 14) if feel == "straight_16" else (2, 5, 8, 11)
            if ctx.vocal_active and ctx.vocal_breath_slots:
                allowed = [s for s in off if s in ctx.vocal_breath_slots]
                if allowed:
                    return tuple(allowed)
            return off
        if role == "drive_chops":
            return tuple(sorted(set(backbeat_slots) | set(sync_slots[:2]) | set(antic_slots) | {0}))
        return (0,)

    if fam == "brass_lead":
        if role == "staccato_hit":
            return tuple(sorted(set(hit_slots) | set(antic_slots))) or (0,)
        if role == "call_answer_stab":
            breaths = [s for s in ctx.vocal_breath_slots if s >= 6] if ctx.vocal_active else list(sync_slots)
            cand = sorted(set(breaths[:2])) or ([antic_slots[0]] if antic_slots else [12])
            if ctx.vocal_active and ctx.vocal_breath_slots:
                cand = [s for s in cand if s in ctx.vocal_breath_slots]
            return tuple(cand)
        if role == "melody_shout":
            return tuple(sorted(set(hit_slots) | set(backbeat_slots) | set(sync_slots) | set(antic_slots))) or (0, 8)
        if role == "fall_cut":
            first_cut = min(ctx.cut_slots) if ctx.cut_slots else 8
            return tuple(s for s in (hit_slots or (0,)) if s < first_cut) or (0,)

    if fam == "brass_harm":
        if role == "warm_swell":
            return (0,)
        if role == "punch_shell":
            return tuple(sorted(set(hit_slots) | set(backbeat_slots) | set(antic_slots))) or (0, 8)
        if role == "bass_counter":
            return tuple(sorted(set(kick_slots[:3]) | set(antic_slots))) or (0, 8)
        if role == "hard_cut":
            first_cut = min(ctx.cut_slots) if ctx.cut_slots else 6
            return tuple(s for s in (0, 4) if s < first_cut) or (0,)

    if fam == "strings_high":
        if role in ("legato_bed", "soaring_climax"):
            return (0,)
        if role == "spiccato_ostinato":
            return pulse_slots
        if role == "counter_melody":
            if ctx.vocal_active and ctx.vocal_breath_slots:
                return tuple(s for s in ctx.vocal_breath_slots if s % 2 == 0)[:3]
            return (4, 10, 14) if feel == "straight_16" else (3, 9)

    if fam == "strings_low":
        if role == "legato_pedal":
            return (0,)
        if role == "spiccato_drive":
            spb = 4 if feel == "straight_16" else 3
            return tuple(sorted(set(range(0, n_slots, spb)) | set(antic_slots)))
        if role == "rhythmic_unison":
            return tuple(sorted(set(kick_slots[:3]) | set(antic_slots))) or (0,)

    if fam == "woodwinds_sax":
        if role == "vocal_counter_fill":
            if ctx.vocal_active and ctx.vocal_breath_slots:
                return tuple(s for s in ctx.vocal_breath_slots if s >= 4)[:3]
            return (6, 12, 14) if feel == "straight_16" else (5, 10)
        if role == "staccato_riff":
            return tuple(sorted(set(sync_slots) | set(backbeat_slots) | set(antic_slots))) or (4, 12)
        if role == "section_blend":
            return (0,)
        if role == "lead_solo":
            return tuple(sorted(set(hit_slots) | set(sync_slots) | {0, 4, 8, 12}))

    return (0,)


def _dynamic_velocities(ctx: BarEarContext, spec: RoleSpec) -> tuple[int, int, int]:
    """Compute expressive (accent, base, ghost) velocities from real bar energy (kills FLAT_VEL=60!)."""
    peak_db = max(ctx.brass_band_rms_db, ctx.bass_rms_db, ctx.guitar_rms_db)
    energy = float(np.clip((peak_db + 52.0) / 38.0, 0.0, 1.0))
    accent = int(round(62 + energy * 58))
    if spec.layer == "FOREGROUND":
        accent = min(126, accent + 6)
    elif spec.layer == "HARMONIC_BED" and ctx.vocal_active:
        accent = max(48, accent - 14)
    base = max(40, accent - 14)
    ghost = max(30, accent - 28)
    return (min(126, accent), min(118, base), min(104, ghost))


def decode_joint_ensemble_intent(
    ctx: BarEarContext,
    self_state: SelfBandState,
    family_logits: Mapping[OrchestraFamily, np.ndarray],
    interaction_logits: np.ndarray,
    cc11_logits: np.ndarray,
    *,
    profile: ProfileName = "vocal_support",
    temperatures: Mapping[str, float] | None = None,
    tau_legal_mass: float = 0.16,
    tau_post_conf: float = 0.24,
    hysteresis_bonus: float = 0.22,
    inference_ms: float = 0.0,
) -> EnsembleIntent:
    """Jointly decode 8 orchestral families under Formal Logit Masks + Anti-Casio-Clone budgets."""
    temps = temperatures or {}
    local_masks = compute_family_logit_masks(ctx, self_state, profile=profile)

    feel: SubdivisionFeel = "straight_16"
    pulse_slots = (0, 2, 4, 6, 8, 10, 12, 14)
    antic_slots = (ctx.anticipation_slot,) if ctx.anticipation_slot is not None else ()
    cut_slots = ctx.cut_slots
    kick_slots = ctx.kick_slots or ((0, 8) if ctx.bass_rms_db > -48.0 else ())
    backbeat_slots = ctx.snare_slots or ((8,) if ctx.bpm >= 132.0 else (4, 12))
    sync_slots = tuple(s for s in ctx.tom_or_cym_slots if s % 4 != 0 and s not in antic_slots)
    hit_slots = tuple(sorted({s for s in (*ctx.chord_change_slots, *ctx.tom_or_cym_slots) if s % 4 == 0})) or (0,)

    # Hard transient events disable causal hysteresis so cuts/anticipations react in 0 bars.
    hard_event_bar = bool(cut_slots or antic_slots or ctx.is_cadence_bar or ctx.modulation_flag)

    chosen_specs: dict[OrchestraFamily, RoleSpec] = {}
    chosen_slots: dict[OrchestraFamily, tuple[int, ...]] = {}
    legal_masses: dict[OrchestraFamily, float] = {}
    abstained: list[OrchestraFamily] = []

    sustain_count = 0
    fg_count = 0
    counter_count = 0
    active_count = 0
    max_fg = 0 if ctx.vocal_active else 1
    max_active = 8 if profile == "shout_tutti" else 7
    pocket_counts: dict[tuple[str, tuple[int, ...], str], int] = {}

    for fam in DECODE_PRIORITY:
        specs = FAMILY_ROLE_SPECS[fam]
        raw = np.asarray(family_logits[fam], dtype=np.float32).copy()
        if raw.shape != (len(specs),) or not np.all(np.isfinite(raw)):
            # Fail-closed on malformed or NaN logits -> immediate safe Rest (`tacet`).
            chosen_specs[fam] = specs[0]
            chosen_slots[fam] = ()
            legal_masses[fam] = 0.0
            abstained.append(fam)
            continue

        # Apply mild causal continuity bonus ONLY on non-hard-event bars.
        if not hard_event_bar:
            prev_role = self_state.prev_roles.get(fam, "tacet")
            for idx, sp in enumerate(specs):
                if sp.role == prev_role:
                    raw[idx] += hysteresis_bonus

        dyn_mask = local_masks[fam].copy()

        # Apply joint relational L_ensemble constraints (`AC1..AC5`) before choosing this family.
        for idx, sp in enumerate(specs):
            if idx == 0 or dyn_mask[idx] <= MASK_NEG_INF * 0.5:
                continue
            if active_count >= max_active:
                dyn_mask[idx] = MASK_NEG_INF
                continue
            if fam != "drums" and sp.articulation in SUSTAIN_ARTICULATIONS and sustain_count >= MAX_SUSTAIN_FAMILIES:
                dyn_mask[idx] = MASK_NEG_INF
                continue
            if sp.layer == "FOREGROUND" and fg_count >= max_fg:
                dyn_mask[idx] = MASK_NEG_INF
                continue
            if sp.layer == "COUNTER_LINE" and counter_count >= 1:
                dyn_mask[idx] = MASK_NEG_INF
                continue

            cand_slots = _slots_for_role(
                sp,
                ctx,
                feel,
                pulse_slots,
                kick_slots,
                backbeat_slots,
                hit_slots,
                sync_slots,
                antic_slots,
            )
            if sp.layer == "COUNTER_LINE" and ctx.vocal_active and ctx.vocal_breath_slots:
                if not cand_slots or any(s not in ctx.vocal_breath_slots for s in cand_slots):
                    dyn_mask[idx] = MASK_NEG_INF
                    continue
            if fam != "drums":
                sig = (sp.lock_mode, cand_slots, sp.articulation)
                if pocket_counts.get(sig, 0) >= MAX_IDENTICAL_PITCHED_POCKETS:
                    dyn_mask[idx] = MASK_NEG_INF
                    continue

        dyn_mask[0] = 0.0  # Empty-mask impossibility invariant (`Rest in Legal`).

        temp = float(temps.get(fam, 1.0))
        p_pre = _softmax_f32(raw, temperature=temp)
        legal_idx = np.where(dyn_mask > MASK_NEG_INF * 0.5)[0]
        l_mass = float(np.sum(p_pre[legal_idx]))
        legal_masses[fam] = round(l_mass, 4)

        masked_logits = (raw / max(1e-3, temp)) + dyn_mask
        p_post = _softmax_f32(masked_logits, temperature=1.0)
        best_idx = int(np.argmax(p_post))

        # Pre-mask ABSTAIN check (never fooled by single-legal-option post-mask p=1.0).
        if l_mass < tau_legal_mass or (len(legal_idx) >= 2 and float(p_post[best_idx]) < tau_post_conf):
            abstained.append(fam)
            best_idx = 0

        chosen = specs[best_idx]
        c_slots = _slots_for_role(
            chosen,
            ctx,
            feel,
            pulse_slots,
            kick_slots,
            backbeat_slots,
            hit_slots,
            sync_slots,
            antic_slots,
        )
        if chosen.role != "tacet" and not c_slots:
            chosen = specs[0]

        chosen_specs[fam] = chosen
        chosen_slots[fam] = c_slots

        if chosen.role != "tacet":
            active_count += 1
            if fam != "drums" and chosen.articulation in SUSTAIN_ARTICULATIONS:
                sustain_count += 1
            if chosen.layer == "FOREGROUND":
                fg_count += 1
            elif chosen.layer == "COUNTER_LINE":
                counter_count += 1
            if fam != "drums":
                sig = (chosen.lock_mode, c_slots, chosen.articulation)
                pocket_counts[sig] = pocket_counts.get(sig, 0) + 1

    # Decode global interaction & CC11 arc heads (fail-closed fallback on non-finite logits).
    if np.all(np.isfinite(interaction_logits)) and len(interaction_logits) == len(VALID_INTERACTIONS):
        p_int = _softmax_f32(interaction_logits, temperature=float(temps.get("interaction", 1.0)))
        interaction: EnsembleInteraction = VALID_INTERACTIONS[int(np.argmax(p_int))]
    else:
        interaction = "rest_on_brass_cut" if cut_slots else "support_pocket"

    if cut_slots:
        cc11_arc: CC11ArcTarget = "cut"
    elif np.all(np.isfinite(cc11_logits)) and len(cc11_logits) == len(VALID_CC11_ARCS):
        p_cc = _softmax_f32(cc11_logits, temperature=float(temps.get("cc11", 1.0)))
        cc11_arc = VALID_CC11_ARCS[int(np.argmax(p_cc))]
    else:
        cc11_arc = "hold"

    section_rules: dict[str, SectionRhythmRule] = {}
    for fam in ORCHESTRA_FAMILIES:
        sp = chosen_specs[fam]
        acc_v, base_v, ghost_v = _dynamic_velocities(ctx, sp)
        section_rules[fam] = SectionRhythmRule(
            section=fam,
            lock_mode=sp.lock_mode,
            active_slots=chosen_slots[fam],
            gate_ratio=sp.gate_ratio,
            accent_vel=acc_v,
            base_vel=base_v,
            ghost_vel=ghost_v,
            articulation=sp.articulation,
            anticipation_shifts_chord=True,
            functional_layer=sp.layer,
            role_name=sp.role,
        )

    bt = ctx.beat_times_s if len(ctx.beat_times_s) == 4 else ()
    grid = BarRhythmGrid(
        bar_index=ctx.bar_index,
        start_s=ctx.start_s,
        end_s=ctx.end_s,
        beats_per_bar=4,
        subdivision_feel=feel,
        beat_times_s=bt,
        pulse_slots=pulse_slots,
        kick_slots=kick_slots,
        backbeat_slots=backbeat_slots,
        hit_slots=hit_slots,
        syncopation_slots=sync_slots,
        anticipation_slots=antic_slots,
        cut_slots=cut_slots,
        breath_slots=ctx.vocal_breath_slots,
        section_rules=section_rules,
    )

    # Post-decode formal verification: guarantee 0 Anti-Casio-Clone violations.
    violations = validate_anti_casio_clone(
        grid,
        vocal_active=ctx.vocal_active,
        allow_full_tutti=(profile == "shout_tutti"),
    )
    if violations:
        raise RuntimeError(
            f"Internal Formal Mask invariant broken at bar {ctx.bar_index}: {violations}"
        )

    return EnsembleIntent(
        bar_index=ctx.bar_index,
        profile=profile,
        ensemble_interaction=interaction,
        cc11_arc_target=cc11_arc,
        family_roles={fam: chosen_specs[fam].role for fam in ORCHESTRA_FAMILIES},
        family_layers={fam: chosen_specs[fam].layer for fam in ORCHESTRA_FAMILIES},
        family_preset_hints={fam: chosen_specs[fam].sine_preset_hint for fam in ORCHESTRA_FAMILIES},
        abstained_families=tuple(abstained),
        legal_mass_pre_mask=legal_masses,
        rhythm_grid=grid,
        inference_ms=round(float(inference_ms), 4),
    )
