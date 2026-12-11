"""Deterministic Rudiment, Groove & Hand-Physics Engine (Layer 4 Hands).

Translates validated bar-by-bar decisions (`BarDecision`, from System 2 Qwen4,
Basal MLX, user direction, or baseline FSM) + `DramaturgyMap` into sub-millisecond
`DrumHit` events obeying physical hand/limb kinematics, half-time vs standard meter,
and ensemble masking.

Zero forbidden imports (`soxr`, `pedalboard`, `fluidsynth`, `basic_pitch`, `librosa`).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap

ALLOWED_MODES: tuple[str, ...] = (
    "tacet",
    "cinematic_halftime",
    "tight_syncopated_16th",
    "stadium_chorus",
    "dci_battery_feature",
    "epic_finale",
    "shimmer_outro",
)

ALLOWED_FILLS: tuple[str, ...] = (
    "none",
    "pickup_1beat",
    "tom_fill_2beat",
    "quad_cascade",
    "bass_split_run",
    "snare_roll_cresc",
    "cymbal_swell",
)

# Maps each voice to its physical performer/limb channel for kinematic validation.
VOICE_LIMB: dict[str, str] = {
    "kick": "kit_foot_r",
    "hh_chik": "kit_foot_l",
    "hh_tc": "kit_hand",
    "hh_cl": "kit_hand",
    "hh_open": "kit_hand",
    "ride": "kit_hand",
    "crash": "kit_hand",
    "snare_center": "kit_hand",
    "snare_rim": "kit_hand",
    "snare_sidestick": "kit_hand",
    "snare_ghost": "kit_hand",
    "tom_1": "kit_hand",
    "tom_2": "kit_hand",
    "tom_3": "kit_hand",
    "tom_4": "kit_hand",
    "marching_snare": "dci_snare",
    "marching_rim": "dci_snare",
    "marching_roll": "dci_snare",
    "quad_1": "dci_quad",
    "quad_2": "dci_quad",
    "quad_3": "dci_quad",
    "quad_4": "dci_quad",
    "mbass_1": "dci_bass_1",
    "mbass_2": "dci_bass_2",
    "mbass_3": "dci_bass_3",
    "mbass_4": "dci_bass_4",
    "mbass_5": "dci_bass_5",
    "concert_bd": "orch_bd",
    "piatti": "orch_cymb",
    "sus_cymb_short": "orch_cymb",
    "sus_cymb_med": "orch_cymb",
    "bell_tree": "orch_aux",
}

KIT_HAND_VOICES: frozenset[str] = frozenset(k for k, v in VOICE_LIMB.items() if v == "kit_hand")


@dataclass(frozen=True)
class BarDecision:
    bar_index: int
    mode: str
    intensity: float
    fill_end: str = "none"
    accent_lock: bool = True
    stop_bar: bool = False
    source: str = "dsp_fsm"
    confidence: float = 1.0
    reason: str = ""


@dataclass(frozen=True)
class DrumHit:
    time_s: float
    voice: str
    velocity: float
    hand: str  # "R" | "L" | "F" | "E" (ensemble/both)
    bar_index: int
    slot_16th: float
    choke_group: str = ""


def validate_decisions(dmap: DramaturgyMap, decisions: list[BarDecision]) -> list[BarDecision]:
    """Fail-closed boundary validator for untrusted LLM / Basal / file decisions."""
    if not decisions:
        raise ValueError("Decision list is empty; refusing to synthesize.")
    expected_bars = len(dmap.bars)
    if len(decisions) != expected_bars:
        raise ValueError(
            f"Decision count mismatch: got {len(decisions)}, expected {expected_bars} bars."
        )

    validated: list[BarDecision] = []
    for idx, dec in enumerate(decisions):
        if dec.bar_index != idx:
            raise ValueError(f"Non-monotonic bar_index at position {idx}: got {dec.bar_index}.")
        if dec.mode not in ALLOWED_MODES:
            raise ValueError(f"Invalid mode '{dec.mode}' at bar {idx}. Allowed: {ALLOWED_MODES}")
        if dec.fill_end not in ALLOWED_FILLS:
            raise ValueError(
                f"Invalid fill_end '{dec.fill_end}' at bar {idx}. Allowed: {ALLOWED_FILLS}"
            )
        if not (0.0 <= dec.intensity <= 1.0) or math.isnan(dec.intensity):
            raise ValueError(f"Intensity out of [0, 1] at bar {idx}: {dec.intensity}")
        if not (0.0 <= dec.confidence <= 1.0) or math.isnan(dec.confidence):
            raise ValueError(f"Confidence out of [0, 1] at bar {idx}: {dec.confidence}")
        validated.append(dec)
    return validated


def load_decisions_json(path: Path, dmap: DramaturgyMap) -> list[BarDecision]:
    """Load and strictly validate bar decisions from JSON produced by Basal/Qwen4/FSM."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["decisions"] if isinstance(raw, dict) and "decisions" in raw else raw
    if not isinstance(items, list):
        raise ValueError(f"Expected list or {{'decisions': [...]}} in {path}")
    parsed: list[BarDecision] = []
    for row in items:
        if not isinstance(row, dict):
            raise ValueError("Each decision entry must be a JSON object.")
        parsed.append(
            BarDecision(
                bar_index=int(row["bar_index"]),
                mode=str(row["mode"]),
                intensity=float(row.get("intensity", 0.7)),
                fill_end=str(row.get("fill_end", "none")),
                accent_lock=bool(row.get("accent_lock", True)),
                stop_bar=bool(row.get("stop_bar", False)),
                source=str(row.get("source", "external_json")),
                confidence=float(row.get("confidence", 1.0)),
                reason=str(row.get("reason", "")),
            )
        )
    return validate_decisions(dmap, parsed)


def save_decisions_json(decisions: list[BarDecision], path: Path, meta: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "drum_decisions_v1",
        "meta": meta or {},
        "decisions": [asdict(d) for d in decisions],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def generate_baseline_fsm_decisions(dmap: DramaturgyMap, min_dwell: int = 4) -> list[BarDecision]:
    """Deterministic drumless DSP+FSM baseline obeying min_dwell + outro latch (0 peeking at drums)."""
    bars = dmap.bars
    n = len(bars)
    if n == 0:
        raise ValueError("DramaturgyMap has zero bars.")

    raw_modes: list[str] = []
    outro_latched = False
    climax_seen = False

    for i, b in enumerate(bars):
        # Latch quiet outro/tacet once bass drops out after the track's late climax.
        if outro_latched:
            raw_modes.append("tacet" if b.backing_rms_db <= -42.0 else "shimmer_outro")
            continue

        if b.bass_level == "absent":
            if i >= int(0.80 * n) and climax_seen:
                outro_latched = True
                raw_modes.append("tacet" if b.backing_rms_db <= -42.0 else "shimmer_outro")
                continue
            if i < max(2, int(0.25 * n)) or b.backing_rms_db <= -36.0:
                raw_modes.append("tacet")
                continue

        # Instrumental late climax with bright brass/hits -> DCI feature / epic finale.
        if not b.vocal_active and b.ensemble_rms_db >= -25.0 and b.bass_level in ("mid", "high", "peak"):
            if i >= int(0.65 * n):
                climax_seen = True
                raw_modes.append("epic_finale" if i >= int(0.76 * n) else "dci_battery_feature")
                continue
            if i < int(0.35 * n):
                raw_modes.append("cinematic_halftime")
                continue

        # Vocal-led high-energy bright chorus -> stadium chorus.
        if b.backing_rms_db >= -16.2 and b.ensemble_rms_db >= -23.0 and b.spectral_centroid_hz >= 1900.0:
            climax_seen = True
            raw_modes.append("stadium_chorus")
            continue

        # Early post-intro horn fanfare -> cinematic halftime.
        if i < int(0.32 * n) and b.ensemble_rms_db >= -26.0:
            raw_modes.append("cinematic_halftime")
            continue

        # Default vocal pocket -> tight syncopated pocket.
        raw_modes.append("tight_syncopated_16th")

    # Apply FSM hysteresis (`min_dwell`) except on hard acoustic boundaries (tacet/outro/entry).
    smoothed: list[str] = []
    cur_mode = raw_modes[0]
    dwell = 0
    for i, cand in enumerate(raw_modes):
        b = bars[i]
        hard_edge = (
            (cand in ("tacet", "shimmer_outro") and b.bass_level == "absent")
            or (cur_mode == "tacet" and cand != "tacet" and b.bass_level != "absent")
            or (cur_mode == "shimmer_outro" and cand == "tacet" and b.backing_rms_db <= -42.0)
        )
        # Never escape shimmer_outro back into loud groove once late bass has dropped.
        if cur_mode == "shimmer_outro" and cand not in ("shimmer_outro", "tacet"):
            cand = "shimmer_outro"
        if cand != cur_mode and (hard_edge or dwell >= min_dwell):
            cur_mode = cand
            dwell = 1
        else:
            dwell += 1
        smoothed.append(cur_mode)

    decisions: list[BarDecision] = []
    for i, b in enumerate(bars):
        mode = smoothed[i]
        nxt_mode = smoothed[i + 1] if i + 1 < n else "tacet"
        nxt_bar = bars[i + 1] if i + 1 < n else None

        norm_i = max(0.35, min(0.98, (b.backing_rms_db + 33.0) / 20.0))
        if mode == "tacet":
            norm_i = 0.0
        elif mode == "shimmer_outro":
            norm_i = 0.38
        elif mode in ("dci_battery_feature", "epic_finale"):
            norm_i = min(1.0, max(0.86, norm_i + 0.10))

        # Only fire dramatic stop bars on real full-band vocal breaks, never on brass breaths.
        is_stop = bool(
            b.stop_candidate
            and b.silence_window_beats >= 1.5
            and b.ensemble_rms_db <= -35.0
            and b.bass_rms_db <= -32.0
            and mode not in ("tacet", "shimmer_outro")
        )

        fill = "none"
        if mode == "tacet" and nxt_mode not in ("tacet", "shimmer_outro") and nxt_bar is not None:
            fill = "cymbal_swell"
        elif mode == "shimmer_outro" or is_stop:
            fill = "none"
        elif mode != nxt_mode and nxt_mode in ("stadium_chorus", "dci_battery_feature", "epic_finale"):
            fill = "snare_roll_cresc" if mode in ("dci_battery_feature", "tight_syncopated_16th") else "tom_fill_2beat"
        elif mode == "cinematic_halftime" and b.phrase_pos_8 == 8:
            fill = "tom_fill_2beat"
        elif mode == "tight_syncopated_16th" and b.phrase_pos_8 == 8:
            fill = "pickup_1beat"
        elif mode == "stadium_chorus" and b.phrase_pos_8 == 8:
            fill = "tom_fill_2beat"
        elif mode == "dci_battery_feature" and b.phrase_pos_4 == 4:
            fill = "quad_cascade" if (i // 4) % 2 == 0 else "bass_split_run"
        elif mode == "epic_finale" and b.phrase_pos_4 == 4 and nxt_mode not in ("shimmer_outro", "tacet"):
            fill = "bass_split_run" if (i // 4) % 2 == 0 else "quad_cascade"

        decisions.append(
            BarDecision(
                bar_index=i,
                mode=mode,
                intensity=round(norm_i, 3),
                fill_end=fill,
                accent_lock=True,
                stop_bar=is_stop,
                source="dsp_fsm",
                confidence=0.80,
                reason=f"bass={b.bass_level},ens={b.ensemble_level},vox={b.vocal_active}",
            )
        )
    return validate_decisions(dmap, decisions)


def _slot_time(bar: BarDramaturgy, slot_16th: float) -> float:
    """Interpolate sub-beat time cleanly inside the bar's verified beat grid."""
    beats = bar.beat_times_s
    if len(beats) >= 4:
        b_times = [beats[0], beats[1], beats[2], beats[3], bar.end_s]
    else:
        dur = bar.end_s - bar.start_s
        b_times = [bar.start_s + k * (dur / 4.0) for k in range(5)]
    beat_f = max(0.0, min(3.999, slot_16th / 4.0))
    bi = int(beat_f)
    frac = beat_f - bi
    return b_times[bi] + frac * (b_times[bi + 1] - b_times[bi])


def _choke_for(voice: str) -> str:
    if voice in ("hh_tc", "hh_cl", "hh_open", "hh_chik"):
        return "hihat"
    return ""


def _jitter(rng: random.Random, spread_s: float) -> float:
    return rng.uniform(-spread_s, spread_s)


def _vel(base: float, intensity: float, hand: str, rng: random.Random, variance: float = 0.04) -> float:
    # Subtle R/L hand asymmetry prevents robotic symmetry while preserving musical accents.
    hand_scale = 1.0 if hand != "L" else 0.94
    v = base * (0.50 + 0.50 * intensity) * hand_scale + rng.uniform(-variance, variance)
    return round(float(max(0.08, min(1.0, v))), 3)


def enforce_hand_physics(hits: list[DrumHit], min_same_hand_s: float = 0.026) -> list[DrumHit]:
    """Enforce physical 2-hand kinematics on solo drum kit (never >2 kit-hand voices simultaneously).

    DCI ensemble voices (snare line, quad line, 5 bass drummers, orchestral percussion)
    are separate musicians and only deduplicate near-identical strikes on the same voice.
    """
    ordered = sorted(hits, key=lambda h: (h.time_s, -h.velocity))
    kept: list[DrumHit] = []
    recent_kit_hands: list[DrumHit] = []
    last_voice_time: dict[str, float] = {}

    for h in ordered:
        prev_t = last_voice_time.get(h.voice)
        if prev_t is not None and (h.time_s - prev_t) < min_same_hand_s:
            continue

        if h.voice in KIT_HAND_VOICES:
            recent_kit_hands = [x for x in recent_kit_hands if (h.time_s - x.time_s) <= 0.015]
            if len(recent_kit_hands) >= 2:
                continue
            recent_kit_hands.append(h)

        last_voice_time[h.voice] = h.time_s
        kept.append(h)

    return kept


def _emit_fill(
    bar: BarDramaturgy,
    fill: str,
    intensity: float,
    rng: random.Random,
    out: list[DrumHit],
) -> None:
    if fill == "none":
        return
    bi = bar.bar_index
    if fill == "cymbal_swell":
        out.append(
            DrumHit(
                time_s=round(_slot_time(bar, 4.0), 4),
                voice="sus_cymb_med",
                velocity=round(max(0.55, min(0.95, 0.65 + 0.30 * intensity)), 3),
                hand="E",
                bar_index=bi,
                slot_16th=4.0,
            )
        )
        return

    if fill == "pickup_1beat":
        for idx, slot in enumerate((12.0, 13.0, 14.0, 15.0)):
            hand = "R" if idx % 2 == 0 else "L"
            voice = "snare_center" if idx < 2 else "tom_2"
            out.append(
                DrumHit(
                    time_s=round(_slot_time(bar, slot) + _jitter(rng, 0.003), 4),
                    voice=voice,
                    velocity=_vel(0.62 + 0.09 * idx, intensity, hand, rng),
                    hand=hand,
                    bar_index=bi,
                    slot_16th=slot,
                )
            )
        return

    if fill == "tom_fill_2beat":
        voices = ("snare_rim", "tom_1", "tom_1", "tom_2", "tom_2", "tom_3", "tom_4", "tom_4")
        for idx, slot in enumerate(range(8, 16)):
            hand = "R" if idx % 2 == 0 else "L"
            out.append(
                DrumHit(
                    time_s=round(_slot_time(bar, float(slot)) + _jitter(rng, 0.003), 4),
                    voice=voices[idx],
                    velocity=_vel(0.66 + 0.045 * idx, intensity, hand, rng),
                    hand=hand,
                    bar_index=bi,
                    slot_16th=float(slot),
                )
            )
        return

    if fill == "quad_cascade":
        # Classic DCI tenor quad sweep high->low across stereo field.
        seq = (
            (8.0, "quad_1", 0.88),
            (8.5, "quad_1", 0.74),
            (9.0, "quad_2", 0.86),
            (10.0, "quad_2", 0.88),
            (10.5, "quad_3", 0.76),
            (11.0, "quad_3", 0.90),
            (12.0, "quad_1", 0.92),
            (13.0, "quad_2", 0.92),
            (14.0, "quad_3", 0.95),
            (15.0, "quad_4", 0.98),
        )
        for idx, (slot, voice, base_v) in enumerate(seq):
            hand = "R" if idx % 2 == 0 else "L"
            out.append(
                DrumHit(
                    time_s=round(_slot_time(bar, slot) + _jitter(rng, 0.0018), 4),
                    voice=voice,
                    velocity=_vel(base_v, intensity, hand, rng, variance=0.025),
                    hand=hand,
                    bar_index=bi,
                    slot_16th=slot,
                )
            )
        return

    if fill == "bass_split_run":
        # 5-drum tonal marching bass split cascade from top drum down to bottom boom.
        split_seq = (
            (8.0, "mbass_1", 0.88),
            (9.0, "mbass_2", 0.90),
            (10.0, "mbass_3", 0.92),
            (11.0, "mbass_4", 0.95),
            (12.0, "mbass_5", 0.98),
            (13.0, "mbass_3", 0.86),
            (14.0, "mbass_4", 0.94),
            (15.0, "mbass_5", 1.00),
        )
        for slot, voice, base_v in split_seq:
            out.append(
                DrumHit(
                    time_s=round(_slot_time(bar, slot) + _jitter(rng, 0.0018), 4),
                    voice=voice,
                    velocity=_vel(base_v, intensity, "R", rng, variance=0.02),
                    hand="E",
                    bar_index=bi,
                    slot_16th=slot,
                )
            )
        return

    if fill == "snare_roll_cresc":
        out.append(
            DrumHit(
                time_s=round(_slot_time(bar, 8.0), 4),
                voice="marching_roll",
                velocity=round(max(0.58, min(1.00, 0.65 + 0.35 * intensity)), 3),
                hand="E",
                bar_index=bi,
                slot_16th=8.0,
            )
        )
        for idx, slot in enumerate((12.0, 13.0, 14.0, 14.5, 15.0)):
            hand = "R" if idx % 2 == 0 else "L"
            voice = "marching_rim" if slot >= 15.0 else "marching_snare"
            out.append(
                DrumHit(
                    time_s=round(_slot_time(bar, slot) + _jitter(rng, 0.0018), 4),
                    voice=voice,
                    velocity=_vel(0.72 + 0.065 * idx, intensity, hand, rng, variance=0.02),
                    hand=hand,
                    bar_index=bi,
                    slot_16th=slot,
                )
            )


def generate_drum_performance(
    dmap: DramaturgyMap,
    decisions: list[BarDecision],
    seed: int = 42,
) -> list[DrumHit]:
    """Synthesize a physically valid, ensemble-locked sequence of DrumHits for the whole track."""
    validated = validate_decisions(dmap, decisions)
    rng = random.Random(seed)
    hits: list[DrumHit] = []
    prev_mode = "tacet"
    # Tracks tracked at >=124 BPM use half-time pocket backbeat on Beat 3 (slot 8.0) so verses
    # breathe at natural half-time swagger instead of double-time punk speed.
    halftime_grid = dmap.median_bpm >= 124.0
    n_bars = len(validated)
    mode_bar_idx = 0

    for idx_bar, (bar, dec) in enumerate(zip(dmap.bars, validated)):
        mode = dec.mode
        inten = dec.intensity
        bi = bar.bar_index
        nxt_mode = validated[idx_bar + 1].mode if idx_bar + 1 < n_bars else "tacet"

        entering_from_quiet = prev_mode in ("tacet", "shimmer_outro") and mode not in (
            "tacet",
            "shimmer_outro",
        )
        mode_changed = mode != prev_mode
        mode_bar_idx = 0 if mode_changed else (mode_bar_idx + 1)
        phrase4 = (mode_bar_idx % 4) + 1
        phrase8 = (mode_bar_idx % 8) + 1

        fill_cutoff = 16.0
        if dec.fill_end in ("tom_fill_2beat", "quad_cascade", "bass_split_run", "snare_roll_cresc"):
            fill_cutoff = 8.0
        elif dec.fill_end == "pickup_1beat":
            fill_cutoff = 12.0

        def add(slot: float, voice: str, base_v: float, hand: str = "R", spread: float = 0.003) -> None:
            if slot >= fill_cutoff:
                return
            t = max(0.0, _slot_time(bar, slot) + _jitter(rng, spread))
            hits.append(
                DrumHit(
                    time_s=round(t, 4),
                    voice=voice,
                    velocity=_vel(base_v, inten, hand, rng),
                    hand=hand,
                    bar_index=bi,
                    slot_16th=slot,
                    choke_group=_choke_for(voice),
                )
            )

        if mode == "tacet":
            _emit_fill(bar, dec.fill_end, max(inten, 0.72), rng, hits)
            prev_mode = mode
            continue

        if mode == "shimmer_outro":
            if mode_changed:
                hits.append(
                    DrumHit(
                        time_s=round(_slot_time(bar, 0.0), 4),
                        voice="bell_tree",
                        velocity=0.68,
                        hand="E",
                        bar_index=bi,
                        slot_16th=0.0,
                    )
                )
                hits.append(
                    DrumHit(
                        time_s=round(_slot_time(bar, 0.0), 4),
                        voice="sus_cymb_short",
                        velocity=0.52,
                        hand="E",
                        bar_index=bi,
                        slot_16th=0.0,
                    )
                )
            prev_mode = mode
            continue

        # Dramatic full-band stop bar: clean downbeat accent then breath before the drop.
        if dec.stop_bar:
            hits.append(
                DrumHit(
                    time_s=round(_slot_time(bar, 0.0), 4),
                    voice="kick",
                    velocity=0.86,
                    hand="F",
                    bar_index=bi,
                    slot_16th=0.0,
                )
            )
            hits.append(
                DrumHit(
                    time_s=round(_slot_time(bar, 0.0), 4),
                    voice="crash",
                    velocity=0.78,
                    hand="R",
                    bar_index=bi,
                    slot_16th=0.0,
                )
            )
            # If the next bar launches into a massive climax, add a crisp 2-beat snare roll pick-up!
            if nxt_mode in ("dci_battery_feature", "epic_finale", "stadium_chorus"):
                _emit_fill(bar, "snare_roll_cresc", max(inten, 0.85), rng, hits)
            prev_mode = mode
            continue

        # Monumental entry crash when launching out of tacet or into chorus / DCI climax.
        if entering_from_quiet or (
            mode_changed and mode in ("stadium_chorus", "dci_battery_feature", "epic_finale")
        ):
            add(0.0, "crash", 0.94, "R", spread=0.002)
            add(0.0, "concert_bd", 0.96, "E", spread=0.002)
            if mode in ("dci_battery_feature", "epic_finale"):
                add(0.0, "piatti", 0.90, "E", spread=0.002)

        if mode == "cinematic_halftime":
            # Heavy cinematic / DCI hornline fanfare groove: deep kick + concert BD + cracking rimshot on Beat 3.
            add(0.0, "kick", 0.94, "F", spread=0.002)
            if phrase4 in (1, 3):
                add(0.0, "concert_bd", 0.88, "E", spread=0.002)
            for s in (0, 2, 4, 6, 8, 10, 12, 14):
                acc = 0.64 if s % 4 == 0 else 0.44
                add(float(s), "hh_cl" if phrase4 in (1, 2) else "ride", acc, "R", spread=0.0025)

            # Powerful half-time backbeat on Beat 3 (slot 8.0), layered with marching snare snap.
            add(8.0, "snare_rim", 0.94, "L", spread=0.002)
            add(8.0, "marching_snare", 0.82, "R", spread=0.002)
            if phrase4 in (2, 4):
                # Tasteful DCI flam grace note ahead of Beat 3 backbeat.
                grace_t = max(0.0, _slot_time(bar, 8.0) - 0.026)
                if 8.0 < fill_cutoff:
                    hits.append(
                        DrumHit(
                            time_s=round(grace_t, 4),
                            voice="marching_snare",
                            velocity=_vel(0.46, inten, "L", rng, variance=0.02),
                            hand="L",
                            bar_index=bi,
                            slot_16th=7.75,
                        )
                    )
            # Bass-locked syncopated kicks + tonal marching bass punctuation.
            locked_kicks = [s for s in bar.bass_onset_slots if s in (4, 6, 10, 11, 14)]
            if not locked_kicks:
                locked_kicks = [6, 10] if phrase4 % 2 == 1 else [10, 14]
            for ks in locked_kicks[:2]:
                add(float(ks), "kick", 0.84, "F", spread=0.0025)
            if phrase4 == 4 and dec.fill_end == "none":
                # Subtle tonal bass cadence into next 4-bar brass phrase.
                add(12.0, "mbass_2", 0.80, "E", spread=0.002)
                add(14.0, "mbass_4", 0.86, "E", spread=0.002)
                add(15.0, "mbass_5", 0.90, "E", spread=0.002)

            if dec.accent_lock:
                crashes_added = 0
                for h_obj in bar.ensemble_hit_slots:
                    s_hit = int(h_obj["slot"])
                    st = float(h_obj["strength"])
                    if st >= 0.84 and s_hit in (0, 6, 8, 12, 14) and crashes_added < 2:
                        add(float(s_hit), "concert_bd", 0.86 * st, "E", spread=0.002)
                        if s_hit in (0, 8) and crashes_added == 0 and not entering_from_quiet:
                            add(float(s_hit), "piatti", 0.76 * st, "E", spread=0.002)
                            crashes_added += 1

        elif mode == "tight_syncopated_16th":
            # Crisp funky pocket leaving generous headroom for the lead vocal.
            for s in range(0, 16, 2):
                acc = 0.66 if s % 4 == 0 else 0.44
                add(float(s), "hh_tc" if bar.vocal_active else "hh_cl", acc, "R", spread=0.003)
            # Subtle 16th-note hi-hat sparkle on even phrase bars.
            if phrase4 in (2, 4):
                add(7.0, "hh_tc", 0.34, "R", spread=0.003)
                add(15.0, "hh_tc", 0.36, "R", spread=0.003)

            if halftime_grid:
                # True 73 BPM half-time swag backbeat on Beat 3 (slot 8.0)!
                add(8.0, "snare_center", 0.92, "L", spread=0.0025)
                # Subtle crisp ghost notes in vocal breaths / pocket turnaround.
                for g_slot in (5.0, 7.0, 11.0, 15.0):
                    if (int(g_slot) in bar.vocal_breath_slots) or (phrase4 % 2 == 0 and g_slot in (7.0, 15.0)):
                        add(g_slot, "snare_ghost", 0.30, "L", spread=0.0035)
                add(0.0, "kick", 0.90, "F", spread=0.0025)
                locked_kicks = [s for s in bar.bass_onset_slots if s in (3, 4, 6, 10, 11, 14)]
                if not locked_kicks:
                    locked_kicks = [6, 10] if phrase4 % 2 == 1 else [4, 11]
                for ks in locked_kicks[:3]:
                    add(float(ks), "kick", 0.80, "F", spread=0.003)
                if phrase4 == 4 and dec.fill_end == "none":
                    add(14.0, "snare_center", 0.66, "L", spread=0.003)
            else:
                # Standard-tempo backbeat on 2 and 4.
                add(4.0, "snare_center", 0.88, "L", spread=0.003)
                add(12.0, "snare_center", 0.90, "L", spread=0.003)
                for g_slot in (7.0, 9.0, 15.0):
                    if (int(g_slot) in bar.vocal_breath_slots) or (phrase4 % 2 == 0):
                        add(g_slot, "snare_ghost", 0.28, "L", spread=0.0035)
                add(0.0, "kick", 0.88, "F", spread=0.003)
                locked_kicks = [s for s in bar.bass_onset_slots if s in (3, 6, 8, 10, 11, 14)]
                if not locked_kicks:
                    locked_kicks = [6, 10] if phrase4 % 2 == 1 else [8, 11]
                for ks in locked_kicks[:3]:
                    add(float(ks), "kick", 0.78, "F", spread=0.003)

        elif mode == "stadium_chorus":
            # Wide-open stadium groove: shimmering open hats/ride, cracking rimshot backbeat, brass crashes.
            hat_voice = "hh_open" if phrase4 in (1, 3) else "ride"
            if phrase4 == 1 and not mode_changed:
                add(0.0, "crash", 0.86, "R", spread=0.002)
            for s in (0, 2, 4, 6, 8, 10, 12, 14):
                add(float(s), hat_voice, 0.76 if s % 4 == 0 else 0.58, "R", spread=0.0025)

            add(0.0, "kick", 0.96, "F", spread=0.002)
            add(0.0, "concert_bd", 0.82, "E", spread=0.002)
            add(6.0, "kick", 0.84, "F", spread=0.0025)
            add(10.0, "kick", 0.88, "F", spread=0.0025)
            if phrase4 in (2, 4):
                add(14.0, "kick", 0.78, "F", spread=0.0025)

            if halftime_grid:
                add(8.0, "snare_rim", 0.96, "L", spread=0.002)
                add(8.0, "marching_snare", 0.68, "R", spread=0.002)
                if phrase4 == 4 and dec.fill_end == "none":
                    add(14.0, "snare_rim", 0.82, "L", spread=0.0025)
            else:
                add(4.0, "snare_rim", 0.94, "L", spread=0.002)
                add(12.0, "snare_rim", 0.96, "L", spread=0.002)

            if dec.accent_lock:
                for h_obj in bar.ensemble_hit_slots:
                    s_hit = int(h_obj["slot"])
                    st = float(h_obj["strength"])
                    if st >= 0.84 and s_hit in (0, 6, 8, 10, 14):
                        add(float(s_hit), "concert_bd", 0.84 * st, "E", spread=0.002)
                        if s_hit in (0, 8) and phrase4 in (1, 3):
                            add(float(s_hit), "piatti", 0.78 * st, "E", spread=0.002)

        elif mode == "dci_battery_feature":
            # Evolving 4-bar Blue Devils DCI battery showcase (snareline + quads + 5 tonal basses).
            if phrase4 == 1:
                snare_pat = (
                    (0.0, 0.96, True), (1.0, 0.44, False), (2.0, 0.56, False), (2.5, 0.48, False),
                    (3.0, 0.88, True), (4.0, 0.62, False), (6.0, 0.84, False), (6.5, 0.54, False),
                    (8.0, 0.98, True), (9.0, 0.48, False), (10.0, 0.86, True), (11.0, 0.48, False),
                    (12.0, 0.76, False), (14.0, 0.94, True), (14.5, 0.54, False), (15.0, 0.50, False),
                )
                bass_line = ((0.0, "mbass_5", 0.96), (3.0, "mbass_3", 0.84), (6.0, "mbass_4", 0.88), (10.0, "mbass_2", 0.86), (11.0, "mbass_3", 0.88), (12.0, "mbass_5", 0.94))
                quad_line: tuple[tuple[float, str, float], ...] = ()
            elif phrase4 == 2:
                # Call-and-response: sharp snare flams answered by stereo quad tenor figure!
                snare_pat = (
                    (0.0, 0.96, True), (2.0, 0.58, False), (3.0, 0.92, True), (4.0, 0.60, False),
                    (6.0, 0.88, True), (8.0, 0.98, True),
                )
                quad_line = (
                    (10.0, "quad_1", 0.90), (10.5, "quad_1", 0.74), (11.0, "quad_2", 0.88),
                    (12.0, "quad_2", 0.92), (13.0, "quad_3", 0.90), (14.0, "quad_4", 0.96),
                    (15.0, "quad_3", 0.86),
                )
                bass_line = ((0.0, "mbass_5", 0.96), (4.0, "mbass_4", 0.88), (8.0, "mbass_5", 0.96), (14.0, "mbass_5", 0.92))
            elif phrase4 == 3:
                # High-tension paradiddle-diddle drive + 5-drum bass cascade.
                snare_pat = (
                    (0.0, 0.96, True), (1.0, 0.46, False), (2.0, 0.54, False), (3.0, 0.88, True),
                    (4.0, 0.96, True), (5.0, 0.46, False), (6.0, 0.82, False), (6.5, 0.52, False),
                    (7.0, 0.48, False), (8.0, 0.98, True), (9.0, 0.50, False), (10.0, 0.88, True),
                    (11.0, 0.50, False), (12.0, 0.96, True), (13.0, 0.52, False), (14.0, 0.94, True),
                    (14.5, 0.56, False), (15.0, 0.54, False),
                )
                bass_line = ((0.0, "mbass_5", 0.96), (2.0, "mbass_1", 0.84), (3.0, "mbass_2", 0.86), (4.0, "mbass_3", 0.88), (6.0, "mbass_4", 0.92), (8.0, "mbass_5", 0.96), (14.0, "mbass_4", 0.90))
                quad_line = ((6.0, "quad_1", 0.86), (7.0, "quad_2", 0.86))
            else:
                # Phrase Bar 4: powerful half-bar lock launching into quad_cascade / bass_split_run fill.
                snare_pat = (
                    (0.0, 0.96, True), (1.0, 0.48, False), (2.0, 0.62, False), (3.0, 0.90, True),
                    (4.0, 0.96, True), (6.0, 0.88, False), (6.5, 0.56, False), (7.0, 0.52, False),
                )
                bass_line = ((0.0, "mbass_5", 0.96), (4.0, "mbass_4", 0.92), (6.0, "mbass_5", 0.94))
                quad_line = ()

            for idx, (slot, base_v, accented) in enumerate(snare_pat):
                hand = "R" if idx % 2 == 0 else "L"
                if accented and slot in (0.0, 8.0, 12.0):
                    grace_t = max(0.0, _slot_time(bar, slot) - 0.026)
                    if slot < fill_cutoff:
                        hits.append(
                            DrumHit(
                                time_s=round(grace_t, 4),
                                voice="marching_snare",
                                velocity=_vel(0.46, inten, "L", rng, variance=0.02),
                                hand="L",
                                bar_index=bi,
                                slot_16th=max(0.0, slot - 0.25),
                            )
                        )
                    add(slot, "marching_rim", base_v, "R", spread=0.0015)
                else:
                    add(slot, "marching_snare", base_v, hand, spread=0.0015)

            for slot, qv, qv_vel in quad_line:
                add(slot, qv, qv_vel, "R", spread=0.0015)
            for slot, bvoice, bv in bass_line:
                add(slot, bvoice, bv, "E", spread=0.0015)
            for cs in (4.0, 12.0):
                add(cs, "hh_chik", 0.68, "F", spread=0.002)
            # Ground the battery with deep orchestral BD on Beat 1 of odd phrase bars.
            if phrase4 in (1, 3):
                add(0.0, "concert_bd", 0.92, "E", spread=0.0015)

        elif mode == "epic_finale":
            # Final bar before shimmer_outro: monumental fermata roll + final crash ring-out!
            is_final_climax_bar = nxt_mode in ("shimmer_outro", "tacet")
            if is_final_climax_bar:
                add(0.0, "concert_bd", 1.00, "E", spread=0.001)
                add(0.0, "piatti", 0.98, "E", spread=0.001)
                add(0.0, "crash", 0.95, "R", spread=0.001)
                add(0.0, "mbass_5", 0.98, "E", spread=0.001)
                hits.append(
                    DrumHit(
                        time_s=round(_slot_time(bar, 2.0), 4),
                        voice="marching_roll",
                        velocity=0.92,
                        hand="E",
                        bar_index=bi,
                        slot_16th=2.0,
                    )
                )
                add(12.0, "concert_bd", 0.98, "E", spread=0.001)
                add(12.0, "piatti", 0.94, "E", spread=0.001)
                prev_mode = mode
                continue

            # Full DCI battery + concert percussion + piatti crashes locked to soaring brass climax.
            add(0.0, "concert_bd", 0.98, "E", spread=0.0015)
            add(0.0, "piatti", 0.92 if phrase4 in (1, 3) else 0.78, "E", spread=0.0015)
            add(0.0, "mbass_5", 0.96, "E", spread=0.0015)
            add(0.0, "kick", 0.94, "F", spread=0.0015)

            # Driving half-time power backbeat + crisp DCI snareline rudiments.
            add(8.0, "marching_rim", 1.00, "R", spread=0.0015)
            add(8.0, "snare_rim", 0.92, "L", spread=0.0015)
            for slot in range(0, 16):
                hand = "R" if slot % 2 == 0 else "L"
                if slot == 8:
                    continue
                if slot in (0, 3, 6, 10, 14):
                    add(float(slot), "marching_snare", 0.88, hand, spread=0.0015)
                elif slot in (4, 12):
                    add(float(slot), "marching_snare", 0.78, hand, spread=0.0015)
                elif slot % 2 == 1:
                    add(float(slot), "marching_snare", 0.48, hand, spread=0.0015)

            for slot, bv in ((3.0, "mbass_2"), (6.0, "mbass_3"), (8.0, "mbass_5"), (10.0, "mbass_4"), (14.0, "mbass_5")):
                add(slot, bv, 0.92, "E", spread=0.0015)
            if phrase4 in (1, 3):
                for slot, qv in ((6.0, "quad_1"), (7.0, "quad_2"), (14.0, "quad_3"), (15.0, "quad_4")):
                    add(slot, qv, 0.90, "R", spread=0.0018)

            if dec.accent_lock:
                for h_obj in bar.ensemble_hit_slots:
                    s_hit = int(h_obj["slot"])
                    st = float(h_obj["strength"])
                    if st >= 0.85 and s_hit in (3, 6, 8, 10, 14):
                        add(float(s_hit), "concert_bd", 0.92 * st, "E", spread=0.0015)
                        if s_hit in (6, 8, 14):
                            add(float(s_hit), "crash", 0.84 * st, "R", spread=0.002)

        _emit_fill(bar, dec.fill_end, inten, rng, hits)
        prev_mode = mode

    return enforce_hand_physics(hits)
