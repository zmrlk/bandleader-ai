"""System 2 Local AI Drum Director powered by local Ollama `qwen4:35b-a3b`.

Operates purely on drumless `DramaturgyMap` section summaries (typically 6-14 sections),
so local `qwen4:35b-a3b` (`think: false`, JSON mode) plans the whole-track dramaturgy
in ~3-8 seconds with zero hardcoded song names or bar percentages.

Every LLM response passes fail-closed schema validation plus acoustic safety invariants
before expanding into bar-by-bar `BarDecision` objects for Layer 4 (`rudiment_engine.py`).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from bandleader.drum_director.ear_v2 import BarDramaturgy, DramaturgyMap, SectionSummary
from bandleader.drum_director.rudiment_engine import (
    ALLOWED_FILLS,
    ALLOWED_MODES,
    BarDecision,
    validate_decisions,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_QWEN_MODEL = "qwen4:35b-a3b"


@dataclass(frozen=True)
class SectionPlan:
    section_id: int
    mode: str
    intensity_bias: float = 0.0
    transition_fill: str = "none"
    rationale: str = ""


def _build_section_payload(dmap: DramaturgyMap) -> list[dict[str, Any]]:
    """Build compact drumless acoustic profiles per section for System 2 reasoning."""
    payload: list[dict[str, Any]] = []
    n_bars = len(dmap.bars)
    for sec in dmap.sections:
        sec_bars = dmap.bars[sec.start_bar : sec.end_bar + 1]
        max_sil = max((b.silence_window_beats for b in sec_bars), default=0.0)
        tail_stop = any(
            b.stop_candidate and b.silence_window_beats >= 1.5 and b.ensemble_rms_db <= -35.0
            for b in sec_bars[-2:]
        )
        mean_brass = sum(b.brass_hit_strength for b in sec_bars) / max(1, len(sec_bars))
        pos_pct = round(100.0 * sec.start_bar / max(1, n_bars), 1)
        payload.append(
            {
                "section_id": sec.section_id,
                "position_pct": pos_pct,
                "bars": f"{sec.start_bar}-{sec.end_bar}",
                "bar_count": sec.bar_count,
                "time_s": f"{sec.start_s:.1f}-{sec.end_s:.1f}",
                "mean_backing_db": sec.mean_backing_db,
                "mean_bass_db": sec.mean_bass_db,
                "mean_ensemble_db": sec.mean_ensemble_db,
                "mean_vocal_active_ratio": sec.mean_vocal_active_ratio,
                "mean_centroid_hz": sec.mean_centroid_hz,
                "mean_brass_hit_strength": round(mean_brass, 2),
                "max_silence_beats": round(max_sil, 2),
                "ends_with_dramatic_break": tail_stop,
                "tags": sec.character_tags,
            }
        )
    return payload


def _build_director_prompt(dmap: DramaturgyMap, user_direction: str = "") -> str:
    sections_json = json.dumps(_build_section_payload(dmap), indent=2)
    extra = f"\nUser artistic direction: {user_direction.strip()}\n" if user_direction.strip() else ""
    return (
        "You are an elite live drum director and marching/orchestral percussion arranger.\n"
        "Plan the macro percussion dramaturgy for a full song using ONLY the drumless acoustic telemetry below.\n"
        "You MUST return valid JSON with top-level key \"sections\": a list with one object per section_id.\n"
        f"Allowed modes: {list(ALLOWED_MODES)}\n"
        f"Allowed transition_fill (played on the last bar leading into the NEXT section): {list(ALLOWED_FILLS)}\n\n"
        "Musical arranging principles (apply across ANY song):\n"
        "1. `tacet`: Opening chorale/ballad with absent bass (`mean_bass_db <= -55`) or near-silent trailing chatter (`mean_backing_db <= -42`). Use `transition_fill: \"cymbal_swell\"` when launching out of an opening tacet into an explosive entry.\n"
        "2. `cinematic_halftime`: Early/opening instrumental brass fanfare or heavy hornline theme (`mean_bass_db > -25`, `mean_ensemble_db > -26`, low/mid vocals, bright centroid). Big cinematic half-time impacts locked to brass punches.\n"
        "3. `tight_syncopated_16th`: Vocal-led verses (`mean_vocal_active_ratio >= 0.45` and softer ensemble `mean_ensemble_db <= -24`, lower centroid ~900-1800 Hz). Stay in a tight, funky pocket that leaves space for the singer — NEVER drown a vocal verse with marching battery solos.\n"
        "4. `stadium_chorus`: Loud vocal-led chorus (`mean_vocal_active_ratio >= 0.45` with big backing `mean_backing_db >= -16.5` AND loud bright ensemble `mean_ensemble_db >= -23`, `mean_centroid_hz >= 1900`). Wide-open stadium groove with big crashes.\n"
        "5. `dci_battery_feature` or `epic_finale`: Late high-energy instrumental climax / shout chorus (`mean_vocal_active_ratio <= 0.25`, `mean_ensemble_db >= -24`, bright brass `mean_centroid_hz >= 2400`, strong brass hits). Full DCI marching snareline, quad cascades, 5-drum bass splits, concert BD & piatti crashes.\n"
        "6. `shimmer_outro`: Late quiet coda after the climax where bass drops out (`mean_bass_db <= -55`, `mean_backing_db` between -42 and -22). Single delicate bell-tree / suspended cymbal shimmer, then silence (`transition_fill: \"none\"`).\n"
        "7. Keep contrast dramatic and coherent across the whole arc. Do NOT spam fills.\n"
        f"{extra}\n"
        f"Track BPM: {dmap.median_bpm:.1f} ({len(dmap.bars)} bars, {dmap.duration_s:.1f}s)\n"
        f"Sections:\n{sections_json}\n\n"
        "Respond ONLY with compact JSON (rationale <= 6 words each) matching:\n"
        "{\"sections\": [{\"section_id\": 0, \"mode\": \"...\", \"intensity_bias\": 0.0, \"transition_fill\": \"none\", \"rationale\": \"<=6 words\"}]}"
    )


def parse_and_validate_section_plans(
    raw_json_text: str,
    dmap: DramaturgyMap,
) -> list[SectionPlan]:
    """Fail-closed parser & validator for untrusted LLM section plans."""
    try:
        data = json.loads(raw_json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        raise ValueError("LLM JSON missing top-level 'sections' list.")

    by_id: dict[int, SectionPlan] = {}
    for item in data["sections"]:
        if not isinstance(item, dict):
            raise ValueError("Each entry in 'sections' must be an object.")
        if "section_id" not in item or "mode" not in item:
            raise ValueError(f"Missing section_id or mode in LLM entry: {item}")
        sid = int(item["section_id"])
        mode = str(item["mode"]).strip()
        if mode not in ALLOWED_MODES:
            raise ValueError(f"LLM produced disallowed mode '{mode}' for section {sid}.")
        fill = str(item.get("transition_fill", "none")).strip()
        if fill not in ALLOWED_FILLS:
            raise ValueError(f"LLM produced disallowed transition_fill '{fill}' for section {sid}.")
        bias = float(item.get("intensity_bias", 0.0))
        bias = max(-0.20, min(0.20, bias))
        rationale = str(item.get("rationale", ""))[:180]
        by_id[sid] = SectionPlan(
            section_id=sid,
            mode=mode,
            intensity_bias=round(bias, 3),
            transition_fill=fill,
            rationale=rationale,
        )

    expected_ids = [s.section_id for s in dmap.sections]
    missing = [sid for sid in expected_ids if sid not in by_id]
    if missing:
        raise ValueError(f"LLM section plan missing section_ids: {missing}")

    return [by_id[sid] for sid in expected_ids]


def query_qwen4_section_plan(
    dmap: DramaturgyMap,
    user_direction: str = "",
    model: str = DEFAULT_QWEN_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout_s: float = 120.0,
) -> tuple[list[SectionPlan], dict[str, Any]]:
    """Invoke local Ollama `qwen4:35b-a3b` (`think: false`) to plan track dramaturgy."""
    prompt = _build_director_prompt(dmap, user_direction=user_direction)
    req_body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.15, "num_ctx": 4096, "num_predict": 1400},
    }
    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Ollama query failed ({ollama_url}, model={model}): {exc}") from exc

    resp_text = str(raw.get("response", "")).strip()
    plans = parse_and_validate_section_plans(resp_text, dmap)
    meta = {
        "model": model,
        "total_duration_s": round(float(raw.get("total_duration", 0)) / 1e9, 3),
        "load_duration_s": round(float(raw.get("load_duration", 0)) / 1e9, 3),
        "eval_count": int(raw.get("eval_count", 0)),
        "section_plans": [asdict(p) for p in plans],
    }
    return plans, meta


def unload_ollama_model(model: str = DEFAULT_QWEN_MODEL, ollama_url: str = DEFAULT_OLLAMA_URL) -> None:
    """Release RAM (`keep_alive: 0`) so Basal MLX or render jobs never swap on Apple Silicon."""
    body = {"model": model, "keep_alive": 0}
    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0):
            pass
    except Exception:
        pass


def _is_true_stop_bar(bar: BarDramaturgy, mode: str) -> bool:
    """Detect genuine full-band vocal/dramatic stops without false-triggering on brass breaths."""
    if mode in ("tacet", "shimmer_outro"):
        return False
    return bool(
        bar.stop_candidate
        and bar.silence_window_beats >= 1.5
        and bar.ensemble_rms_db <= -35.0
        and bar.bass_rms_db <= -32.0
    )


def _apply_acoustic_safety_guard(
    sec: SectionSummary,
    plan: SectionPlan,
    n_sections: int,
    allow_vocal_solo_override: bool = False,
) -> tuple[str, str]:
    """Enforce hard acoustic invariants on untrusted LLM section mode choices."""
    mode = plan.mode
    guard_note = ""

    # Near-silent / spoken tail or intro with no bass -> hard tacet.
    if sec.mean_bass_db <= -55.0 and sec.mean_backing_db <= -42.0:
        if mode != "tacet":
            guard_note = f"guard_clamped({mode}->tacet:silent_no_bass)"
        return "tacet", guard_note

    # Late quiet coda after climax with absent bass -> never jump back into heavy groove/chorus.
    if sec.section_id >= max(1, n_sections - 2) and sec.mean_bass_db <= -55.0:
        if mode not in ("shimmer_outro", "tacet"):
            guard_note = f"guard_clamped({mode}->shimmer_outro:late_no_bass)"
            return "shimmer_outro", guard_note

    # Opening chorale with absent bass -> never play full groove over a cappella / organ intro.
    if sec.section_id == 0 and sec.mean_bass_db <= -55.0 and mode not in ("tacet", "shimmer_outro"):
        guard_note = f"guard_clamped({mode}->tacet:intro_no_bass)"
        return "tacet", guard_note

    # Active vocal verse with soft ensemble -> never drown singer under DCI marching solo.
    if (
        not allow_vocal_solo_override
        and sec.mean_vocal_active_ratio >= 0.55
        and sec.mean_ensemble_db <= -24.0
        and mode in ("dci_battery_feature", "epic_finale")
    ):
        guard_note = f"guard_clamped({mode}->tight_syncopated_16th:protect_vocals)"
        return "tight_syncopated_16th", guard_note

    return mode, guard_note


def expand_section_plans_to_bars(
    dmap: DramaturgyMap,
    plans: list[SectionPlan],
    source_tag: str = "qwen4_system2",
    allow_vocal_solo_override: bool = False,
) -> list[BarDecision]:
    """Expand validated section plans into musically coherent bar-by-bar `BarDecision`s."""
    n_sec = len(dmap.sections)
    if len(plans) != n_sec:
        raise ValueError(f"Expected {n_sec} section plans, got {len(plans)}.")

    sec_modes: list[str] = []
    sec_notes: list[str] = []
    for sec, plan in zip(dmap.sections, plans):
        m, gnote = _apply_acoustic_safety_guard(
            sec, plan, n_sec, allow_vocal_solo_override=allow_vocal_solo_override
        )
        sec_modes.append(m)
        sec_notes.append(gnote)

    # Map each bar to its owning section + plan.
    bar_sec_idx: list[int] = [0] * len(dmap.bars)
    for idx, sec in enumerate(dmap.sections):
        for bi in range(sec.start_bar, sec.end_bar + 1):
            bar_sec_idx[bi] = idx

    decisions: list[BarDecision] = []
    n_bars = len(dmap.bars)

    for i, bar in enumerate(dmap.bars):
        s_idx = bar_sec_idx[i]
        sec = dmap.sections[s_idx]
        plan = plans[s_idx]
        mode = sec_modes[s_idx]

        # If a long instrumental climax section spans >= 14 bars, build organically from
        # DCI battery showcase (first half) into full epic_finale (second half).
        rel_in_sec = i - sec.start_bar
        if (
            mode in ("epic_finale", "dci_battery_feature")
            and sec.bar_count >= 14
            and sec.mean_vocal_active_ratio <= 0.25
        ):
            mode = "dci_battery_feature" if rel_in_sec < (sec.bar_count // 2) else "epic_finale"

        # Determine next bar's effective mode for musical transitions.
        if i + 1 < n_bars:
            nxt_s_idx = bar_sec_idx[i + 1]
            nxt_mode = sec_modes[nxt_s_idx]
            nxt_sec = dmap.sections[nxt_s_idx]
            nxt_rel = (i + 1) - nxt_sec.start_bar
            if (
                nxt_mode in ("epic_finale", "dci_battery_feature")
                and nxt_sec.bar_count >= 14
                and nxt_sec.mean_vocal_active_ratio <= 0.25
            ):
                nxt_mode = "dci_battery_feature" if nxt_rel < (nxt_sec.bar_count // 2) else "epic_finale"
        else:
            nxt_mode = "tacet"

        # Smooth energy scaling from backing dB + System 2 intensity bias.
        base_int = max(0.38, min(0.98, (bar.backing_rms_db + 33.0) / 20.0)) + plan.intensity_bias
        intensity = max(0.30, min(1.0, base_int))
        if mode == "tacet":
            intensity = 0.0
        elif mode == "shimmer_outro":
            intensity = 0.38
        elif mode in ("dci_battery_feature", "epic_finale"):
            intensity = max(0.84, min(1.0, intensity + 0.08))
        elif mode == "stadium_chorus":
            intensity = max(0.78, min(0.98, intensity + 0.05))
        elif mode == "cinematic_halftime":
            intensity = max(0.76, min(0.96, intensity + 0.06))

        is_stop = _is_true_stop_bar(bar, mode)
        is_last_bar_of_sec = i == sec.end_bar

        # Phrase-aware fills: never spam, never play fills in quiet outro/tacet (except launch swell).
        fill = "none"
        if mode == "tacet":
            if nxt_mode not in ("tacet", "shimmer_outro"):
                fill = "cymbal_swell"
        elif mode == "shimmer_outro":
            fill = "none"
        elif is_stop:
            # On a dramatic vocal break right before an explosion, optionally swell/lead-in cleanly.
            fill = "none"
        elif is_last_bar_of_sec and nxt_mode not in ("tacet", "shimmer_outro"):
            if plan.transition_fill != "none":
                fill = plan.transition_fill
            elif nxt_mode in ("stadium_chorus", "dci_battery_feature", "epic_finale"):
                fill = "snare_roll_cresc" if mode in ("tight_syncopated_16th", "dci_battery_feature") else "tom_fill_2beat"
            elif nxt_mode == "tight_syncopated_16th":
                fill = "pickup_1beat"
        elif mode != nxt_mode and nxt_mode == "epic_finale":
            fill = "snare_roll_cresc"
        else:
            # Taste-controlled internal phrase markers (every 8 bars in verses/fanfare, every 4 in DCI).
            phrase_pos_8 = (rel_in_sec % 8) + 1
            phrase_pos_4 = (rel_in_sec % 4) + 1
            if mode == "cinematic_halftime" and phrase_pos_8 == 8 and (sec.end_bar - i) >= 2:
                fill = "tom_fill_2beat"
            elif mode == "tight_syncopated_16th" and phrase_pos_8 == 8 and (sec.end_bar - i) >= 2:
                fill = "pickup_1beat"
            elif mode == "stadium_chorus" and phrase_pos_8 == 8 and (sec.end_bar - i) >= 2:
                fill = "tom_fill_2beat"
            elif mode == "dci_battery_feature" and phrase_pos_4 == 4 and (sec.end_bar - i) >= 1:
                fill = "quad_cascade" if ((rel_in_sec // 4) % 2 == 0) else "bass_split_run"
            elif mode == "epic_finale" and phrase_pos_4 == 4 and (sec.end_bar - i) >= 2:
                fill = "bass_split_run" if ((rel_in_sec // 4) % 2 == 0) else "quad_cascade"

        reason_parts = [f"sec={sec.section_id}"]
        if plan.rationale:
            reason_parts.append(plan.rationale[:80])
        if sec_notes[s_idx]:
            reason_parts.append(sec_notes[s_idx])

        decisions.append(
            BarDecision(
                bar_index=i,
                mode=mode,
                intensity=round(float(intensity), 3),
                fill_end=fill,
                accent_lock=True,
                stop_bar=is_stop,
                source=source_tag,
                confidence=0.90 if not sec_notes[s_idx] else 0.78,
                reason=" | ".join(reason_parts),
            )
        )

    return validate_decisions(dmap, decisions)


def generate_deterministic_section_plans(dmap: DramaturgyMap) -> list[SectionPlan]:
    """Generalizable drumless section-level fallback when Ollama is offline (0 song hardcoding)."""
    plans: list[SectionPlan] = []
    n_sec = len(dmap.sections)
    peak_seen = False

    for idx, sec in enumerate(dmap.sections):
        is_late = idx >= max(1, n_sec - 2)
        if sec.mean_bass_db <= -55.0:
            if sec.mean_backing_db <= -42.0 or idx == 0 or not peak_seen:
                mode = "tacet"
                fill = "cymbal_swell" if idx == 0 else "none"
                reason = "no_bass_intro_or_silence"
            else:
                mode = "shimmer_outro"
                fill = "none"
                reason = "post_climax_no_bass_coda"
        elif sec.mean_vocal_active_ratio <= 0.30 and sec.mean_ensemble_db >= -25.0:
            if idx < max(2, n_sec // 2) and not peak_seen:
                mode = "cinematic_halftime"
                fill = "pickup_1beat"
                reason = "early_instrumental_brass_fanfare"
            else:
                mode = "epic_finale"
                fill = "none"
                peak_seen = True
                reason = "late_instrumental_brass_climax"
        elif sec.mean_vocal_active_ratio >= 0.45 and sec.mean_backing_db >= -16.2 and sec.mean_ensemble_db >= -23.0:
            mode = "stadium_chorus"
            fill = "tom_fill_2beat"
            peak_seen = True
            reason = "high_energy_vocal_chorus"
        elif is_late and sec.mean_backing_db <= -26.0:
            mode = "shimmer_outro"
            fill = "none"
            reason = "quiet_outro"
        else:
            mode = "tight_syncopated_16th"
            fill = "snare_roll_cresc" if idx + 1 < n_sec and dmap.sections[idx + 1].mean_ensemble_db >= -23.0 else "pickup_1beat"
            reason = "vocal_verse_pocket"

        plans.append(
            SectionPlan(
                section_id=sec.section_id,
                mode=mode,
                intensity_bias=0.0,
                transition_fill=fill,
                rationale=reason,
            )
        )
    return plans


def direct_track_with_qwen4(
    dmap: DramaturgyMap,
    user_direction: str = "",
    model: str = DEFAULT_QWEN_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    allow_fallback: bool = True,
    unload_after: bool = False,
) -> tuple[list[BarDecision], dict[str, Any]]:
    """Run System 2 (`qwen4:35b-a3b`) over sections, with fail-closed validation and optional fallback."""
    try:
        plans, meta = query_qwen4_section_plan(
            dmap=dmap,
            user_direction=user_direction,
            model=model,
            ollama_url=ollama_url,
        )
        source_tag = f"qwen4_system2:{model}"
        if unload_after:
            unload_ollama_model(model=model, ollama_url=ollama_url)
    except Exception as exc:
        if not allow_fallback:
            raise
        plans = generate_deterministic_section_plans(dmap)
        meta = {
            "model": "deterministic_section_fallback",
            "fallback_reason": str(exc),
            "section_plans": [asdict(p) for p in plans],
        }
        source_tag = "section_fsm_fallback"

    decisions = expand_section_plans_to_bars(dmap, plans, source_tag=source_tag)
    return decisions, meta
