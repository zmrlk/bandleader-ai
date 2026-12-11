"""Formal Music Theory Checker (v0.1 — deterministic, fail-closed, witness-producing).

Reads every threshold from a single versioned `rules.json` file (scientific C4=60).
Validates the ENTIRE joint ensemble (`L_ensemble`), never just isolated single voices.

Checks:
  HARD_STRUCTURAL:
    - S0_TIME_VALID: positive duration, within [0, duration_s], velocity in 1..127
    - S1_INSTRUMENT_KNOWN: instrument exists in rules.json
    - S2_INSTRUMENT_RANGE: sounding MIDI pitch inside physical [midi_min, midi_max]
    - S3_MONOPHONY: monophonic winds/vocals/bass never overlap two notes on same player_id
    - S4_SAMPLE_TRANSPOSE: recorded sample transposition <= max_sample_transpose_semitones
  HARD_PROFILE:
    - P1_ROLE_OR_LICENSE: every note matches local chord/tension OR carries a valid license
      whose precondition holds (e.g. `dominant_b9` requires `chord.is_dominant == True`)
    - P2_LOW_INTERVAL_LIMIT: joint multi-instrument (`L_ensemble`) interval check against
      versioned Berklee LIL table (catches cross-section collisions like bass + keys/trombone!)
    - P3_VOCAL_COLLISION: in `vocal_support`/`ballad_chorale`, no sustained m2/m9 clash
      against active vocal F0 without an explicit valid license
    - P4_BREATH_BUDGET: wind players never exceed `max_phrase_s` without a `min_breath_s` gap
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bandleader.music_kernel.schema import (
    CheckResult,
    ChordContext,
    RuleWitness,
    ScoreIR,
    ScoreNote,
    ScoreRest,
)

DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "rules.json"


def load_rules(path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("octave_convention") != "scientific_C4_60":
        raise ValueError(f"Unsupported octave_convention in {path}: {data.get('octave_convention')}")
    return data


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _chord_at(chords: list[ChordContext], t_s: float) -> ChordContext | None:
    for c in chords:
        if c.start_s - 1e-4 <= t_s < c.end_s + 1e-4:
            return c
    return None


def _license_precondition_holds(note: ScoreNote, chord: ChordContext | None) -> tuple[bool, str]:
    """Ensure AI/generator cannot mint arbitrary licenses without musical preconditions."""
    lic = note.license_token
    if lic is None:
        return False, "no_license"
    pc = note.midi_pitch % 12
    dur = note.end_s - note.start_s
    if lic == "dominant_b9":
        if chord is None or not chord.is_dominant:
            return False, "dominant_b9 requires dominant chord context"
        if (pc - chord.root_pc) % 12 != 1:
            return False, f"dominant_b9 expects pitch class +1 from root, got +{(pc - chord.root_pc) % 12}"
        return True, "ok"
    if lic == "dominant_sharp9":
        if chord is None or not chord.is_dominant:
            return False, "dominant_sharp9 requires dominant chord context"
        if (pc - chord.root_pc) % 12 != 3:
            return False, "dominant_sharp9 expects +3 semitones from root"
        return True, "ok"
    if lic == "dominant_sharp11":
        if chord is None or not chord.is_dominant:
            return False, "dominant_sharp11 requires dominant chord context"
        if (pc - chord.root_pc) % 12 != 6:
            return False, "dominant_sharp11 expects +6 semitones from root"
        return True, "ok"
    if lic in ("passing_tone", "chromatic_approach"):
        if dur > 0.35:
            return False, f"{lic} must be short (<=0.35s), got {dur:.2f}s"
        return True, "ok"
    if lic in ("suspension", "blue_note", "planned_cluster"):
        return True, "ok"
    return False, f"unknown_license:{lic}"


def is_rest_unconditionally_legal(rest: ScoreRest, duration_s: float, rules: dict[str, Any]) -> bool:
    """Empty-mask invariant (`Rest in Legal`): any well-formed Rest is always legal."""
    return (
        rest.instrument in rules["instruments"]
        and 0.0 <= rest.start_s < rest.end_s <= duration_s + 1e-4
    )


def check_score(score: ScoreIR, rules: dict[str, Any] | None = None) -> CheckResult:
    """Validate a joint multi-instrument ScoreIR and return exact counterexample witnesses."""
    r = load_rules() if rules is None else rules
    witnesses: list[RuleWitness] = []

    if score.profile not in r["allowed_profiles"]:
        witnesses.append(
            RuleWitness(
                rule_id="S0_PROFILE_UNKNOWN",
                rule_class="HARD_STRUCTURAL",
                bar=0,
                beat=1.0,
                time_s=0.0,
                players=(),
                pitches=(),
                detail=f"Unknown profile '{score.profile}'",
            )
        )

    inst_specs: dict[str, Any] = r["instruments"]
    allowed_roles = set(r["allowed_roles"])
    allowed_licenses = set(r["allowed_licenses"])
    max_trans = float(r["max_sample_transpose_semitones"])

    # --- 1. Per-note HARD structural & role/license checks ---
    by_player: dict[str, list[ScoreNote]] = {}
    for n in score.notes:
        by_player.setdefault(n.player_id, []).append(n)

        if n.end_s <= n.start_s or n.start_s < -1e-4 or n.end_s > score.duration_s + 0.05 or not (1 <= n.velocity <= 127):
            witnesses.append(
                RuleWitness(
                    "S0_TIME_VALID",
                    "HARD_STRUCTURAL",
                    n.bar,
                    n.beat,
                    n.start_s,
                    (n.player_id,),
                    (n.midi_pitch,),
                    f"Invalid span [{n.start_s:.3f}, {n.end_s:.3f}] or velocity {n.velocity}",
                )
            )

        spec = inst_specs.get(n.instrument)
        if spec is None:
            witnesses.append(
                RuleWitness(
                    "S1_INSTRUMENT_KNOWN",
                    "HARD_STRUCTURAL",
                    n.bar,
                    n.beat,
                    n.start_s,
                    (n.player_id,),
                    (n.midi_pitch,),
                    f"Unknown instrument '{n.instrument}'",
                )
            )
            continue

        if not (spec["midi_min"] <= n.midi_pitch <= spec["midi_max"]):
            witnesses.append(
                RuleWitness(
                    "S2_INSTRUMENT_RANGE",
                    "HARD_STRUCTURAL",
                    n.bar,
                    n.beat,
                    n.start_s,
                    (n.player_id,),
                    (n.midi_pitch,),
                    f"{n.instrument} MIDI {n.midi_pitch} outside [{spec['midi_min']}, {spec['midi_max']}]",
                )
            )

        if abs(n.sample_transpose_st) > max_trans + 1e-6:
            witnesses.append(
                RuleWitness(
                    "S4_SAMPLE_TRANSPOSE",
                    "HARD_STRUCTURAL",
                    n.bar,
                    n.beat,
                    n.start_s,
                    (n.player_id,),
                    (n.midi_pitch,),
                    f"Sample pitch-shift {n.sample_transpose_st:+.1f}st exceeds max +/-{max_trans:.1f}st",
                )
            )

        if n.role not in allowed_roles:
            witnesses.append(
                RuleWitness(
                    "P1_ROLE_OR_LICENSE",
                    "HARD_PROFILE",
                    n.bar,
                    n.beat,
                    n.start_s,
                    (n.player_id,),
                    (n.midi_pitch,),
                    f"Disallowed role '{n.role}'",
                )
            )
            continue

        # Check note legality across EVERY chord span it overlaps!
        # This guarantees `SustainPrevious` across a chord change is NEVER blindly accepted.
        if score.chords and n.role != "vocal_melody":
            overlapped_chords = [c for c in score.chords if _overlap(n.start_s, n.end_s, c.start_s, c.end_s) >= 0.08]
            for ch in overlapped_chords:
                pc = n.midi_pitch % 12
                legal_pcs = set(ch.chord_pcs) | set(ch.tension_pcs)
                if pc not in legal_pcs:
                    if n.license_token is not None and n.license_token in allowed_licenses:
                        ok_lic, lic_msg = _license_precondition_holds(n, ch)
                        if not ok_lic:
                            witnesses.append(
                                RuleWitness(
                                    "P1_ROLE_OR_LICENSE",
                                    "HARD_PROFILE",
                                    ch.bar,
                                    ch.beat,
                                    max(n.start_s, ch.start_s),
                                    (n.player_id,),
                                    (n.midi_pitch,),
                                    f"License '{n.license_token}' failed on {ch.symbol}: {lic_msg}",
                                )
                            )
                    else:
                        witnesses.append(
                            RuleWitness(
                                "P1_ROLE_OR_LICENSE",
                                "HARD_PROFILE",
                                ch.bar,
                                ch.beat,
                                max(n.start_s, ch.start_s),
                                (n.player_id,),
                                (n.midi_pitch,),
                                f"Unlicensed pitch MIDI {n.midi_pitch} (pc={pc}) against chord {ch.symbol}",
                            )
                        )

    # --- 2. Per-player monophony & wind breath budget ---
    for pid, pnotes in by_player.items():
        ordered = sorted(pnotes, key=lambda x: (x.start_s, x.end_s))
        spec = inst_specs.get(ordered[0].instrument)
        if spec is None:
            continue

        if spec["monophonic"]:
            for a, b in zip(ordered, ordered[1:]):
                if a.end_s - b.start_s > 0.015:
                    witnesses.append(
                        RuleWitness(
                            "S3_MONOPHONY",
                            "HARD_STRUCTURAL",
                            b.bar,
                            b.beat,
                            b.start_s,
                            (pid,),
                            (a.midi_pitch, b.midi_pitch),
                            f"Monophonic player {pid} overlaps notes by {a.end_s - b.start_s:.3f}s",
                        )
                    )

        if spec["wind"]:
            phrase_start = ordered[0].start_s
            phrase_end = ordered[0].end_s
            max_ph = float(spec["max_phrase_s"])
            min_br = float(spec["min_breath_s"])
            for nxt in ordered[1:]:
                gap = nxt.start_s - phrase_end
                if gap >= min_br:
                    phrase_start = nxt.start_s
                    phrase_end = nxt.end_s
                else:
                    phrase_end = max(phrase_end, nxt.end_s)
                    if (phrase_end - phrase_start) > max_ph:
                        witnesses.append(
                            RuleWitness(
                                "P4_BREATH_BUDGET",
                                "HARD_PROFILE",
                                nxt.bar,
                                nxt.beat,
                                nxt.start_s,
                                (pid,),
                                (nxt.midi_pitch,),
                                f"Wind player {pid} continuous phrase {phrase_end - phrase_start:.2f}s > {max_ph:.2f}s without {min_br:.2f}s breath",
                            )
                        )
                        # Reset phrase_start after reporting so one long phrase doesn't flood witnesses.
                        phrase_start = nxt.start_s

    # --- 3. Joint Ensemble Low-Interval Limits (`L_ensemble` cross-instrument!) ---
    lil_cfg = r["low_interval_limits"]
    lil_table = {int(k): int(v) for k, v in lil_cfg["min_lower_midi_by_semitones"].items()}
    lil_exempt = set(int(x) for x in lil_cfg["exempt_intervals_semitones"])
    lil_min_ov = float(lil_cfg["min_overlap_s"])

    all_sorted = sorted(score.notes, key=lambda x: x.start_s)
    n_len = len(all_sorted)
    for i in range(n_len):
        a = all_sorted[i]
        for j in range(i + 1, n_len):
            b = all_sorted[j]
            if b.start_s >= a.end_s:
                break
            ov = _overlap(a.start_s, a.end_s, b.start_s, b.end_s)
            if ov < lil_min_ov:
                continue
            lo = min(a.midi_pitch, b.midi_pitch)
            hi = max(a.midi_pitch, b.midi_pitch)
            iv = hi - lo
            if iv in lil_exempt or iv > 11:
                continue
            min_lo = lil_table.get(iv)
            if min_lo is not None and lo < min_lo:
                if a.license_token == "planned_cluster" or b.license_token == "planned_cluster":
                    continue
                witnesses.append(
                    RuleWitness(
                        "P2_LOW_INTERVAL_LIMIT",
                        "HARD_PROFILE",
                        max(a.bar, b.bar),
                        max(a.beat, b.beat),
                        max(a.start_s, b.start_s),
                        (a.player_id, b.player_id),
                        (lo, hi),
                        f"Joint LIL violation ({a.player_id}+{b.player_id}): interval {iv}st with lower MIDI {lo} < limit {min_lo} (C4=60, overlap={ov:.2f}s)",
                    )
                )

    # --- 4. Sustained Vocal Melody Collision Guard (`vocal_support` / `ballad_chorale`) ---
    vp_cfg = r["vocal_protection"]
    if score.profile in vp_cfg["active_profiles"] and score.vocals:
        clash_exact = set(int(x) for x in vp_cfg["clash_exact_semitones"])
        vp_min_ov = float(vp_cfg["min_overlap_s"])
        for v in score.vocals:
            if v.confidence < 0.50:
                continue
            for n in all_sorted:
                if n.role == "vocal_melody" or n.start_s >= v.end_s:
                    continue
                ov = _overlap(n.start_s, n.end_s, v.start_s, v.end_s)
                if ov < vp_min_ov:
                    continue
                dist = abs(n.midi_pitch - v.midi_pitch)
                if dist in clash_exact:
                    if n.license_token in ("dominant_b9", "passing_tone", "suspension", "blue_note", "planned_cluster"):
                        ch = _chord_at(score.chords, max(n.start_s, v.start_s))
                        ok_lic, _ = _license_precondition_holds(n, ch)
                        if ok_lic:
                            continue
                    witnesses.append(
                        RuleWitness(
                            "P3_VOCAL_COLLISION",
                            "HARD_PROFILE",
                            v.bar,
                            v.beat,
                            max(n.start_s, v.start_s),
                            (n.player_id, "vocal_lead"),
                            (n.midi_pitch, v.midi_pitch),
                            f"Unlicensed {dist}st clash between {n.player_id} (MIDI {n.midi_pitch}) and vocal (MIDI {v.midi_pitch}) for {ov:.2f}s",
                        )
                    )

    return CheckResult(
        passed=(len(witnesses) == 0),
        rules_version=str(r["schema_version"]),
        octave_convention=str(r["octave_convention"]),
        notes_checked=len(score.notes),
        witnesses=witnesses,
    )
