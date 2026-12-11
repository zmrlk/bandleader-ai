"""Phrase Composer & Multi-Stage Orchestration Layer for Bandleader AI.

Implements Karol's 3-stage musical workflow + Council #4 architecture:
  Stage 1 — Per-Instrument Independent Part Writing (`VoicePart`, `DynamicArc`, `DrumPhrase`):
    Every instrument owns its idiomatic melodic/counter-melodic line, explicit rests,
    and continuous CC1/CC11 expression contour — routed strictly to its declared
    articulation preset (Contract of Preserving Meaning: sustain never becomes spiccato).
  Stage 2 — Ensemble Combination:
    Combines independent parts onto a shared musical timeline with joint accent alignment
    (while allowing expressive 20-30 ms harp rolls and percussion flams whose main accent
    remains anchored to the shared clock).
  Stage 3 — Harmonization & Orchestration Verification:
    Validates the complete combined `ScoreIR` fail-closed via `music_kernel.checker.check_score()`
    (`L_ensemble`: 0 formal witnesses allowed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from bandleader.drum_director.rudiment_engine import DrumHit, enforce_hand_physics
from bandleader.music_kernel.checker import check_score
from bandleader.music_kernel.schema import (
    CheckResult,
    ChordContext,
    ScoreIR,
    ScoreNote,
    ScoreRest,
    VocalEvent,
)

TextureClass = Literal[
    "legato_swell",
    "ballad_chorale",
    "battery_feature",
    "fanfare_line",
    "ostinato_groove",
    "tacet",
]


@dataclass(frozen=True)
class CCEvent:
    """MIDI Continuous Controller event (CC1 modulation/dynamics, CC11 expression)."""

    time_s: float
    cc: int
    value: int
    channel: int = 0


@dataclass(frozen=True)
class DynamicArc:
    """Continuous expressive dynamic contour specified as `(time_s, cc1, cc11)` breakpoints."""

    breakpoints: tuple[tuple[float, int, int], ...] = ()

    def compile_cc(self, step_s: float = 0.045, prime_lead_s: float = 0.04) -> list[CCEvent]:
        """Interpolate breakpoints into smooth sample-accurate CC1/CC11 MIDI events."""
        if not self.breakpoints:
            return [CCEvent(0.0, 1, 96), CCEvent(0.0, 11, 112)]
        pts = sorted(self.breakpoints, key=lambda p: p[0])
        out: list[CCEvent] = []
        # Prime initial CC values slightly before the first note so SINE starts at exact target layer
        t_prime = max(0.0, pts[0][0] - prime_lead_s)
        out.append(CCEvent(t_prime, 1, max(1, min(127, pts[0][1]))))
        out.append(CCEvent(t_prime, 11, max(1, min(127, pts[0][2]))))
        for (t0, c1_0, c11_0), (t1, c1_1, c11_1) in zip(pts, pts[1:]):
            dt = max(0.0, t1 - t0)
            steps = max(1, int(round(dt / max(0.015, step_s))))
            for i in range(steps + 1):
                frac = i / float(steps)
                t = t0 + frac * dt
                v1 = int(round(c1_0 + frac * (c1_1 - c1_0)))
                v11 = int(round(c11_0 + frac * (c11_1 - c11_0)))
                out.append(CCEvent(t, 1, max(1, min(127, v1))))
                out.append(CCEvent(t, 11, max(1, min(127, v11))))
        return out


@dataclass
class VoicePart:
    """Independent per-instrument musical part routed strictly to one declared SINE preset."""

    part_id: str
    instrument: str
    preset_key: str
    probe_note: int
    mix_gain: float
    notes: list[ScoreNote] = field(default_factory=list)
    rests: list[ScoreRest] = field(default_factory=list)
    dynamic_arc: DynamicArc = field(default_factory=DynamicArc)
    role_tag: str = "ensemble"  # ballad | fanfare | shared


@dataclass(frozen=True)
class DrumStroke:
    """Idiomatic percussion gesture event (supports flams, diddles, accents, rests)."""

    time_s: float
    voice: str
    velocity: float
    gesture: Literal["hit", "flam", "diddle", "accent", "rest"] = "hit"
    hand: str = "R"
    bar_index: int = 18
    flam_voice: str | None = None
    flam_lead_s: float = 0.024
    diddle_gap_s: float = 0.062


def realize_drum_phrase(strokes: Sequence[DrumStroke]) -> list[DrumHit]:
    """Compile idiomatic `DrumStroke` gestures into physical `DrumHit` events.

    Main accents stay anchored to `stroke.time_s` while flam grace notes precede the
    main accent by `flam_lead_s` (~24 ms) without shifting the shared ensemble pocket.
    """
    hits: list[DrumHit] = []
    for idx, st in enumerate(strokes):
        if st.gesture == "rest":
            continue
        vel = max(0.15, min(1.0, float(st.velocity)))
        if st.gesture == "flam":
            grace_v = st.flam_voice or st.voice
            grace_hand = "L" if st.hand == "R" else "R"
            hits.append(
                DrumHit(
                    time_s=max(0.0, st.time_s - st.flam_lead_s),
                    voice=grace_v,
                    velocity=max(0.25, vel * 0.56),
                    hand=grace_hand,
                    bar_index=st.bar_index,
                    slot_16th=float(idx % 16),
                )
            )
            hits.append(
                DrumHit(
                    time_s=st.time_s,
                    voice=st.voice,
                    velocity=vel,
                    hand=st.hand,
                    bar_index=st.bar_index,
                    slot_16th=float(idx % 16),
                )
            )
        elif st.gesture == "diddle":
            hits.append(
                DrumHit(
                    time_s=st.time_s,
                    voice=st.voice,
                    velocity=vel,
                    hand=st.hand,
                    bar_index=st.bar_index,
                    slot_16th=float(idx % 16),
                )
            )
            hits.append(
                DrumHit(
                    time_s=st.time_s + st.diddle_gap_s,
                    voice=st.voice,
                    velocity=max(0.25, vel * 0.84),
                    hand=st.hand,
                    bar_index=st.bar_index,
                    slot_16th=float(idx % 16),
                )
            )
        else:
            hits.append(
                DrumHit(
                    time_s=st.time_s,
                    voice=st.voice,
                    velocity=vel,
                    hand=st.hand,
                    bar_index=st.bar_index,
                    slot_16th=float(idx % 16),
                )
            )
    return enforce_hand_physics(hits)


def rolled_harp_chord(
    player_id: str,
    pitches: Sequence[int],
    start_s: float,
    end_s: float,
    bar: int,
    beat: float,
    velocity: int = 58,
    roll_step_s: float = 0.022,
) -> list[ScoreNote]:
    """Generate an idiomatic rolled harp chord (22 ms staggered strum, NOT an 8th-note loop)."""
    ordered = sorted(int(p) for p in pitches)
    notes: list[ScoreNote] = []
    for k, pitch in enumerate(ordered):
        t_on = start_s + k * roll_step_s
        if t_on >= end_s - 0.08:
            break
        notes.append(
            ScoreNote(
                player_id=player_id,
                instrument="keys",
                start_s=t_on,
                end_s=end_s,
                bar=bar,
                beat=beat,
                midi_pitch=pitch,
                velocity=max(1, min(127, velocity + k * 2)),
                role="chord_tone",
                articulation="legato",
                sample_transpose_st=0.0,
            )
        )
    return notes


@dataclass(frozen=True)
class OrchestratedEnsemble:
    """Result of Stage 1 (per-part) -> Stage 2 (combine) -> Stage 3 (harmonize & verify)."""

    parts: list[VoicePart]
    score: ScoreIR
    check_result: CheckResult
    drum_hits: list[DrumHit]


def compose_and_orchestrate_ensemble(
    track_id: str,
    profile: str,
    duration_s: float,
    chords: list[ChordContext],
    vocals: list[VocalEvent],
    parts: list[VoicePart],
    drum_strokes: Sequence[DrumStroke] = (),
    extra_notes: list[ScoreNote] | None = None,
) -> OrchestratedEnsemble:
    """Combine independent `VoicePart` tracks, run Harmonization Kernel fail-closed, compile drums."""
    all_notes: list[ScoreNote] = []
    all_rests: list[ScoreRest] = []
    seen_part_ids: set[str] = set()

    for part in parts:
        if part.part_id in seen_part_ids:
            raise ValueError(f"Duplicate VoicePart part_id: '{part.part_id}'")
        seen_part_ids.add(part.part_id)
        all_notes.extend(part.notes)
        all_rests.extend(part.rests)

    if extra_notes:
        all_notes.extend(extra_notes)

    score = ScoreIR(
        track_id=track_id,
        profile=profile,
        duration_s=duration_s,
        chords=chords,
        vocals=vocals,
        notes=all_notes,
        rests=all_rests,
    )
    res = check_score(score)
    if not res.passed:
        summary = res.summary_by_rule()
        first = res.witnesses[0]
        raise ValueError(
            f"Harmonization Kernel REJECTED '{track_id}': {len(res.witnesses)} witness(es) {summary}; "
            f"first={first.rule_id} at t={first.time_s:.3f}s ({first.detail})"
        )

    drum_hits = realize_drum_phrase(drum_strokes) if drum_strokes else []
    return OrchestratedEnsemble(
        parts=list(parts),
        score=score,
        check_result=res,
        drum_hits=drum_hits,
    )
