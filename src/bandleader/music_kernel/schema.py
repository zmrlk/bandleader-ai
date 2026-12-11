"""Semantic ScoreIR and Formal Witness types for Bandleader AI.

Shared contract between System 2 (`qwen4`), System 1 (`1D-TCN`/`GRU`), Generators,
the Formal Music Checker (Python v0.1 -> Lean 4 v0.2), and Audio Renderers (`aurender`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RuleClass = Literal["HARD_STRUCTURAL", "HARD_PROFILE"]


@dataclass(frozen=True)
class ChordContext:
    """Verified harmonic span with explicit root, quality, and chord pitch classes."""

    start_s: float
    end_s: float
    bar: int
    beat: float
    symbol: str
    root_pc: int  # 0..11 (C=0, Bb=10)
    chord_pcs: tuple[int, ...]  # pitch classes in chord
    tension_pcs: tuple[int, ...] = ()  # legal non-avoid tensions for this chord
    is_dominant: bool = False


@dataclass(frozen=True)
class VocalEvent:
    """Observed or scripted vocal melody event (used by vocal_support collision guard)."""

    start_s: float
    end_s: float
    bar: int
    beat: float
    midi_pitch: int
    confidence: float = 1.0


@dataclass(frozen=True)
class ScoreNote:
    """Semantic musical event — never a bare untyped MIDI int."""

    player_id: str  # e.g. "trumpet_1", "trombone_1", "bass_1", "keys_lh"
    instrument: str  # key in rules.json["instruments"]
    start_s: float
    end_s: float
    bar: int
    beat: float
    midi_pitch: int  # sounding pitch in scientific C4=60 convention
    velocity: int  # 1..127
    role: str = "chord_tone"  # chord_tone | allowed_tension | bass_root | vocal_melody
    license_token: str | None = None  # explicit exception (e.g. "dominant_b9", "suspension")
    articulation: str = "sustain"  # sustain | staccato | marcato | legato | fall | scoop
    sample_transpose_st: float = 0.0  # distance from recorded sample pitch


@dataclass(frozen=True)
class ScoreRest:
    """Explicit Rest event — the ONLY unconditionally legal fallback (`Rest in Legal`)."""

    player_id: str
    instrument: str
    start_s: float
    end_s: float
    bar: int
    beat: float


@dataclass(frozen=True)
class ScoreIR:
    """Complete joint multi-instrument score window validated as a single ensemble (`L_ensemble`)."""

    track_id: str
    profile: str  # vocal_support | ballad_chorale | fanfare_unison | shout_tutti | solo_feature
    duration_s: float
    chords: list[ChordContext] = field(default_factory=list)
    vocals: list[VocalEvent] = field(default_factory=list)
    notes: list[ScoreNote] = field(default_factory=list)
    rests: list[ScoreRest] = field(default_factory=list)


@dataclass(frozen=True)
class RuleWitness:
    """Exact counterexample produced whenever a score violates a formal rule."""

    rule_id: str
    rule_class: RuleClass
    bar: int
    beat: float
    time_s: float
    players: tuple[str, ...]
    pitches: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    rules_version: str
    octave_convention: str
    notes_checked: int
    witnesses: list[RuleWitness]

    def summary_by_rule(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for w in self.witnesses:
            counts[w.rule_id] = counts.get(w.rule_id, 0) + 1
        return counts
