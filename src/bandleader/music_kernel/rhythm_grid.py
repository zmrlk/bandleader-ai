"""Shared sub-bar ensemble rhythm skeleton and Anti-Casio-Clone layer guard for Bandleader AI.

Provides a single deterministic rhythmic pocket (`BarRhythmGrid` / `EnsembleRhythmPlan`)
shared across all 8 orchestral families:
  1. `drums`         (kit + DCI battery + orchestral percussion)
  2. `bass_low`      (contrabass + electric bass + tuba)
  3. `guitar_keys`   (electric/acoustic guitar + piano/Rhodes + harp)
  4. `brass_lead`    (lead/section trumpets)
  5. `brass_harm`    (French horns + trombones)
  6. `strings_high`  (violins I/II + violas)
  7. `strings_low`   (cellos + arco/spiccato basses)
  8. `woodwinds_sax` (flute + clarinet + bass clarinet + alto/tenor/bari sax)

Legacy 6-section aliases (`bass`, `harp_keys`, `brass`, `strings`, `sax`) are transparently
normalized to their canonical 8-family names so earlier callers remain 100% compatible.

Design invariants (fail-closed):
  - Explicit sub-bar grid (`straight_16` = 16 slots, `triplet_12` / `swing_8` = 12 slots).
  - Non-uniform `beat_times_s` interpolation (supports rubato and TempoMap breathing).
  - Hard cuts (`cut_slots`) truncate sounding notes before the cut and emit explicit
    `ScoreRest` markers (`Rest in Legal` invariant).
  - Harmonic anticipations (`anticipation_slots`, e.g. slot 14 = beat 4&) lock all moving
    sections to the exact same millisecond and shift harmony early.
  - `validate_anti_casio_clone()` rejects arrangements that copy sustained pads across >2
    families, duplicate identical `(lock_mode, active_slots)` blocks across >2 pitched
    families, or step on active lead vocals.
  - Zero forbidden imports (stdlib only + `bandleader.music_kernel.schema`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Sequence

from bandleader.music_kernel.schema import ScoreNote, ScoreRest

SubdivisionFeel = Literal["straight_16", "triplet_12", "swing_8"]

OrchestraFamily = Literal[
    "drums",
    "bass_low",
    "guitar_keys",
    "brass_lead",
    "brass_harm",
    "strings_high",
    "strings_low",
    "woodwinds_sax",
]

LegacySectionAlias = Literal["bass", "harp_keys", "brass", "strings", "sax"]
SectionName = OrchestraFamily | LegacySectionAlias

FunctionalLayer = Literal[
    "TACET",
    "FOREGROUND",
    "COUNTER_LINE",
    "RHYTHMIC_ENGINE",
    "HARMONIC_BED",
]

LockMode = Literal[
    "tacet",
    "kick_lock",
    "backbeat_punch",
    "unison_hit_lock",
    "arpeggio_pulse",
    "counter_offbeat",
    "swell_into_hit",
    "hard_cut",
    "pickup_roll_march",
]

ArticulationHint = Literal[
    "staccatissimo",
    "staccato",
    "marcato",
    "sustain",
    "legato",
    "spiccato",
    "arpeggio",
    "swell",
    "fall",
    "rest",
]

VALID_FEELS: tuple[SubdivisionFeel, ...] = ("straight_16", "triplet_12", "swing_8")

ORCHESTRA_FAMILIES: tuple[OrchestraFamily, ...] = (
    "drums",
    "bass_low",
    "guitar_keys",
    "brass_lead",
    "brass_harm",
    "strings_high",
    "strings_low",
    "woodwinds_sax",
)

LEGACY_FAMILY_ALIASES: dict[str, OrchestraFamily] = {
    "bass": "bass_low",
    "harp_keys": "guitar_keys",
    "brass": "brass_harm",
    "strings": "strings_high",
    "sax": "woodwinds_sax",
}

VALID_SECTIONS: tuple[str, ...] = (*ORCHESTRA_FAMILIES, *LEGACY_FAMILY_ALIASES.keys())

VALID_FUNCTIONAL_LAYERS: tuple[FunctionalLayer, ...] = (
    "TACET",
    "FOREGROUND",
    "COUNTER_LINE",
    "RHYTHMIC_ENGINE",
    "HARMONIC_BED",
)

VALID_LOCK_MODES: tuple[LockMode, ...] = (
    "tacet",
    "kick_lock",
    "backbeat_punch",
    "unison_hit_lock",
    "arpeggio_pulse",
    "counter_offbeat",
    "swell_into_hit",
    "hard_cut",
    "pickup_roll_march",
)

VALID_ARTICULATIONS: tuple[ArticulationHint, ...] = (
    "staccatissimo",
    "staccato",
    "marcato",
    "sustain",
    "legato",
    "spiccato",
    "arpeggio",
    "swell",
    "fall",
    "rest",
)

SUSTAIN_ARTICULATIONS: frozenset[str] = frozenset({"sustain", "legato", "swell"})

MAX_SUSTAIN_FAMILIES = 2
MAX_IDENTICAL_PITCHED_POCKETS = 2
MAX_MICRO_TIMING_MS = 45.0
MIN_EVENT_GAP_S = 0.018
MIN_EVENT_DUR_S = 0.045


def normalize_family(section: str) -> OrchestraFamily:
    """Resolve an 8-family canonical name or legacy 6-section alias (fail-closed)."""
    if section in ORCHESTRA_FAMILIES:
        return section  # type: ignore[return-value]
    if section in LEGACY_FAMILY_ALIASES:
        return LEGACY_FAMILY_ALIASES[section]
    raise ValueError(f"Unknown orchestra family or section alias: '{section}'")


def slots_per_bar_for_feel(feel: SubdivisionFeel, beats_per_bar: int = 4) -> int:
    """Return exact sub-bar slot count for a subdivision feel and meter."""
    if feel not in VALID_FEELS:
        raise ValueError(f"Unsupported subdivision_feel: '{feel}'")
    if beats_per_bar < 1 or beats_per_bar > 12:
        raise ValueError(f"beats_per_bar out of range [1, 12]: {beats_per_bar}")
    slots_per_beat = 4 if feel == "straight_16" else 3
    return beats_per_bar * slots_per_beat


def _validate_slot_tuple(name: str, slots: Sequence[int], num_slots: int) -> tuple[int, ...]:
    cleaned: list[int] = []
    seen: set[int] = set()
    for raw in slots:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"{name} slot must be int, got {raw!r}")
        if raw < 0 or raw >= num_slots:
            raise ValueError(f"{name} slot {raw} out of range [0, {num_slots - 1}]")
        if raw not in seen:
            seen.add(raw)
            cleaned.append(raw)
    cleaned.sort()
    return tuple(cleaned)


def _infer_functional_layer(lock_mode: LockMode, articulation: ArticulationHint) -> FunctionalLayer:
    if lock_mode == "tacet" or articulation == "rest":
        return "TACET"
    if lock_mode == "counter_offbeat":
        return "COUNTER_LINE"
    if articulation in SUSTAIN_ARTICULATIONS or lock_mode == "swell_into_hit":
        return "HARMONIC_BED"
    return "RHYTHMIC_ENGINE"


@dataclass(frozen=True)
class SectionRhythmRule:
    """Per-family realization rule bound to a shared `BarRhythmGrid`."""

    section: SectionName
    lock_mode: LockMode
    active_slots: tuple[int, ...] = ()
    gate_ratio: float = 0.72
    accent_vel: int = 112
    base_vel: int = 86
    ghost_vel: int = 58
    articulation: ArticulationHint = "marcato"
    anticipation_shifts_chord: bool = True
    functional_layer: FunctionalLayer | None = None
    role_name: str = ""

    def __post_init__(self) -> None:
        if self.section not in VALID_SECTIONS:
            raise ValueError(f"Unknown section: '{self.section}'")
        if self.lock_mode not in VALID_LOCK_MODES:
            raise ValueError(f"Unknown lock_mode: '{self.lock_mode}'")
        if self.articulation not in VALID_ARTICULATIONS:
            raise ValueError(f"Unknown articulation: '{self.articulation}'")
        if not (0.12 <= float(self.gate_ratio) <= 1.0):
            raise ValueError(f"gate_ratio must be in [0.12, 1.0], got {self.gate_ratio}")
        for field_name, val in (
            ("accent_vel", self.accent_vel),
            ("base_vel", self.base_vel),
            ("ghost_vel", self.ghost_vel),
        ):
            if not (1 <= int(val) <= 127):
                raise ValueError(f"{field_name} must be in 1..127, got {val}")
        layer = (
            _infer_functional_layer(self.lock_mode, self.articulation)
            if self.functional_layer is None
            else self.functional_layer
        )
        if layer not in VALID_FUNCTIONAL_LAYERS:
            raise ValueError(f"Unknown functional_layer: '{layer}'")
        if self.lock_mode == "tacet" and layer != "TACET":
            raise ValueError("tacet lock_mode must use functional_layer='TACET'")
        object.__setattr__(self, "functional_layer", layer)

    @property
    def canonical_family(self) -> OrchestraFamily:
        return normalize_family(self.section)


@dataclass(frozen=True)
class BarRhythmGrid:
    """Single-bar rhythmic skeleton shared across all 8 orchestral families."""

    bar_index: int
    start_s: float
    end_s: float
    beats_per_bar: int = 4
    subdivision_feel: SubdivisionFeel = "straight_16"
    beat_times_s: tuple[float, ...] = ()
    swing_ratio: float = 0.50
    pulse_slots: tuple[int, ...] = ()
    kick_slots: tuple[int, ...] = ()
    backbeat_slots: tuple[int, ...] = ()
    hit_slots: tuple[int, ...] = ()
    syncopation_slots: tuple[int, ...] = ()
    anticipation_slots: tuple[int, ...] = ()
    cut_slots: tuple[int, ...] = ()
    breath_slots: tuple[int, ...] = ()
    micro_timing_ms: dict[int, float] = field(default_factory=dict)
    section_rules: dict[str, SectionRhythmRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.bar_index < 0:
            raise ValueError(f"bar_index must be >= 0, got {self.bar_index}")
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s)):
            raise ValueError("Bar start_s and end_s must be finite numbers.")
        if self.end_s <= self.start_s + 0.05:
            raise ValueError(f"Invalid bar span [{self.start_s}, {self.end_s}]")
        if not (0.45 <= float(self.swing_ratio) <= 0.72):
            raise ValueError(f"swing_ratio out of range [0.45, 0.72]: {self.swing_ratio}")

        n_slots = slots_per_bar_for_feel(self.subdivision_feel, self.beats_per_bar)

        for attr in (
            "pulse_slots",
            "kick_slots",
            "backbeat_slots",
            "hit_slots",
            "syncopation_slots",
            "anticipation_slots",
            "cut_slots",
            "breath_slots",
        ):
            normalized = _validate_slot_tuple(attr, getattr(self, attr), n_slots)
            object.__setattr__(self, attr, normalized)

        if self.beat_times_s:
            bt = tuple(float(x) for x in self.beat_times_s)
            if len(bt) != self.beats_per_bar:
                raise ValueError(
                    f"beat_times_s length {len(bt)} != beats_per_bar {self.beats_per_bar}"
                )
            for a, b in zip(bt, bt[1:]):
                if b <= a:
                    raise ValueError(f"beat_times_s must be strictly increasing: {bt}")
            if bt[0] < self.start_s - 0.05 or bt[-1] >= self.end_s:
                raise ValueError(
                    f"beat_times_s {bt} outside bar span [{self.start_s}, {self.end_s}]"
                )
            object.__setattr__(self, "beat_times_s", bt)

        clean_micro: dict[int, float] = {}
        for k, v in self.micro_timing_ms.items():
            slot = int(k)
            ms = float(v)
            if slot < 0 or slot >= n_slots:
                raise ValueError(f"micro_timing_ms slot {slot} out of range [0, {n_slots - 1}]")
            if not math.isfinite(ms) or abs(ms) > MAX_MICRO_TIMING_MS:
                raise ValueError(
                    f"micro_timing_ms[{slot}]={ms} exceeds +/-{MAX_MICRO_TIMING_MS} ms guard"
                )
            clean_micro[slot] = ms
        object.__setattr__(self, "micro_timing_ms", clean_micro)

        for sec, rule in self.section_rules.items():
            if sec not in VALID_SECTIONS:
                raise ValueError(f"Unknown section key in section_rules: '{sec}'")
            if normalize_family(sec) != rule.canonical_family:
                raise ValueError(
                    f"section_rules key '{sec}' ({normalize_family(sec)}) != "
                    f"rule.section '{rule.section}' ({rule.canonical_family})"
                )
            if rule.active_slots:
                _validate_slot_tuple(f"{sec}.active_slots", rule.active_slots, n_slots)

    @property
    def num_slots(self) -> int:
        return slots_per_bar_for_feel(self.subdivision_feel, self.beats_per_bar)

    @property
    def slots_per_beat(self) -> int:
        return 4 if self.subdivision_feel == "straight_16" else 3

    def rule_for(self, section: SectionName) -> SectionRhythmRule | None:
        """Lookup rule by exact name or canonical/legacy alias."""
        if section in self.section_rules:
            return self.section_rules[section]
        canon = normalize_family(section)
        if canon in self.section_rules:
            return self.section_rules[canon]
        for key, rule in self.section_rules.items():
            if normalize_family(key) == canon:
                return rule
        return None

    def canonical_rules(self) -> dict[OrchestraFamily, SectionRhythmRule]:
        """Return an 8-family rule map, defaulting omitted families to explicit tacet."""
        out: dict[OrchestraFamily, SectionRhythmRule] = {}
        for fam in ORCHESTRA_FAMILIES:
            rule = self.rule_for(fam)
            if rule is None:
                out[fam] = SectionRhythmRule(
                    section=fam,
                    lock_mode="tacet",
                    articulation="rest",
                    functional_layer="TACET",
                    role_name="tacet",
                )
            else:
                out[fam] = rule
        return out

    def _beat_anchors(self) -> tuple[float, ...]:
        if self.beat_times_s:
            return (*self.beat_times_s, self.end_s)
        dur = self.end_s - self.start_s
        step = dur / float(self.beats_per_bar)
        return tuple(self.start_s + i * step for i in range(self.beats_per_bar + 1))

    def slot_time_s(self, slot: int) -> float:
        """Compute exact wall-clock start time (seconds) for a sub-bar slot."""
        n_slots = self.num_slots
        if slot < 0 or slot > n_slots:
            raise ValueError(f"slot {slot} out of range [0, {n_slots}]")
        if slot == n_slots:
            return float(self.end_s)

        spb = self.slots_per_beat
        beat_idx = slot // spb
        sub_idx = slot % spb
        anchors = self._beat_anchors()
        b0 = anchors[beat_idx]
        b1 = anchors[beat_idx + 1]
        beat_dur = b1 - b0

        if self.subdivision_feel == "straight_16" and abs(self.swing_ratio - 0.50) > 1e-4:
            if sub_idx == 0:
                frac = 0.0
            elif sub_idx == 1:
                frac = 0.5 * self.swing_ratio
            elif sub_idx == 2:
                frac = self.swing_ratio
            else:
                frac = self.swing_ratio + 0.5 * (1.0 - self.swing_ratio)
        else:
            frac = sub_idx / float(spb)

        t = b0 + frac * beat_dur
        if slot in self.micro_timing_ms:
            t += self.micro_timing_ms[slot] / 1000.0
        return round(float(max(self.start_s, min(self.end_s - 0.005, t))), 4)

    def slot_beat(self, slot: int) -> float:
        """Return 1-indexed musical beat position (e.g. slot 14 in straight_16 -> beat 4.5)."""
        if slot < 0 or slot >= self.num_slots:
            raise ValueError(f"slot {slot} out of range [0, {self.num_slots - 1}]")
        return round(1.0 + (slot / float(self.slots_per_beat)), 4)

    def slot_step_s(self, slot: int) -> float:
        """Return nominal duration of a single subdivision slot at this position."""
        t0 = self.slot_time_s(slot)
        t1 = self.end_s if slot + 1 >= self.num_slots else self.slot_time_s(slot + 1)
        return max(MIN_EVENT_DUR_S, round(t1 - t0, 4))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BarRhythmGrid:
        raw_rules = data.get("section_rules", {})
        rules: dict[str, SectionRhythmRule] = {}
        for sec_key, r in raw_rules.items():
            rules[sec_key] = SectionRhythmRule(
                section=r["section"],
                lock_mode=r["lock_mode"],
                active_slots=tuple(int(s) for s in r.get("active_slots", ())),
                gate_ratio=float(r.get("gate_ratio", 0.72)),
                accent_vel=int(r.get("accent_vel", 112)),
                base_vel=int(r.get("base_vel", 86)),
                ghost_vel=int(r.get("ghost_vel", 58)),
                articulation=r.get("articulation", "marcato"),
                anticipation_shifts_chord=bool(r.get("anticipation_shifts_chord", True)),
                functional_layer=r.get("functional_layer"),
                role_name=str(r.get("role_name", "")),
            )
        micro = {int(k): float(v) for k, v in data.get("micro_timing_ms", {}).items()}
        return cls(
            bar_index=int(data["bar_index"]),
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            beats_per_bar=int(data.get("beats_per_bar", 4)),
            subdivision_feel=data.get("subdivision_feel", "straight_16"),
            beat_times_s=tuple(float(x) for x in data.get("beat_times_s", ())),
            swing_ratio=float(data.get("swing_ratio", 0.50)),
            pulse_slots=tuple(int(x) for x in data.get("pulse_slots", ())),
            kick_slots=tuple(int(x) for x in data.get("kick_slots", ())),
            backbeat_slots=tuple(int(x) for x in data.get("backbeat_slots", ())),
            hit_slots=tuple(int(x) for x in data.get("hit_slots", ())),
            syncopation_slots=tuple(int(x) for x in data.get("syncopation_slots", ())),
            anticipation_slots=tuple(int(x) for x in data.get("anticipation_slots", ())),
            cut_slots=tuple(int(x) for x in data.get("cut_slots", ())),
            breath_slots=tuple(int(x) for x in data.get("breath_slots", ())),
            micro_timing_ms=micro,
            section_rules=rules,
        )


@dataclass(frozen=True)
class AntiCasioViolation:
    """Formal witness emitted when an 8-family bar violates orchestral layering rules."""

    code: str
    bar_index: int
    families: tuple[OrchestraFamily, ...]
    detail: str


def validate_anti_casio_clone(
    grid: BarRhythmGrid,
    *,
    vocal_active: bool = False,
    allow_full_tutti: bool = False,
) -> list[AntiCasioViolation]:
    """Verify the 5 Anti-Casio-Clone orchestral layering invariants on an 8-family bar.

    Invariants enforced:
      1. `AC1_MAX_SUSTAIN_BED`: at most 2 pitched families may sustain (`legato`/`sustain`/`swell`)
         simultaneously (eliminates 6-section wall-of-mud chord blocks).
      2. `AC2_FOREGROUND_EXCLUSIVITY`: when `vocal_active=True`, 0 instrumental families may take
         `FOREGROUND`; otherwise at most 1 family may take `FOREGROUND`.
      3. `AC3_COUNTER_LINE_LIMIT`: at most 1 family may take `COUNTER_LINE`, and when `vocal_active`
         is True with known `breath_slots`, its active slots must stay inside `breath_slots`.
      4. `AC4_BREATHING_ORCHESTRATION`: unless `allow_full_tutti=True` (`shout_tutti`), at least
         1 of the 8 families must rest (`TACET`).
      5. `AC5_POCKET_DIVERSITY`: at most 2 pitched families may share the exact same
         `(lock_mode, derived_slots, articulation)` tuple.
    """
    rules = grid.canonical_rules()
    violations: list[AntiCasioViolation] = []

    sustain_fams = tuple(
        fam
        for fam, r in rules.items()
        if fam != "drums" and r.lock_mode != "tacet" and r.articulation in SUSTAIN_ARTICULATIONS
    )
    if len(sustain_fams) > MAX_SUSTAIN_FAMILIES:
        violations.append(
            AntiCasioViolation(
                code="AC1_MAX_SUSTAIN_BED",
                bar_index=grid.bar_index,
                families=sustain_fams,
                detail=(
                    f"{len(sustain_fams)} families in sustained/legato pad "
                    f"({sustain_fams}) > max {MAX_SUSTAIN_FAMILIES}"
                ),
            )
        )

    fg_fams = tuple(fam for fam, r in rules.items() if r.functional_layer == "FOREGROUND")
    max_fg = 0 if vocal_active else 1
    if len(fg_fams) > max_fg:
        violations.append(
            AntiCasioViolation(
                code="AC2_FOREGROUND_EXCLUSIVITY",
                bar_index=grid.bar_index,
                families=fg_fams,
                detail=(
                    f"Foreground claimed by {fg_fams} (vocal_active={vocal_active}, max={max_fg})"
                ),
            )
        )

    counter_fams = tuple(fam for fam, r in rules.items() if r.functional_layer == "COUNTER_LINE")
    if len(counter_fams) > 1:
        violations.append(
            AntiCasioViolation(
                code="AC3_COUNTER_LINE_LIMIT",
                bar_index=grid.bar_index,
                families=counter_fams,
                detail=f"Multiple families competing in COUNTER_LINE: {counter_fams}",
            )
        )
    elif len(counter_fams) == 1 and vocal_active and grid.breath_slots:
        cfam = counter_fams[0]
        cslots = set(_derive_section_slots(grid, rules[cfam]))
        outside = sorted(cslots - set(grid.breath_slots))
        if outside:
            violations.append(
                AntiCasioViolation(
                    code="AC3_COUNTER_VOCAL_CLASH",
                    bar_index=grid.bar_index,
                    families=(cfam,),
                    detail=(
                        f"{cfam} COUNTER_LINE fires on active vocal slots {outside} "
                        f"outside breath_slots {grid.breath_slots}"
                    ),
                )
            )

    tacet_fams = tuple(fam for fam, r in rules.items() if r.lock_mode == "tacet")
    if not allow_full_tutti and len(tacet_fams) < 1:
        violations.append(
            AntiCasioViolation(
                code="AC4_BREATHING_ORCHESTRATION",
                bar_index=grid.bar_index,
                families=ORCHESTRA_FAMILIES,
                detail="All 8 families active simultaneously outside shout_tutti climax",
            )
        )

    signature_groups: dict[tuple[str, tuple[int, ...], str], list[OrchestraFamily]] = {}
    for fam, r in rules.items():
        if fam == "drums" or r.lock_mode == "tacet":
            continue
        sig = (r.lock_mode, _derive_section_slots(grid, r), r.articulation)
        signature_groups.setdefault(sig, []).append(fam)

    for (lmode, slots, art), fams in signature_groups.items():
        if len(fams) > MAX_IDENTICAL_PITCHED_POCKETS:
            violations.append(
                AntiCasioViolation(
                    code="AC5_CASIO_CLONE_POCKET",
                    bar_index=grid.bar_index,
                    families=tuple(fams),
                    detail=(
                        f"{len(fams)} pitched families cloned identical pocket "
                        f"({lmode}, art={art}, slots={slots}): {fams}"
                    ),
                )
            )

    return violations


@dataclass(frozen=True)
class RhythmicEvent:
    """Realized sub-bar event aligned to the ensemble pocket."""

    section: SectionName
    bar_index: int
    slot: int
    beat: float
    start_s: float
    end_s: float
    velocity: int
    articulation: ArticulationHint
    is_accent: bool = False
    is_anticipation: bool = False
    is_cut: bool = False
    drum_voice_hint: str | None = None
    arpeggio_step: int = 0
    functional_layer: FunctionalLayer = "RHYTHMIC_ENGINE"
    role_name: str = ""


def _derive_section_slots(grid: BarRhythmGrid, rule: SectionRhythmRule) -> tuple[int, ...]:
    """Resolve active slots for a section from explicit override or shared skeleton."""
    if rule.lock_mode == "tacet":
        return ()
    if rule.active_slots:
        return tuple(sorted(set(rule.active_slots)))

    mode = rule.lock_mode
    if mode == "kick_lock":
        combined = set(grid.kick_slots) | set(grid.anticipation_slots)
        if not combined:
            combined = set(grid.hit_slots) or {0}
        return tuple(sorted(combined))

    if mode == "backbeat_punch":
        combined = (
            set(grid.hit_slots)
            | set(grid.backbeat_slots)
            | set(grid.syncopation_slots)
            | set(grid.anticipation_slots)
        )
        return tuple(sorted(combined))

    if mode == "unison_hit_lock":
        combined = set(grid.hit_slots) | set(grid.anticipation_slots)
        if not combined:
            combined = set(grid.kick_slots) | set(grid.backbeat_slots)
        return tuple(sorted(combined))

    if mode == "arpeggio_pulse":
        if grid.pulse_slots:
            return grid.pulse_slots
        step = 2 if grid.subdivision_feel == "straight_16" else 1
        return tuple(range(0, grid.num_slots, step))

    if mode == "counter_offbeat":
        if grid.breath_slots:
            off = [s for s in grid.breath_slots if s % 2 == 0 or s in grid.syncopation_slots]
            if off:
                return tuple(sorted(off[:4]))
            return tuple(sorted(grid.breath_slots[:3]))
        if grid.syncopation_slots:
            return tuple(sorted(set(grid.syncopation_slots) | set(grid.anticipation_slots)))
        return ()

    if mode == "swell_into_hit":
        anchors = set(grid.hit_slots) | set(grid.anticipation_slots)
        return tuple(sorted(anchors)) if anchors else (0,)

    if mode == "hard_cut":
        anchors = set(grid.hit_slots) or {0}
        if grid.cut_slots:
            first_cut = min(grid.cut_slots)
            anchors = {s for s in anchors if s < first_cut}
        return tuple(sorted(anchors))

    if mode == "pickup_roll_march":
        return tuple(range(grid.num_slots))

    raise ValueError(f"Unhandled lock_mode: '{mode}'")


def _drum_hint_for_slot(grid: BarRhythmGrid, slot: int, mode: LockMode) -> str:
    if mode == "pickup_roll_march":
        return "tom_march" if slot % grid.slots_per_beat == 0 else "snare_pickup"
    if slot in grid.anticipation_slots:
        return "crash_accent" if slot in grid.hit_slots else "kick"
    if slot in grid.backbeat_slots:
        return "snare_backbeat"
    if slot in grid.kick_slots:
        return "kick"
    if slot in grid.hit_slots or slot in grid.syncopation_slots:
        return "crash_accent"
    return "hihat_pulse"


def realize_bar_events(
    grid: BarRhythmGrid,
    section: SectionName,
) -> list[RhythmicEvent]:
    """Expand one shared `BarRhythmGrid` into timed events for a single family/section."""
    rule = grid.rule_for(section)
    canon = normalize_family(section)
    if rule is None or rule.lock_mode == "tacet":
        return [
            RhythmicEvent(
                section=section,
                bar_index=grid.bar_index,
                slot=0,
                beat=1.0,
                start_s=grid.start_s,
                end_s=grid.end_s,
                velocity=1,
                articulation="rest",
                is_cut=True,
                functional_layer="TACET",
                role_name="tacet",
            )
        ]

    raw_slots = _derive_section_slots(grid, rule)
    if not raw_slots:
        return [
            RhythmicEvent(
                section=section,
                bar_index=grid.bar_index,
                slot=0,
                beat=1.0,
                start_s=grid.start_s,
                end_s=grid.end_s,
                velocity=1,
                articulation="rest",
                is_cut=True,
                functional_layer="TACET",
                role_name="tacet",
            )
        ]

    cut_set = set(grid.cut_slots)
    filtered_slots = [
        s for s in raw_slots if (s not in cut_set or (canon == "drums" and s in grid.kick_slots))
    ]

    cut_times = sorted(grid.slot_time_s(c) for c in grid.cut_slots)
    events: list[RhythmicEvent] = []
    accent_set = (
        set(grid.hit_slots)
        | set(grid.backbeat_slots)
        | set(grid.anticipation_slots)
        | set(grid.syncopation_slots)
    )

    for idx, slot in enumerate(filtered_slots):
        t0 = grid.slot_time_s(slot)
        next_slot_t = (
            grid.slot_time_s(filtered_slots[idx + 1])
            if idx + 1 < len(filtered_slots)
            else grid.end_s
        )
        cut_ceiling = next((ct for ct in cut_times if ct > t0 + 0.005), grid.end_s)
        hard_limit = min(next_slot_t, cut_ceiling)

        span = max(MIN_EVENT_DUR_S, hard_limit - t0)
        is_cut_bounded = cut_ceiling <= next_slot_t and cut_ceiling < grid.end_s
        eff_gate = rule.gate_ratio
        if slot in grid.syncopation_slots and rule.articulation in (
            "staccato",
            "staccatissimo",
            "marcato",
        ):
            eff_gate = min(eff_gate, 0.55)
        if rule.lock_mode == "swell_into_hit":
            eff_gate = max(eff_gate, 0.92)

        dur = max(MIN_EVENT_DUR_S, span * eff_gate)
        max_end = max(t0 + MIN_EVENT_DUR_S, hard_limit - MIN_EVENT_GAP_S)
        t1 = round(min(t0 + dur, max_end, grid.end_s), 4)
        if t1 <= t0 + 0.01:
            t1 = round(min(grid.end_s, t0 + MIN_EVENT_DUR_S), 4)

        is_antic = slot in grid.anticipation_slots and rule.anticipation_shifts_chord
        is_accent = slot in accent_set or (slot == 0 and rule.lock_mode != "arpeggio_pulse")
        if is_accent:
            vel = rule.accent_vel
        elif slot % grid.slots_per_beat == 0:
            vel = rule.base_vel
        else:
            vel = rule.ghost_vel

        art = rule.articulation
        if is_cut_bounded and art in ("sustain", "legato", "swell"):
            art = "marcato"
        if slot in grid.syncopation_slots and canon in ("brass_lead", "brass_harm", "woodwinds_sax"):
            art = "staccato" if art == "marcato" else art

        drum_hint = _drum_hint_for_slot(grid, slot, rule.lock_mode) if canon == "drums" else None
        events.append(
            RhythmicEvent(
                section=section,
                bar_index=grid.bar_index,
                slot=slot,
                beat=grid.slot_beat(slot),
                start_s=t0,
                end_s=t1,
                velocity=vel,
                articulation=art,
                is_accent=is_accent,
                is_anticipation=is_antic,
                is_cut=False,
                drum_voice_hint=drum_hint,
                arpeggio_step=idx,
                functional_layer=rule.functional_layer or "RHYTHMIC_ENGINE",
                role_name=rule.role_name,
            )
        )

    for c_slot in grid.cut_slots:
        c_t0 = grid.slot_time_s(c_slot)
        next_after = next(
            (grid.slot_time_s(s) for s in filtered_slots if grid.slot_time_s(s) > c_t0 + 0.01),
            grid.end_s,
        )
        if next_after > c_t0 + 0.02:
            events.append(
                RhythmicEvent(
                    section=section,
                    bar_index=grid.bar_index,
                    slot=c_slot,
                    beat=grid.slot_beat(c_slot),
                    start_s=c_t0,
                    end_s=round(next_after, 4),
                    velocity=1,
                    articulation="rest",
                    is_cut=True,
                    drum_voice_hint="choke" if canon == "drums" else None,
                    functional_layer="TACET",
                    role_name="hard_cut_rest",
                )
            )

    events.sort(key=lambda e: (e.start_s, 0 if e.is_cut else 1))
    return events


@dataclass(frozen=True)
class EnsembleRhythmPlan:
    """Multi-bar shared rhythmic skeleton across all 8 orchestral families."""

    track_id: str
    bars: tuple[BarRhythmGrid, ...]

    def __post_init__(self) -> None:
        if not self.bars:
            raise ValueError("EnsembleRhythmPlan requires at least one BarRhythmGrid.")
        for prev, nxt in zip(self.bars, self.bars[1:]):
            if nxt.start_s < prev.end_s - 0.01:
                raise ValueError(
                    f"Overlapping bars in EnsembleRhythmPlan: "
                    f"bar {prev.bar_index} ends {prev.end_s} > bar {nxt.bar_index} starts {nxt.start_s}"
                )

    def realize_section(self, section: SectionName) -> list[RhythmicEvent]:
        out: list[RhythmicEvent] = []
        for bar in self.bars:
            out.extend(realize_bar_events(bar, section))
        return out

    def realize_all(self) -> dict[OrchestraFamily, list[RhythmicEvent]]:
        return {fam: self.realize_section(fam) for fam in ORCHESTRA_FAMILIES}

    def verify_joint_pocket(self, tolerance_s: float = 0.002) -> list[str]:
        """Verify that families sharing hit/anticipation slots land on the same millisecond."""
        violations: list[str] = []
        for bar in self.bars:
            for key_slot in sorted(set(bar.hit_slots) | set(bar.anticipation_slots)):
                expected = bar.slot_time_s(key_slot)
                for sec in bar.section_rules:
                    evs = [e for e in realize_bar_events(bar, sec) if not e.is_cut and e.slot == key_slot]
                    for e in evs:
                        if abs(e.start_s - expected) > tolerance_s:
                            violations.append(
                                f"bar {bar.bar_index} slot {key_slot} sec {sec}: "
                                f"{e.start_s:.4f}s != expected {expected:.4f}s"
                            )
        return violations


def realize_section_to_score_events(
    events: Sequence[RhythmicEvent],
    voicing_resolver: Any,
    section_players: Sequence[tuple[str, str]],
    arpeggio_pattern: Literal["up", "up_down", "broken_root_first"] = "up_down",
) -> tuple[list[ScoreNote], list[ScoreRest]]:
    """Convert `RhythmicEvent` stream into formal `ScoreNote` + `ScoreRest` events."""
    notes: list[ScoreNote] = []
    rests: list[ScoreRest] = []

    for ev in events:
        if ev.is_cut or ev.articulation == "rest":
            for pid, inst in section_players:
                rests.append(
                    ScoreRest(
                        player_id=pid,
                        instrument=inst,
                        start_s=ev.start_s,
                        end_s=ev.end_s,
                        bar=ev.bar_index,
                        beat=ev.beat,
                    )
                )
            continue

        voices = list(voicing_resolver(ev.bar_index, ev.is_anticipation, ev.start_s))
        if not voices:
            for pid, inst in section_players:
                rests.append(
                    ScoreRest(
                        player_id=pid,
                        instrument=inst,
                        start_s=ev.start_s,
                        end_s=ev.end_s,
                        bar=ev.bar_index,
                        beat=ev.beat,
                    )
                )
            continue

        art_map = {
            "staccatissimo": "staccato",
            "spiccato": "staccato",
            "arpeggio": "legato",
            "swell": "sustain",
        }
        score_art = art_map.get(ev.articulation, ev.articulation)

        if ev.articulation == "arpeggio" and len(voices) > 1:
            ordered = sorted(voices, key=lambda v: v[2])
            if arpeggio_pattern == "up_down" and len(ordered) >= 3:
                cycle = ordered + list(reversed(ordered[1:-1]))
            elif arpeggio_pattern == "broken_root_first" and len(ordered) >= 3:
                cycle = [ordered[0], ordered[2], ordered[1], *ordered[3:]]
            else:
                cycle = ordered
            chosen = [cycle[ev.arpeggio_step % len(cycle)]]
        else:
            chosen = voices

        for pid, inst, pitch, role in chosen:
            notes.append(
                ScoreNote(
                    player_id=pid,
                    instrument=inst,
                    start_s=ev.start_s,
                    end_s=ev.end_s,
                    bar=ev.bar_index,
                    beat=ev.beat,
                    midi_pitch=int(pitch),
                    velocity=ev.velocity,
                    role=role,
                    articulation=score_art,
                    sample_transpose_st=0.0,
                )
            )

    return notes, rests


def make_ballad_arpeggio_bar(
    bar_index: int,
    start_s: float,
    end_s: float,
    beat_times_s: Sequence[float] = (),
    breath_slots: Sequence[int] = (),
    strings_mode: Literal["swell_into_hit", "arpeggio_pulse"] = "swell_into_hit",
    include_woodwind_counter: bool = False,
) -> BarRhythmGrid:
    """Create an 8-family ballad bar with 8th-note harp/guitar pulse, strings bed, and optional breath counter."""
    pulse = (0, 2, 4, 6, 8, 10, 12, 14)
    clean_breaths = tuple(breath_slots)
    ww_rule = (
        SectionRhythmRule(
            "woodwinds_sax",
            "counter_offbeat",
            active_slots=tuple(s for s in clean_breaths if s % 2 == 0)[:3],
            gate_ratio=0.82,
            accent_vel=72,
            base_vel=64,
            ghost_vel=54,
            articulation="legato" if strings_mode == "arpeggio_pulse" else "staccato",
            functional_layer="COUNTER_LINE",
            role_name="vocal_counter_fill",
        )
        if include_woodwind_counter and clean_breaths
        else SectionRhythmRule(
            "woodwinds_sax",
            "tacet",
            articulation="rest",
            functional_layer="TACET",
            role_name="tacet",
        )
    )
    return BarRhythmGrid(
        bar_index=bar_index,
        start_s=start_s,
        end_s=end_s,
        subdivision_feel="straight_16",
        beat_times_s=tuple(beat_times_s),
        pulse_slots=pulse,
        hit_slots=(0,),
        breath_slots=clean_breaths,
        section_rules={
            "drums": SectionRhythmRule(
                "drums", "tacet", articulation="rest", functional_layer="TACET", role_name="tacet"
            ),
            "bass_low": SectionRhythmRule(
                "bass_low", "tacet", articulation="rest", functional_layer="TACET", role_name="tacet"
            ),
            "brass_lead": SectionRhythmRule(
                "brass_lead", "tacet", articulation="rest", functional_layer="TACET", role_name="tacet"
            ),
            "brass_harm": SectionRhythmRule(
                "brass_harm",
                "swell_into_hit",
                active_slots=(0,),
                gate_ratio=0.92,
                accent_vel=68,
                base_vel=60,
                ghost_vel=50,
                articulation="swell",
                functional_layer="HARMONIC_BED",
                role_name="warm_swell",
            ),
            "guitar_keys": SectionRhythmRule(
                "guitar_keys",
                "arpeggio_pulse",
                active_slots=pulse,
                gate_ratio=0.88,
                accent_vel=78,
                base_vel=68,
                ghost_vel=56,
                articulation="arpeggio",
                functional_layer="RHYTHMIC_ENGINE",
                role_name="arpeggio_pulse",
            ),
            "strings_high": SectionRhythmRule(
                "strings_high",
                strings_mode,
                active_slots=pulse if strings_mode == "arpeggio_pulse" else (0,),
                gate_ratio=0.94 if strings_mode == "swell_into_hit" else 0.78,
                accent_vel=76,
                base_vel=64,
                ghost_vel=54,
                articulation="legato" if strings_mode == "swell_into_hit" else "spiccato",
                functional_layer="HARMONIC_BED" if strings_mode == "swell_into_hit" else "RHYTHMIC_ENGINE",
                role_name="legato_bed" if strings_mode == "swell_into_hit" else "spiccato_ostinato",
            ),
            "strings_low": SectionRhythmRule(
                "strings_low",
                "tacet",
                articulation="rest",
                functional_layer="TACET",
                role_name="tacet",
            ),
            "woodwinds_sax": ww_rule,
        },
    )


def make_dci_pickup_bar(
    bar_index: int,
    start_s: float,
    end_s: float,
    feel: SubdivisionFeel = "triplet_12",
    beat_times_s: Sequence[float] = (),
) -> BarRhythmGrid:
    """Create a solo DCI percussion pickup bar (snare + tonal bass march, all 7 pitched families tacet)."""
    n_slots = slots_per_bar_for_feel(feel, 4)
    spb = 4 if feel == "straight_16" else 3
    march_accents = tuple(range(0, n_slots, spb))
    rules: dict[str, SectionRhythmRule] = {
        "drums": SectionRhythmRule(
            "drums",
            "pickup_roll_march",
            active_slots=tuple(range(n_slots)),
            gate_ratio=0.65,
            accent_vel=118,
            base_vel=98,
            ghost_vel=78,
            articulation="marcato",
            functional_layer="RHYTHMIC_ENGINE",
            role_name="dci_battery_feature",
        )
    }
    for fam in ORCHESTRA_FAMILIES:
        if fam != "drums":
            rules[fam] = SectionRhythmRule(
                fam, "tacet", articulation="rest", functional_layer="TACET", role_name="tacet"
            )
    return BarRhythmGrid(
        bar_index=bar_index,
        start_s=start_s,
        end_s=end_s,
        subdivision_feel=feel,
        beat_times_s=tuple(beat_times_s),
        kick_slots=march_accents,
        hit_slots=march_accents,
        section_rules=rules,
    )


def make_fanfare_syncopated_bar(
    bar_index: int,
    start_s: float,
    end_s: float,
    beat_times_s: Sequence[float] = (),
    kick_slots: Sequence[int] = (0, 14),
    backbeat_slots: Sequence[int] = (8,),
    hit_slots: Sequence[int] = (0, 8),
    syncopation_slots: Sequence[int] = (5,),
    anticipation_slots: Sequence[int] = (14,),
    cut_slots: Sequence[int] = (),
    micro_timing_ms: Mapping[int, float] | None = None,
    enable_strings_spiccato: bool = False,
) -> BarRhythmGrid:
    """Create an 8-family syncopated fanfare bar that strictly obeys `validate_anti_casio_clone()`.

    Notice the idiomatic orchestral separation (zero Casio-cloning!):
      - `drums`: kick + backbeat + anticipation pocket,
      - `bass_low`: short `staccato` locked strictly to `kick_slots | anticipation_slots`,
      - `brass_lead`: sharp `staccatissimo` punches on `hit + backbeat + syncopation + anticipation`,
      - `brass_harm`: broader `marcato` shell punches on `hit + backbeat + anticipation` (no extra clutter),
      - `guitar_keys`: crisp `unison_hit_lock` accents on `hit + anticipation`,
      - `strings_low`: driving `spiccato` on beats `(0, 4, 8, 12)` + anticipation,
      - `strings_high` & `woodwinds_sax`: `tacet` by default in heavy DCI brass fanfare so they never muddy the brass!
    """
    lead_brass_slots = tuple(
        sorted(set(hit_slots) | set(backbeat_slots) | set(syncopation_slots) | set(anticipation_slots))
    )
    harm_brass_slots = tuple(sorted(set(hit_slots) | set(backbeat_slots) | set(anticipation_slots)))
    bass_slots = tuple(sorted(set(kick_slots) | set(anticipation_slots)))
    drum_slots = tuple(
        sorted(set(kick_slots) | set(backbeat_slots) | set(hit_slots) | set(anticipation_slots))
    )
    low_strings_slots = tuple(sorted({0, 4, 8, 12} | set(anticipation_slots)))
    strings_pulse = (0, 2, 4, 6, 8, 10, 12, 14)

    return BarRhythmGrid(
        bar_index=bar_index,
        start_s=start_s,
        end_s=end_s,
        subdivision_feel="straight_16",
        beat_times_s=tuple(beat_times_s),
        pulse_slots=strings_pulse,
        kick_slots=tuple(kick_slots),
        backbeat_slots=tuple(backbeat_slots),
        hit_slots=tuple(hit_slots),
        syncopation_slots=tuple(syncopation_slots),
        anticipation_slots=tuple(anticipation_slots),
        cut_slots=tuple(cut_slots),
        micro_timing_ms=dict(micro_timing_ms or {}),
        section_rules={
            "drums": SectionRhythmRule(
                "drums",
                "kick_lock",
                active_slots=drum_slots,
                gate_ratio=0.55,
                accent_vel=122,
                base_vel=104,
                ghost_vel=78,
                articulation="marcato",
                functional_layer="RHYTHMIC_ENGINE",
                role_name="fanfare_hits",
            ),
            "bass_low": SectionRhythmRule(
                "bass_low",
                "kick_lock",
                active_slots=bass_slots,
                gate_ratio=0.74,
                accent_vel=116,
                base_vel=102,
                ghost_vel=86,
                articulation="staccato",
                functional_layer="RHYTHMIC_ENGINE",
                role_name="kick_lock_stacc",
            ),
            "brass_lead": SectionRhythmRule(
                "brass_lead",
                "backbeat_punch",
                active_slots=lead_brass_slots,
                gate_ratio=0.56,
                accent_vel=120,
                base_vel=106,
                ghost_vel=92,
                articulation="staccatissimo",
                functional_layer="FOREGROUND",
                role_name="staccato_hit",
            ),
            "brass_harm": SectionRhythmRule(
                "brass_harm",
                "unison_hit_lock",
                active_slots=harm_brass_slots,
                gate_ratio=0.72,
                accent_vel=114,
                base_vel=100,
                ghost_vel=88,
                articulation="marcato",
                functional_layer="HARMONIC_BED",
                role_name="punch_shell",
            ),
            "guitar_keys": SectionRhythmRule(
                "guitar_keys",
                "unison_hit_lock",
                active_slots=tuple(sorted(set(hit_slots) | set(anticipation_slots))),
                gate_ratio=0.58,
                accent_vel=102,
                base_vel=88,
                ghost_vel=74,
                articulation="staccato",
                functional_layer="RHYTHMIC_ENGINE",
                role_name="drive_chops",
            ),
            "strings_low": SectionRhythmRule(
                "strings_low",
                "arpeggio_pulse",
                active_slots=low_strings_slots,
                gate_ratio=0.60,
                accent_vel=106,
                base_vel=92,
                ghost_vel=80,
                articulation="spiccato",
                functional_layer="RHYTHMIC_ENGINE",
                role_name="spiccato_drive",
            ),
            "strings_high": (
                SectionRhythmRule(
                    "strings_high",
                    "arpeggio_pulse",
                    active_slots=strings_pulse,
                    gate_ratio=0.58,
                    accent_vel=106,
                    base_vel=92,
                    ghost_vel=80,
                    articulation="spiccato",
                    functional_layer="RHYTHMIC_ENGINE",
                    role_name="spiccato_ostinato",
                )
                if enable_strings_spiccato
                else SectionRhythmRule(
                    "strings_high",
                    "tacet",
                    articulation="rest",
                    functional_layer="TACET",
                    role_name="tacet",
                )
            ),
            "woodwinds_sax": SectionRhythmRule(
                "woodwinds_sax",
                "tacet",
                articulation="rest",
                functional_layer="TACET",
                role_name="tacet",
            ),
        },
    )


def grid_from_ear_bar(
    bar: Any,
    profile: str = "vocal_support",
    next_bar_energy_jump_db: float = 0.0,
) -> BarRhythmGrid:
    """Build a baseline 8-family `BarRhythmGrid` from an `ear_v2.BarDramaturgy` object or dict."""
    get = (
        (lambda k, d=None: bar.get(k, d))
        if isinstance(bar, Mapping)
        else (lambda k, d=None: getattr(bar, k, d))
    )

    bar_index = int(get("bar_index", 0))
    start_s = float(get("start_s", 0.0))
    end_s = float(get("end_s", start_s + 2.0))
    beat_times = tuple(float(x) for x in (get("beat_times_s") or ()))
    if len(beat_times) != 4:
        beat_times = ()

    raw_ens = get("ensemble_hit_slots") or ()
    ens_slots = tuple(
        sorted(
            {
                int(h["slot"])
                for h in raw_ens
                if isinstance(h, Mapping) and float(h.get("strength", 0.0)) >= 0.30
            }
        )
    )
    bass_slots = tuple(sorted({int(s) for s in (get("bass_onset_slots") or ())}))
    breath_slots = tuple(sorted({int(s) for s in (get("vocal_breath_slots") or ())}))

    antic: list[int] = []
    if 14 in bass_slots or 14 in ens_slots or (15 in ens_slots and next_bar_energy_jump_db >= 2.0):
        antic.append(14)

    cuts: list[int] = []
    if bool(get("stop_candidate", False)) and float(get("silence_window_beats", 0.0)) >= 0.8:
        last_hit = max(ens_slots, default=0)
        cut_slot = min(15, max(4, last_hit + 2))
        cuts.append(cut_slot)

    bass_level = str(get("bass_level", "absent"))
    if bass_level == "absent" and profile in ("vocal_support", "ballad_chorale"):
        return make_ballad_arpeggio_bar(
            bar_index=bar_index,
            start_s=start_s,
            end_s=end_s,
            beat_times_s=beat_times,
            breath_slots=breath_slots,
            include_woodwind_counter=bool(breath_slots),
        )

    sync_slots = tuple(s for s in ens_slots if s % 4 != 0 and s not in antic)
    down_hits = tuple(s for s in ens_slots if s % 4 == 0) or (0,)
    backbeat = (8,) if float(get("bpm", 120.0)) >= 132.0 else (4, 12)
    kicks = bass_slots or (0,)

    grid = make_fanfare_syncopated_bar(
        bar_index=bar_index,
        start_s=start_s,
        end_s=end_s,
        beat_times_s=beat_times,
        kick_slots=kicks,
        backbeat_slots=backbeat,
        hit_slots=down_hits,
        syncopation_slots=sync_slots,
        anticipation_slots=tuple(antic),
        cut_slots=tuple(cuts),
    )
    if bool(get("vocal_active", False)):
        # When vocals are active, demote brass_lead from FOREGROUND to RHYTHMIC_ENGINE stabs.
        updated = dict(grid.section_rules)
        lead_rule = updated["brass_lead"]
        updated["brass_lead"] = SectionRhythmRule(
            section="brass_lead",
            lock_mode="unison_hit_lock",
            active_slots=down_hits,
            gate_ratio=lead_rule.gate_ratio,
            accent_vel=104,
            base_vel=92,
            ghost_vel=78,
            articulation="staccatissimo",
            functional_layer="RHYTHMIC_ENGINE",
            role_name="staccato_hit",
        )
        grid = BarRhythmGrid(
            **{
                **grid.to_dict(),
                "section_rules": updated,
            }
        )
    return grid
