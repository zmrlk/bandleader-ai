"""Typed contract for the 8-family Orchestral Arranger Brain (`arranger_s1`).

Defines:
  1. `BarEarContext`: exact 26-field per-bar input contract from Global Functional Ear + NMF Drums.
  2. `SelfBandState`: causal previous-bar state of our own 8 orchestral families (prevents live
     microphone feedback cascades and tracks wind breath budgets against `rules.json`).
  3. `FAMILY_ROLE_SPECS` & `FAMILY_ROLES`: idiomatic orchestral roles across all 8 families,
     each carrying its `FunctionalLayer`, `LockMode`, `ArticulationHint`, `gate_ratio`, and
     ready-to-use `sine_preset_hint` for the multi-articulation SINE Orchestrator.
     Index 0 of every family is unconditionally `"tacet"` (`Rest in Legal`).
  4. `EnsembleIntent`: validated joint 8-family bar decision + `BarRhythmGrid`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping

from bandleader.music_kernel.rhythm_grid import (
    ORCHESTRA_FAMILIES,
    ArticulationHint,
    BarRhythmGrid,
    FunctionalLayer,
    LockMode,
    OrchestraFamily,
)

VocalContour = Literal["rising", "falling", "held", "silent"]
EnsembleInteraction = Literal[
    "unison_hit_lock",
    "fill_brass_gap",
    "rest_on_brass_cut",
    "support_pocket",
]
CC11ArcTarget = Literal["swell_in", "hold", "pull_back", "cut"]
ProfileName = Literal[
    "vocal_support",
    "ballad_chorale",
    "fanfare_unison",
    "shout_tutti",
    "solo_feature",
]

VALID_VOCAL_CONTOURS: tuple[VocalContour, ...] = ("rising", "falling", "held", "silent")
VALID_INTERACTIONS: tuple[EnsembleInteraction, ...] = (
    "unison_hit_lock",
    "fill_brass_gap",
    "rest_on_brass_cut",
    "support_pocket",
)
VALID_CC11_ARCS: tuple[CC11ArcTarget, ...] = ("swell_in", "hold", "pull_back", "cut")
VALID_PROFILES: tuple[ProfileName, ...] = (
    "vocal_support",
    "ballad_chorale",
    "fanfare_unison",
    "shout_tutti",
    "solo_feature",
)

WIND_FAMILIES: frozenset[OrchestraFamily] = frozenset(
    {"brass_lead", "brass_harm", "woodwinds_sax"}
)
# Conservative continuous wind phrase ceiling (< min max_phrase_s 6.5-7.5s in rules.json).
MAX_CONTINUOUS_WIND_S = 6.2


@dataclass(frozen=True)
class RoleSpec:
    """Idiomatic orchestral role metadata bound to a canonical family."""

    family: OrchestraFamily
    role: str
    layer: FunctionalLayer
    lock_mode: LockMode
    articulation: ArticulationHint
    gate_ratio: float
    sine_preset_hint: str
    is_continuous_wind: bool = False


FAMILY_ROLE_SPECS: dict[OrchestraFamily, tuple[RoleSpec, ...]] = {
    "drums": (
        RoleSpec("drums", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("drums", "halftime_pocket", "RHYTHMIC_ENGINE", "kick_lock", "marcato", 0.58, "dynamo_kit_halftime"),
        RoleSpec("drums", "tight_16th_groove", "RHYTHMIC_ENGINE", "kick_lock", "staccato", 0.48, "dynamo_kit_tight"),
        RoleSpec("drums", "fanfare_hits", "RHYTHMIC_ENGINE", "backbeat_punch", "marcato", 0.62, "dynamo_dci_fanfare"),
        RoleSpec("drums", "dci_battery_feature", "RHYTHMIC_ENGINE", "pickup_roll_march", "marcato", 0.60, "dynamo_dci_battery"),
        RoleSpec("drums", "fill_turnaround", "RHYTHMIC_ENGINE", "backbeat_punch", "marcato", 0.55, "dynamo_kit_fill"),
    ),
    "bass_low": (
        RoleSpec("bass_low", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("bass_low", "sub_pedal", "HARMONIC_BED", "swell_into_hit", "sustain", 0.94, "berlin_basses"),
        RoleSpec("bass_low", "kick_lock_stacc", "RHYTHMIC_ENGINE", "kick_lock", "staccato", 0.72, "berlin_basses_spicc+berlin_tuba_short"),
        RoleSpec("bass_low", "walking_line", "RHYTHMIC_ENGINE", "arpeggio_pulse", "spiccato", 0.78, "berlin_basses_spicc"),
        RoleSpec("bass_low", "brass_unison_riff", "RHYTHMIC_ENGINE", "unison_hit_lock", "marcato", 0.68, "berlin_tuba_short+berlin_basses_spicc"),
    ),
    "guitar_keys": (
        RoleSpec("guitar_keys", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("guitar_keys", "arpeggio_pulse", "RHYTHMIC_ENGINE", "arpeggio_pulse", "arpeggio", 0.86, "berlin_harp"),
        RoleSpec("guitar_keys", "offbeat_comp", "RHYTHMIC_ENGINE", "counter_offbeat", "staccato", 0.52, "karoryfer_guitar_clean"),
        RoleSpec("guitar_keys", "drive_chops", "RHYTHMIC_ENGINE", "backbeat_punch", "staccato", 0.56, "karoryfer_guitar_electric"),
        RoleSpec("guitar_keys", "swell_pad", "HARMONIC_BED", "swell_into_hit", "swell", 0.92, "jrhodes_pad"),
    ),
    "brass_lead": (
        RoleSpec("brass_lead", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("brass_lead", "staccato_hit", "RHYTHMIC_ENGINE", "unison_hit_lock", "staccatissimo", 0.50, "rotary_tpt_stacc"),
        RoleSpec("brass_lead", "call_answer_stab", "COUNTER_LINE", "counter_offbeat", "marcato", 0.58, "rotary_tpt_marc"),
        RoleSpec("brass_lead", "melody_shout", "FOREGROUND", "backbeat_punch", "marcato", 0.78, "berlin_solo_trumpet+rotary_tpt_marc", is_continuous_wind=True),
        RoleSpec("brass_lead", "fall_cut", "RHYTHMIC_ENGINE", "hard_cut", "fall", 0.46, "rotary_brass_fall"),
    ),
    "brass_harm": (
        RoleSpec("brass_harm", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("brass_harm", "warm_swell", "HARMONIC_BED", "swell_into_hit", "swell", 0.92, "berlin_horns", is_continuous_wind=True),
        RoleSpec("brass_harm", "punch_shell", "RHYTHMIC_ENGINE", "backbeat_punch", "marcato", 0.66, "berlin_horns_short+berlin_trombones_a3_short"),
        RoleSpec("brass_harm", "bass_counter", "RHYTHMIC_ENGINE", "kick_lock", "staccato", 0.62, "berlin_trombones_a3_short"),
        RoleSpec("brass_harm", "hard_cut", "RHYTHMIC_ENGINE", "hard_cut", "staccatissimo", 0.44, "rotary_brass_stacc"),
    ),
    "strings_high": (
        RoleSpec("strings_high", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("strings_high", "legato_bed", "HARMONIC_BED", "swell_into_hit", "legato", 0.94, "berlin_strings"),
        RoleSpec("strings_high", "spiccato_ostinato", "RHYTHMIC_ENGINE", "arpeggio_pulse", "spiccato", 0.58, "berlin_strings_spicc"),
        RoleSpec("strings_high", "counter_melody", "COUNTER_LINE", "counter_offbeat", "legato", 0.84, "berlin_strings"),
        RoleSpec("strings_high", "soaring_climax", "HARMONIC_BED", "swell_into_hit", "sustain", 0.95, "berlin_strings"),
    ),
    "strings_low": (
        RoleSpec("strings_low", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("strings_low", "legato_pedal", "HARMONIC_BED", "swell_into_hit", "legato", 0.94, "berlin_strings+berlin_basses"),
        RoleSpec("strings_low", "spiccato_drive", "RHYTHMIC_ENGINE", "arpeggio_pulse", "spiccato", 0.60, "berlin_strings_spicc+berlin_basses_spicc"),
        RoleSpec("strings_low", "rhythmic_unison", "RHYTHMIC_ENGINE", "kick_lock", "marcato", 0.68, "berlin_basses_spicc"),
    ),
    "woodwinds_sax": (
        RoleSpec("woodwinds_sax", "tacet", "TACET", "tacet", "rest", 0.50, "tacet"),
        RoleSpec("woodwinds_sax", "vocal_counter_fill", "COUNTER_LINE", "counter_offbeat", "legato", 0.80, "berlin_flute_clarinet"),
        RoleSpec("woodwinds_sax", "staccato_riff", "RHYTHMIC_ENGINE", "backbeat_punch", "staccato", 0.54, "rotary_sax_stacc"),
        RoleSpec("woodwinds_sax", "section_blend", "HARMONIC_BED", "swell_into_hit", "swell", 0.90, "berlin_woodwinds_pad", is_continuous_wind=True),
        RoleSpec("woodwinds_sax", "lead_solo", "FOREGROUND", "backbeat_punch", "marcato", 0.80, "rotary_sax_marc", is_continuous_wind=True),
    ),
}

FAMILY_ROLES: dict[OrchestraFamily, tuple[str, ...]] = {
    fam: tuple(spec.role for spec in specs) for fam, specs in FAMILY_ROLE_SPECS.items()
}

ROLE_SPEC_MAP: dict[tuple[OrchestraFamily, str], RoleSpec] = {
    (fam, spec.role): spec for fam, specs in FAMILY_ROLE_SPECS.items() for spec in specs
}


def get_role_spec(family: OrchestraFamily, role: str) -> RoleSpec:
    spec = ROLE_SPEC_MAP.get((family, role))
    if spec is None:
        raise ValueError(f"Unknown role '{role}' for family '{family}'")
    return spec


def _clean_slots_16(name: str, vals: Any) -> tuple[int, ...]:
    if vals is None:
        return ()
    out: list[int] = []
    for v in vals:
        iv = int(v)
        if iv < 0 or iv > 15:
            raise ValueError(f"{name} slot {iv} out of range [0, 15]")
        if iv not in out:
            out.append(iv)
    out.sort()
    return tuple(out)


@dataclass(frozen=True)
class BarEarContext:
    """Exact 26-field per-bar observation contract from Global Functional Ear + NMF Drums."""

    bar_index: int
    start_s: float
    end_s: float
    bpm: float = 120.0
    key_root: int = 0
    key_mode: Literal["major", "minor"] = "minor"
    modulation_flag: bool = False
    phrase_pos_4: int = 1
    phrase_pos_8: int = 1
    is_cadence_bar: bool = False
    chord_symbol: str = "Cm"
    root_pc: int = 0
    chord_pcs: tuple[int, ...] = (0, 3, 7)
    chord_change_slots: tuple[int, ...] = (0,)
    anticipation_slot: int | None = None
    cut_slots: tuple[int, ...] = ()
    vocal_active_ratio: float = 0.0
    vocal_breath_slots: tuple[int, ...] = tuple(range(16))
    vocal_contour: VocalContour = "silent"
    guitar_rms_db: float = -70.0
    bass_rms_db: float = -70.0
    brass_band_rms_db: float = -70.0
    harmonic_flux: float = 0.0
    kick_slots: tuple[int, ...] = ()
    snare_slots: tuple[int, ...] = ()
    tom_or_cym_slots: tuple[int, ...] = ()
    beat_times_s: tuple[float, ...] = ()
    is_mix_stemless: bool = False

    def __post_init__(self) -> None:
        if self.bar_index < 0:
            raise ValueError(f"bar_index must be >= 0, got {self.bar_index}")
        for name, val in (
            ("start_s", self.start_s),
            ("end_s", self.end_s),
            ("bpm", self.bpm),
            ("vocal_active_ratio", self.vocal_active_ratio),
            ("guitar_rms_db", self.guitar_rms_db),
            ("bass_rms_db", self.bass_rms_db),
            ("brass_band_rms_db", self.brass_band_rms_db),
            ("harmonic_flux", self.harmonic_flux),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"Non-finite numeric input in BarEarContext.{name}: {val!r}")
        if self.end_s <= self.start_s + 0.05:
            raise ValueError(f"Invalid bar time span [{self.start_s}, {self.end_s}]")
        if not (25.0 <= self.bpm <= 260.0):
            raise ValueError(f"bpm out of range [25, 260]: {self.bpm}")
        if not (0 <= self.key_root <= 11) or not (0 <= self.root_pc <= 11):
            raise ValueError(f"Pitch classes must be in 0..11: key={self.key_root}, root={self.root_pc}")
        if self.key_mode not in ("major", "minor"):
            raise ValueError(f"Invalid key_mode: {self.key_mode!r}")
        if self.vocal_contour not in VALID_VOCAL_CONTOURS:
            raise ValueError(f"Invalid vocal_contour: {self.vocal_contour!r}")
        if not (0.0 <= self.vocal_active_ratio <= 1.0):
            raise ValueError(f"vocal_active_ratio out of [0, 1]: {self.vocal_active_ratio}")
        if self.anticipation_slot is not None and not (0 <= int(self.anticipation_slot) <= 15):
            raise ValueError(f"anticipation_slot out of [0, 15]: {self.anticipation_slot}")

        for sname in (
            "chord_change_slots",
            "cut_slots",
            "vocal_breath_slots",
            "kick_slots",
            "snare_slots",
            "tom_or_cym_slots",
        ):
            object.__setattr__(self, sname, _clean_slots_16(sname, getattr(self, sname)))
        object.__setattr__(
            self,
            "chord_pcs",
            tuple(sorted({int(p) % 12 for p in self.chord_pcs})) or (self.root_pc,),
        )

    @property
    def vocal_active(self) -> bool:
        return self.vocal_active_ratio >= 0.28 and self.vocal_contour != "silent"

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BarEarContext:
        antic = raw.get("anticipation_slot")
        return cls(
            bar_index=int(raw["bar_index"]),
            start_s=float(raw["start_s"]),
            end_s=float(raw["end_s"]),
            bpm=float(raw.get("bpm", 120.0)),
            key_root=int(raw.get("key_root", 0)),
            key_mode="major" if str(raw.get("key_mode", "minor")) == "major" else "minor",
            modulation_flag=bool(raw.get("modulation_flag", False)),
            phrase_pos_4=max(1, min(4, int(raw.get("phrase_pos_4", 1)))),
            phrase_pos_8=max(1, min(8, int(raw.get("phrase_pos_8", 1)))),
            is_cadence_bar=bool(raw.get("is_cadence_bar", False)),
            chord_symbol=str(raw.get("chord_symbol", "Cm")),
            root_pc=int(raw.get("root_pc", raw.get("key_root", 0))) % 12,
            chord_pcs=tuple(int(p) % 12 for p in raw.get("chord_pcs", (0, 3, 7))),
            chord_change_slots=tuple(raw.get("chord_change_slots", (0,))),
            anticipation_slot=None if antic is None else int(antic),
            cut_slots=tuple(raw.get("cut_slots", ())),
            vocal_active_ratio=float(raw.get("vocal_active_ratio", 0.0)),
            vocal_breath_slots=tuple(raw.get("vocal_breath_slots", tuple(range(16)))),
            vocal_contour=raw.get("vocal_contour", "silent"),
            guitar_rms_db=float(raw.get("guitar_rms_db", -70.0)),
            bass_rms_db=float(raw.get("bass_rms_db", -70.0)),
            brass_band_rms_db=float(raw.get("brass_band_rms_db", -70.0)),
            harmonic_flux=float(raw.get("harmonic_flux", 0.0)),
            kick_slots=tuple(raw.get("kick_slots", ())),
            snare_slots=tuple(raw.get("snare_slots", ())),
            tom_or_cym_slots=tuple(raw.get("tom_or_cym_slots", ())),
            beat_times_s=tuple(float(x) for x in raw.get("beat_times_s", ())),
            is_mix_stemless=bool(raw.get("is_mix_stemless", False)),
        )

    @classmethod
    def from_ear_v2_bar(
        cls,
        bar: Mapping[str, Any],
        *,
        key_root: int = 3,
        key_mode: Literal["major", "minor"] = "minor",
        guitar_rms_db: float | None = None,
    ) -> BarEarContext:
        """Bridge legacy `ear_v2` `dramaturgy_map.json` bar dicts into `BarEarContext`."""
        vox_ratio = float(bar.get("vocal_active_ratio", 0.0))
        vox_bleed = bool(bar.get("vocal_bleed_suspect", False))
        eff_vox = 0.0 if vox_bleed else vox_ratio
        d4_vox = float(bar.get("delta4_vocal_db", 0.0))
        if eff_vox < 0.15:
            contour: VocalContour = "silent"
        elif d4_vox >= 2.0:
            contour = "rising"
        elif d4_vox <= -2.0:
            contour = "falling"
        else:
            contour = "held"

        ens_hits = [
            int(h["slot"])
            for h in bar.get("ensemble_hit_slots", ())
            if isinstance(h, Mapping) and float(h.get("strength", 0.0)) >= 0.30
        ]
        bass_onsets = [int(s) for s in bar.get("bass_onset_slots", ())]
        antic = 14 if (14 in bass_onsets or 14 in ens_hits) else None

        cuts: list[int] = []
        if bool(bar.get("stop_candidate", False)) and float(bar.get("silence_window_beats", 0.0)) >= 0.8:
            cuts.append(min(15, max(4, max(ens_hits, default=0) + 2)))

        ens_db = float(bar.get("ensemble_rms_db", -60.0))
        est_guitar = guitar_rms_db if guitar_rms_db is not None else max(-75.0, ens_db - 6.5)
        snare_guess = [s for s in ens_hits if s in (4, 8, 12)]
        tom_cym_guess = [s for s in ens_hits if s not in (0, 4, 8, 12)]

        bt = tuple(float(x) for x in bar.get("beat_times_s", ()))
        if len(bt) != 4:
            bt = ()

        p8 = int(bar.get("phrase_pos_8", 1))
        pcs = (key_root, (key_root + (3 if key_mode == "minor" else 4)) % 12, (key_root + 7) % 12)
        return cls(
            bar_index=int(bar["bar_index"]),
            start_s=float(bar["start_s"]),
            end_s=float(bar["end_s"]),
            bpm=float(bar.get("bpm", 120.0)),
            key_root=key_root,
            key_mode=key_mode,
            modulation_flag=False,
            phrase_pos_4=int(bar.get("phrase_pos_4", 1)),
            phrase_pos_8=p8,
            is_cadence_bar=(p8 in (4, 8)),
            chord_symbol="Ebm" if key_root == 3 and key_mode == "minor" else "Cm",
            root_pc=key_root,
            chord_pcs=pcs,
            chord_change_slots=(0,),
            anticipation_slot=antic,
            cut_slots=tuple(cuts),
            vocal_active_ratio=round(min(1.0, max(0.0, eff_vox)), 3),
            vocal_breath_slots=tuple(int(s) for s in bar.get("vocal_breath_slots", tuple(range(16)))),
            vocal_contour=contour,
            guitar_rms_db=est_guitar,
            bass_rms_db=float(bar.get("bass_rms_db", -75.0)),
            brass_band_rms_db=ens_db,
            harmonic_flux=float(bar.get("brass_hit_strength", 0.0)) + float(bar.get("subdivision_syncopation", 0.0)),
            kick_slots=tuple(bass_onsets),
            snare_slots=tuple(snare_guess),
            tom_or_cym_slots=tuple(tom_cym_guess),
            beat_times_s=bt,
        )


@dataclass(frozen=True)
class SelfBandState:
    """Causal previous-bar state of our own ensemble (prevents self-bleed loops & breath overruns)."""

    prev_roles: dict[OrchestraFamily, str] = field(
        default_factory=lambda: {fam: "tacet" for fam in ORCHESTRA_FAMILIES}
    )
    wind_continuous_s: dict[OrchestraFamily, float] = field(
        default_factory=lambda: {fam: 0.0 for fam in WIND_FAMILIES}
    )
    last_solo_owner: OrchestraFamily | None = None
    self_fill_active: bool = False

    def advance(self, chosen_roles: Mapping[OrchestraFamily, str], bar_dur_s: float) -> SelfBandState:
        next_wind: dict[OrchestraFamily, float] = {}
        solo_owner: OrchestraFamily | None = None
        for fam in WIND_FAMILIES:
            role = chosen_roles.get(fam, "tacet")
            spec = get_role_spec(fam, role)
            if spec.is_continuous_wind:
                next_wind[fam] = round(self.wind_continuous_s.get(fam, 0.0) + max(0.0, bar_dur_s), 3)
            else:
                next_wind[fam] = 0.0
        for fam in ORCHESTRA_FAMILIES:
            role = chosen_roles.get(fam, "tacet")
            if get_role_spec(fam, role).layer == "FOREGROUND":
                solo_owner = fam
        fill_now = chosen_roles.get("drums") in ("fill_turnaround", "dci_battery_feature")
        return SelfBandState(
            prev_roles={fam: str(chosen_roles.get(fam, "tacet")) for fam in ORCHESTRA_FAMILIES},
            wind_continuous_s=next_wind,
            last_solo_owner=solo_owner,
            self_fill_active=fill_now,
        )


@dataclass(frozen=True)
class EnsembleIntent:
    """Validated joint 8-family bar decision + sub-bar `BarRhythmGrid`."""

    bar_index: int
    profile: ProfileName
    ensemble_interaction: EnsembleInteraction
    cc11_arc_target: CC11ArcTarget
    family_roles: dict[OrchestraFamily, str]
    family_layers: dict[OrchestraFamily, FunctionalLayer]
    family_preset_hints: dict[OrchestraFamily, str]
    abstained_families: tuple[OrchestraFamily, ...]
    legal_mass_pre_mask: dict[OrchestraFamily, float]
    rhythm_grid: BarRhythmGrid
    inference_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
