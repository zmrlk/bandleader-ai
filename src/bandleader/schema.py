"""Twarde kontrakty danych z walidacją na granicy systemu (fail-closed)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_INSTRUMENTS = frozenset({"bass", "drums", "piano", "brass", "sax", "strings", "woodwinds", "horns", "guitar"})
VALID_STYLES = frozenset({"jazz_swing", "ballad", "bigband", "jazz_waltz_3_4", "pop_groove", "soul_ballad_12_8"})
VALID_WINDOW_MODES = frozenset({"leading", "following_rubato", "fermata_hold"})
VALID_DYNAMICS = frozenset({"pp", "p", "mp", "mf", "f", "ff"})
VALID_BASS_PATTERNS = frozenset({"off", "backbeat_2_4", "walking_jazz", "ballad_root", "waltz_oom_pah", "soul_ballad"})
VALID_DRUMS_PATTERNS = frozenset({
    "off",
    "fade_in_brushes",
    "brushes_swing",
    "brushes_waltz_3_4",
    "bigband_3_4_accent",
    "rim_ballad",
    "ballad_12_8",
})
VALID_PIANO_PATTERNS = frozenset({"off", "rootless_jazz_comping", "ballad_arpeggio", "block_stabs", "triplet_ballad", "rubato_solo"})
VALID_BRASS_PATTERNS = frozenset({"off", "melody_shadow_soft", "bigband_hits_3_4", "pad_swell"})
# Instruments added for band/orchestra arrangements; each has its own pattern whitelist.
EXTRA_INSTRUMENT_PATTERNS: dict[str, frozenset[str]] = {
    "sax": frozenset({"off", "fills", "answer_fills", "solo"}),
    "guitar": frozenset({"off", "clean_comp"}),
    "strings": frozenset({"off", "pad_sustain"}),
    "woodwinds": frozenset({"off", "counter_line"}),
    "horns": frozenset({"off", "guide_tones"}),
}
VALID_CURVE_DOMAINS = frozenset({"musical", "physical"})
VALID_FERMATA_BEHAVIORS = frozenset({"hold_decay", "rebow_loop", "mute"})

DYNAMICS_VELOCITY: dict[str, int] = {
    "pp": 40,
    "p": 54,
    "mp": 68,
    "mf": 84,
    "f": 100,
    "ff": 116,
}


class ValidationError(ValueError):
    """Jawny błąd walidacji danych na granicy systemu."""


def _require_keys(data: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    if not isinstance(data, dict):
        raise ValidationError(f"{ctx}: oczekiwano obiektu dict, otrzymano {type(data).__name__}")
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValidationError(f"{ctx}: niedozwolone pola (biała lista): {sorted(unknown)}")


def _require_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValidationError(f"{name}: oczekiwano int, otrzymano {val!r}")
    if val < lo or val > hi:
        raise ValidationError(f"{name}: wartość {val} poza zakresem [{lo}, {hi}]")
    return val


def _require_float(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValidationError(f"{name}: oczekiwano liczby, otrzymano {val!r}")
    fval = float(val)
    if fval < lo or fval > hi:
        raise ValidationError(f"{name}: wartość {fval} poza zakresem [{lo}, {hi}]")
    return fval


def _require_str(val: Any, name: str, non_empty: bool = True) -> str:
    if not isinstance(val, str):
        raise ValidationError(f"{name}: oczekiwano tekstu, otrzymano {val!r}")
    if non_empty and not val.strip():
        raise ValidationError(f"{name}: nie może być puste")
    return val


def _require_enum(val: Any, allowed: frozenset[str], name: str) -> str:
    s = _require_str(val, name)
    if s not in allowed:
        raise ValidationError(f"{name}: niedozwolona wartość {s!r}; dozwolone: {sorted(allowed)}")
    return s


@dataclass(frozen=True)
class ChordEvent:
    beat_offset: float
    symbol: str
    duration_beats: float


@dataclass(frozen=True)
class MelodyNote:
    beat_offset: float
    midi_note: int
    duration_beats: float
    syllable: str = ""


@dataclass(frozen=True)
class BarSpec:
    bar_number: int
    section: str
    lyric: str
    chords: tuple[ChordEvent, ...]
    vocal_melody: tuple[MelodyNote, ...]
    window_mode: str = "leading"


VALID_TEMPO_POINT_MODES = frozenset({"a_tempo", "rubato_free", "ritardando", "accelerando", "fermata_hold"})


@dataclass(frozen=True)
class TempoPointSpec:
    beat: float
    bpm: float
    mode: str = "a_tempo"
    hold_sec: float = 0.0


@dataclass(frozen=True)
class DirectedLeadSheet:
    schema_version: str
    song_id: str
    title: str
    base_bpm: float
    time_signature: tuple[int, int]
    key: str
    bars: tuple[BarSpec, ...]
    tempo_map: tuple[TempoPointSpec, ...] = ()

    @property
    def beats_per_bar(self) -> int:
        return self.time_signature[0]

    @property
    def total_bars(self) -> int:
        return len(self.bars)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DirectedLeadSheet:
        allowed = frozenset({
            "schema_version", "song_id", "title", "base_bpm",
            "time_signature", "key", "bars", "tempo_map",
        })
        _require_keys(raw, allowed, "DirectedLeadSheet")
        schema_version = _require_str(raw.get("schema_version"), "schema_version")
        song_id = _require_str(raw.get("song_id"), "song_id")
        title = _require_str(raw.get("title"), "title")
        base_bpm = _require_float(raw.get("base_bpm"), "base_bpm", 40.0, 220.0)

        ts = raw.get("time_signature")
        if not isinstance(ts, list) or len(ts) != 2:
            raise ValidationError("time_signature: oczekiwano tablicy [licznik, mianownik]")
        num = _require_int(ts[0], "time_signature[0]", 2, 12)
        den = _require_int(ts[1], "time_signature[1]", 2, 16)
        if den not in (2, 4, 8, 16):
            raise ValidationError(f"time_signature[1]: mianownik {den} musi być potęgą 2")
        key = _require_str(raw.get("key"), "key")

        raw_bars = raw.get("bars")
        if not isinstance(raw_bars, list) or not raw_bars:
            raise ValidationError("bars: wymagana niepusta lista taktów")

        bars: list[BarSpec] = []
        for idx, b in enumerate(raw_bars, start=1):
            _require_keys(
                b,
                frozenset({"bar_number", "section", "lyric", "chords", "vocal_melody", "window_mode"}),
                f"bars[{idx}]",
            )
            bar_number = _require_int(b.get("bar_number"), f"bars[{idx}].bar_number", 1, 999)
            if bar_number != idx:
                raise ValidationError(f"bars[{idx}].bar_number: oczekiwano kolejnego numeru {idx}, otrzymano {bar_number}")
            section = _require_str(b.get("section"), f"bars[{idx}].section")
            lyric = _require_str(b.get("lyric", ""), f"bars[{idx}].lyric", non_empty=False)
            window_mode = _require_enum(b.get("window_mode", "leading"), VALID_WINDOW_MODES, f"bars[{idx}].window_mode")

            raw_chords = b.get("chords")
            if not isinstance(raw_chords, list) or not raw_chords:
                raise ValidationError(f"bars[{idx}].chords: każdy takt musi mieć min. 1 akord")
            chords: list[ChordEvent] = []
            for c_idx, c in enumerate(raw_chords):
                _require_keys(c, frozenset({"beat_offset", "symbol", "duration_beats"}), f"bars[{idx}].chords[{c_idx}]")
                bo = _require_float(c.get("beat_offset"), "beat_offset", 0.0, float(num) - 0.001)
                dur = _require_float(c.get("duration_beats"), "duration_beats", 0.25, float(num))
                if bo + dur > float(num) + 1e-6:
                    raise ValidationError(
                        f"bars[{idx}].chords[{c_idx}]: akord ({bo} + {dur}) wystaje poza takt {num}/{den}"
                    )
                sym = _require_str(c.get("symbol"), "symbol")
                chords.append(ChordEvent(beat_offset=bo, symbol=sym, duration_beats=dur))

            raw_melody = b.get("vocal_melody", [])
            if not isinstance(raw_melody, list):
                raise ValidationError(f"bars[{idx}].vocal_melody: oczekiwano listy")
            melody: list[MelodyNote] = []
            for m_idx, m in enumerate(raw_melody):
                _require_keys(
                    m,
                    frozenset({"beat_offset", "midi_note", "duration_beats", "syllable"}),
                    f"bars[{idx}].vocal_melody[{m_idx}]",
                )
                bo = _require_float(m.get("beat_offset"), "beat_offset", 0.0, float(num) - 0.001)
                note = _require_int(m.get("midi_note"), "midi_note", 36, 96)
                dur = _require_float(m.get("duration_beats"), "duration_beats", 0.125, float(num))
                if bo + dur > float(num) + 1e-6:
                    raise ValidationError(
                        f"bars[{idx}].vocal_melody[{m_idx}]: nuta ({bo} + {dur}) wystaje poza takt {num}/{den}"
                    )
                syl = _require_str(m.get("syllable", ""), "syllable", non_empty=False)
                melody.append(MelodyNote(beat_offset=bo, midi_note=note, duration_beats=dur, syllable=syl))

            bars.append(BarSpec(
                bar_number=bar_number,
                section=section,
                lyric=lyric,
                chords=tuple(chords),
                vocal_melody=tuple(melody),
                window_mode=window_mode,
            ))

        raw_tm = raw.get("tempo_map", [])
        if not isinstance(raw_tm, list):
            raise ValidationError("tempo_map: oczekiwano listy punktów tempa")
        total_beats = float(len(bars) * num)
        tempo_points: list[TempoPointSpec] = []
        for t_idx, tp in enumerate(raw_tm):
            _require_keys(tp, frozenset({"beat", "bpm", "mode", "hold_sec"}), f"tempo_map[{t_idx}]")
            tb = _require_float(tp.get("beat"), f"tempo_map[{t_idx}].beat", 0.0, total_beats)
            tbpm = _require_float(tp.get("bpm"), f"tempo_map[{t_idx}].bpm", 20.0, 240.0)
            tmode = _require_enum(tp.get("mode", "a_tempo"), VALID_TEMPO_POINT_MODES, f"tempo_map[{t_idx}].mode")
            thold = _require_float(tp.get("hold_sec", 0.0), f"tempo_map[{t_idx}].hold_sec", 0.0, 10.0)
            tempo_points.append(TempoPointSpec(beat=tb, bpm=tbpm, mode=tmode, hold_sec=thold))

        return cls(
            schema_version=schema_version,
            song_id=song_id,
            title=title,
            base_bpm=base_bpm,
            time_signature=(num, den),
            key=key,
            bars=tuple(bars),
            tempo_map=tuple(tempo_points),
        )


@dataclass(frozen=True)
class BarDirective:
    """Reżyserska dyrektywa przypięta do zakresu taktów, sekcji lub kotwicy tekstowej."""

    start_bar: int | None = None
    end_bar: int | None = None
    section_match: str | None = None
    lyric_match: str | None = None
    active_instruments: tuple[str, ...] | None = None
    bass_pattern: str | None = None
    drums_pattern: str | None = None
    piano_pattern: str | None = None
    brass_pattern: str | None = None
    sax_pattern: str | None = None
    strings_pattern: str | None = None
    woodwinds_pattern: str | None = None
    horns_pattern: str | None = None
    guitar_pattern: str | None = None
    dynamics: str | None = None
    entry_fade_bars: int = 0
    note: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any], max_bars: int) -> BarDirective:
        allowed = frozenset({
            "start_bar", "end_bar", "section_match", "lyric_match",
            "active_instruments", "bass_pattern", "drums_pattern",
            "piano_pattern", "brass_pattern", "dynamics", "entry_fade_bars", "note",
        } | {f"{inst}_pattern" for inst in EXTRA_INSTRUMENT_PATTERNS})
        _require_keys(raw, allowed, "BarDirective")

        sb = raw.get("start_bar")
        eb = raw.get("end_bar")
        if sb is not None:
            sb = _require_int(sb, "start_bar", 1, max_bars)
        if eb is not None:
            eb = _require_int(eb, "end_bar", 1, max_bars)
        if sb is not None and eb is not None and sb > eb:
            raise ValidationError(f"start_bar ({sb}) > end_bar ({eb})")

        sm = _require_str(raw["section_match"], "section_match") if raw.get("section_match") is not None else None
        lm = _require_str(raw["lyric_match"], "lyric_match") if raw.get("lyric_match") is not None else None
        if sb is None and sm is None and lm is None:
            raise ValidationError("BarDirective wymaga co najmniej jednego targetu: start_bar, section_match lub lyric_match")

        active_inst: tuple[str, ...] | None = None
        if raw.get("active_instruments") is not None:
            ai_raw = raw["active_instruments"]
            if not isinstance(ai_raw, list):
                raise ValidationError("active_instruments: oczekiwano listy")
            cleaned: list[str] = []
            for item in ai_raw:
                cleaned.append(_require_enum(item, VALID_INSTRUMENTS, "active_instruments[]"))
            active_inst = tuple(dict.fromkeys(cleaned))

        bp = _require_enum(raw["bass_pattern"], VALID_BASS_PATTERNS, "bass_pattern") if raw.get("bass_pattern") is not None else None
        dp = _require_enum(raw["drums_pattern"], VALID_DRUMS_PATTERNS, "drums_pattern") if raw.get("drums_pattern") is not None else None
        pp = _require_enum(raw["piano_pattern"], VALID_PIANO_PATTERNS, "piano_pattern") if raw.get("piano_pattern") is not None else None
        brp = _require_enum(raw["brass_pattern"], VALID_BRASS_PATTERNS, "brass_pattern") if raw.get("brass_pattern") is not None else None
        extra = {
            f"{inst}_pattern": _require_enum(raw[f"{inst}_pattern"], allowed_p, f"{inst}_pattern")
            for inst, allowed_p in EXTRA_INSTRUMENT_PATTERNS.items()
            if raw.get(f"{inst}_pattern") is not None
        }
        dyn = _require_enum(raw["dynamics"], VALID_DYNAMICS, "dynamics") if raw.get("dynamics") is not None else None
        fade = _require_int(raw.get("entry_fade_bars", 0), "entry_fade_bars", 0, 8)
        note = _require_str(raw.get("note", ""), "note", non_empty=False)

        return cls(
            start_bar=sb,
            end_bar=eb if eb is not None else sb,
            section_match=sm,
            lyric_match=lm,
            active_instruments=active_inst,
            bass_pattern=bp,
            drums_pattern=dp,
            piano_pattern=pp,
            brass_pattern=brp,
            dynamics=dyn,
            **extra,
            entry_fade_bars=fade,
            note=note,
        )


@dataclass(frozen=True)
class ArrangementPatch:
    """Walidowany kontrakt wyjściowy Bandleadera (niezaufane wyjście LLM musi przejść przez from_dict)."""

    style: str | None = None
    target_time_signature: tuple[int, int] | None = None
    bpm_override: float | None = None
    swing_ratio: float | None = None
    reharmonize_jazz: bool | None = None
    directives: tuple[BarDirective, ...] = field(default_factory=tuple)
    summary: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any], max_bars: int) -> ArrangementPatch:
        allowed = frozenset({
            "style", "target_time_signature", "bpm_override",
            "swing_ratio", "reharmonize_jazz", "directives", "summary",
        })
        _require_keys(raw, allowed, "ArrangementPatch")

        style = _require_enum(raw["style"], VALID_STYLES, "style") if raw.get("style") is not None else None

        tts: tuple[int, int] | None = None
        if raw.get("target_time_signature") is not None:
            ts_raw = raw["target_time_signature"]
            if not isinstance(ts_raw, list) or len(ts_raw) != 2:
                raise ValidationError("target_time_signature: oczekiwano [licznik, mianownik]")
            tnum = _require_int(ts_raw[0], "target_time_signature[0]", 3, 4)
            tden = _require_int(ts_raw[1], "target_time_signature[1]", 4, 4)
            tts = (tnum, tden)

        bpm = _require_float(raw["bpm_override"], "bpm_override", 40.0, 220.0) if raw.get("bpm_override") is not None else None
        swing = _require_float(raw["swing_ratio"], "swing_ratio", 0.50, 0.68) if raw.get("swing_ratio") is not None else None

        reharm = raw.get("reharmonize_jazz")
        if reharm is not None and not isinstance(reharm, bool):
            raise ValidationError("reharmonize_jazz: oczekiwano bool")

        raw_dirs = raw.get("directives", [])
        if not isinstance(raw_dirs, list):
            raise ValidationError("directives: oczekiwano listy")
        directives = tuple(BarDirective.from_dict(d, max_bars=max_bars) for d in raw_dirs)

        summary = _require_str(raw.get("summary", ""), "summary", non_empty=False)

        if (
            style is None
            and tts is None
            and bpm is None
            and swing is None
            and reharm is None
            and not directives
        ):
            raise ValidationError("ArrangementPatch nie zawiera żadnej zmiany aranżu")

        return cls(
            style=style,
            target_time_signature=tts,
            bpm_override=bpm,
            swing_ratio=swing,
            reharmonize_jazz=reharm,
            directives=directives,
            summary=summary,
        )


@dataclass(frozen=True)
class ExpressionCurve:
    """Krzywa ekspresji z jawną domeną czasu (musical vs physical — poprawka Rady)."""

    cc_number: int
    domain: str
    points: tuple[tuple[float, int], ...]
    fermata_behavior: str = "hold_decay"

    def __post_init__(self) -> None:
        _require_int(self.cc_number, "cc_number", 0, 127)
        _require_enum(self.domain, VALID_CURVE_DOMAINS, "domain")
        _require_enum(self.fermata_behavior, VALID_FERMATA_BEHAVIORS, "fermata_behavior")


@dataclass(frozen=True)
class PerformanceEvent:
    """Neutralny kontrakt zdarzenia wykonawczego (Warstwa 3 -> Warstwa 4 / Adapter)."""

    event_id: str
    plan_version: int
    instrument: str
    bar_number: int
    musical_beat: float
    duration_beats: float
    midi_note: int
    velocity: int
    micro_timing_ms: float = 0.0
    revisable_until_beat: float = 0.0
    articulation: str = "normal"
    curves: tuple[ExpressionCurve, ...] = field(default_factory=tuple)
