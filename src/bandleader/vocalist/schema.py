"""Canonical vocal melody and prosody notation (VocalScore) with strict validation.

Bridges natural speech prosody, Sprechgesang, and singing in a single typed
representation aligned to Bandleader AI's TempoMap.
"""

from __future__ import annotations

import math
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido

from ..schema import ValidationError
from ..tempo_map import TempoMap, TempoPoint

FORBIDDEN_MODULES: tuple[str, ...] = (
    "soxr",
    "pedalboard",
    "fluidsynth",
    "basic_pitch",
)

VALID_LANGUAGES: frozenset[str] = frozenset({"pl", "en"})
VALID_TOKEN_KINDS: frozenset[str] = frozenset({"syllable", "breath", "silence"})
VALID_VOCAL_MODES: frozenset[str] = frozenset({"speech", "sprechgesang", "singing"})

_NOTE_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_NAME_TO_PC: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "H": 11,
}


class VocalValidationError(ValidationError):
    """Raised when a VocalScore payload violates domain or boundary invariants."""


_POLISH_ASCII_MAP = str.maketrans(
    "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ",
    "acelnoszzACELNOSZZ",
)


def _to_midi_lyrics_text(text: str) -> str:
    """Convert UTF-8 Polish lyrics to SMF latin-1-safe ASCII without raising on diacritics."""
    trans = text.translate(_POLISH_ASCII_MAP)
    return unicodedata.normalize("NFKD", trans).encode("ascii", "ignore").decode("ascii")


def assert_license_clean() -> None:
    """Fail closed if any forbidden dependency is present in the runtime."""
    loaded = [name for name in FORBIDDEN_MODULES if name in sys.modules]
    if loaded:
        raise RuntimeError(
            f"Forbidden non-compliant modules loaded in vocalist runtime: {', '.join(loaded)}"
        )


def hz_to_midi(hz: float) -> float:
    """Convert frequency in Hz to fractional MIDI note number (A4 = 440 Hz = 69)."""
    if not math.isfinite(hz) or hz <= 0.0:
        raise VocalValidationError(f"Frequency must be positive finite Hz, got {hz!r}.")
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(midi: float) -> float:
    """Convert fractional MIDI note number to frequency in Hz."""
    if not math.isfinite(midi) or midi < 0.0 or midi > 127.0:
        raise VocalValidationError(f"MIDI note out of range [0, 127]: {midi!r}.")
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_note_name(midi: int) -> str:
    """Convert integer MIDI note to scientific pitch notation (e.g. 60 -> C4)."""
    if not isinstance(midi, int) or isinstance(midi, bool) or midi < 0 or midi > 127:
        raise VocalValidationError(f"Integer MIDI note out of range [0, 127]: {midi!r}.")
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES[midi % 12]}{octave}"


def note_name_to_midi(name: str) -> int:
    """Parse scientific pitch name (C4, F#3, Bb3, H3) into integer MIDI note."""
    cleaned = name.strip().upper()
    if len(cleaned) < 2:
        raise VocalValidationError(f"Invalid note name: {name!r}.")
    if cleaned[1] in ("#", "B") and len(cleaned) >= 3:
        pc_str, oct_str = cleaned[:2], cleaned[2:]
    else:
        pc_str, oct_str = cleaned[:1], cleaned[1:]
    if pc_str not in _NAME_TO_PC:
        raise VocalValidationError(f"Unknown pitch class in note name: {name!r}.")
    try:
        octave = int(oct_str)
    except ValueError as exc:
        raise VocalValidationError(f"Invalid octave in note name: {name!r}.") from exc
    midi = (octave + 1) * 12 + _NAME_TO_PC[pc_str]
    if midi < 0 or midi > 127:
        raise VocalValidationError(f"Parsed MIDI note {midi} out of range [0, 127].")
    return midi


@dataclass(frozen=True)
class PitchContourPoint:
    """Single frame of continuous pitch and voicing metadata."""

    time_s: float
    hz: float
    midi_float: float | None
    confidence: float
    voiced: bool
    energy_db: float

    def validate(self) -> None:
        if not math.isfinite(self.time_s) or self.time_s < 0.0:
            raise VocalValidationError(f"Contour time_s must be >= 0, got {self.time_s!r}.")
        if not math.isfinite(self.hz) or self.hz < 0.0:
            raise VocalValidationError(f"Contour hz must be >= 0, got {self.hz!r}.")
        if not math.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise VocalValidationError(
                f"Contour confidence must be in [0, 1], got {self.confidence!r}."
            )
        if not math.isfinite(self.energy_db):
            raise VocalValidationError(f"Contour energy_db must be finite, got {self.energy_db!r}.")
        if self.voiced:
            if self.hz <= 0.0 or self.midi_float is None or not math.isfinite(self.midi_float):
                raise VocalValidationError("Voiced contour frame requires positive hz and midi_float.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": round(self.time_s, 4),
            "hz": round(self.hz, 2),
            "midi_float": round(self.midi_float, 3) if self.midi_float is not None else None,
            "confidence": round(self.confidence, 3),
            "voiced": self.voiced,
            "energy_db": round(self.energy_db, 2),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PitchContourPoint:
        if not isinstance(raw, dict):
            raise VocalValidationError("PitchContourPoint must be an object.")
        pt = cls(
            time_s=float(raw["time_s"]),
            hz=float(raw["hz"]),
            midi_float=float(raw["midi_float"]) if raw.get("midi_float") is not None else None,
            confidence=float(raw["confidence"]),
            voiced=bool(raw["voiced"]),
            energy_db=float(raw["energy_db"]),
        )
        pt.validate()
        return pt


@dataclass(frozen=True)
class VocalToken:
    """Single syllable, breath, or silence event in a VocalScore."""

    kind: str
    text: str
    start_s: float
    end_s: float
    start_beat: float
    duration_beats: float
    phonemes: tuple[str, ...] = ()
    onset_consonants: tuple[str, ...] = ()
    vowel_nucleus: tuple[str, ...] = ()
    coda_consonants: tuple[str, ...] = ()
    midi_note: int | None = None
    cents_offset: float = 0.0
    pitch_slope_cents_per_s: float = 0.0
    vibrato_rate_hz: float = 0.0
    vibrato_depth_cents: float = 0.0
    energy_db: float = -60.0
    breathiness: float = 0.0
    mode: str = "speech"

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def validate(self) -> None:
        if self.kind not in VALID_TOKEN_KINDS:
            raise VocalValidationError(f"Unsupported token kind: {self.kind!r}.")
        if self.mode not in VALID_VOCAL_MODES:
            raise VocalValidationError(f"Unsupported vocal mode: {self.mode!r}.")
        if self.kind == "syllable" and not self.text.strip():
            raise VocalValidationError("Syllable token requires non-empty text.")
        for label, val in (
            ("start_s", self.start_s),
            ("end_s", self.end_s),
            ("start_beat", self.start_beat),
            ("duration_beats", self.duration_beats),
            ("cents_offset", self.cents_offset),
            ("pitch_slope_cents_per_s", self.pitch_slope_cents_per_s),
            ("vibrato_rate_hz", self.vibrato_rate_hz),
            ("vibrato_depth_cents", self.vibrato_depth_cents),
            ("energy_db", self.energy_db),
            ("breathiness", self.breathiness),
        ):
            if not math.isfinite(val):
                raise VocalValidationError(f"VocalToken.{label} must be finite, got {val!r}.")
        if self.start_s < 0.0 or self.end_s <= self.start_s:
            raise VocalValidationError(
                f"Invalid token span [{self.start_s}, {self.end_s}]; end_s must exceed start_s >= 0."
            )
        if self.start_beat < 0.0 or self.duration_beats <= 0.0:
            raise VocalValidationError(
                f"Invalid musical span start_beat={self.start_beat}, duration_beats={self.duration_beats}."
            )
        if self.midi_note is not None:
            if not isinstance(self.midi_note, int) or isinstance(self.midi_note, bool):
                raise VocalValidationError(f"midi_note must be int or None, got {self.midi_note!r}.")
            if self.midi_note < 24 or self.midi_note > 108:
                raise VocalValidationError(
                    f"Vocal midi_note {self.midi_note} outside human vocal range [24, 108]."
                )
        if not (-100.0 <= self.cents_offset <= 100.0):
            raise VocalValidationError(
                f"cents_offset must be in [-100, 100], got {self.cents_offset}."
            )
        if not (0.0 <= self.breathiness <= 1.0):
            raise VocalValidationError(
                f"breathiness must be in [0, 1], got {self.breathiness}."
            )
        if self.vibrato_rate_hz < 0.0 or self.vibrato_rate_hz > 15.0:
            raise VocalValidationError(
                f"vibrato_rate_hz must be in [0, 15], got {self.vibrato_rate_hz}."
            )
        if self.vibrato_depth_cents < 0.0 or self.vibrato_depth_cents > 200.0:
            raise VocalValidationError(
                f"vibrato_depth_cents must be in [0, 200], got {self.vibrato_depth_cents}."
            )

    def to_notation_fragment(self) -> str:
        """Render a compact text+pitch annotation token suitable for LLM/TTS conditioning."""
        dur_ms = int(round(self.duration_s * 1000.0))
        if self.kind == "breath":
            return f"<BREATH:{dur_ms}ms>"
        if self.kind == "silence":
            return f"<SIL:{dur_ms}ms>"
        if self.midi_note is None:
            return f"{self.text}[UNVOICED:{dur_ms}ms]"
        note_str = midi_to_note_name(self.midi_note)
        cents_int = int(round(self.cents_offset))
        cents_sign = f"+{cents_int}c" if cents_int >= 0 else f"{cents_int}c"
        slope_mark = ""
        if self.pitch_slope_cents_per_s > 180.0:
            slope_mark = "/"
        elif self.pitch_slope_cents_per_s < -180.0:
            slope_mark = "\\"
        vib_mark = "~" if self.vibrato_depth_cents >= 18.0 else ""
        return f"{self.text}[{note_str}{cents_sign}{slope_mark}{vib_mark}:{dur_ms}ms]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "start_s": round(self.start_s, 4),
            "end_s": round(self.end_s, 4),
            "start_beat": round(self.start_beat, 4),
            "duration_beats": round(self.duration_beats, 4),
            "phonemes": list(self.phonemes),
            "onset_consonants": list(self.onset_consonants),
            "vowel_nucleus": list(self.vowel_nucleus),
            "coda_consonants": list(self.coda_consonants),
            "midi_note": self.midi_note,
            "note_name": midi_to_note_name(self.midi_note) if self.midi_note is not None else None,
            "cents_offset": round(self.cents_offset, 2),
            "pitch_slope_cents_per_s": round(self.pitch_slope_cents_per_s, 1),
            "vibrato_rate_hz": round(self.vibrato_rate_hz, 2),
            "vibrato_depth_cents": round(self.vibrato_depth_cents, 1),
            "energy_db": round(self.energy_db, 2),
            "breathiness": round(self.breathiness, 3),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VocalToken:
        if not isinstance(raw, dict):
            raise VocalValidationError("VocalToken must be an object.")
        tok = cls(
            kind=str(raw["kind"]),
            text=str(raw.get("text", "")),
            start_s=float(raw["start_s"]),
            end_s=float(raw["end_s"]),
            start_beat=float(raw["start_beat"]),
            duration_beats=float(raw["duration_beats"]),
            phonemes=tuple(str(p) for p in raw.get("phonemes", ())),
            onset_consonants=tuple(str(p) for p in raw.get("onset_consonants", ())),
            vowel_nucleus=tuple(str(p) for p in raw.get("vowel_nucleus", ())),
            coda_consonants=tuple(str(p) for p in raw.get("coda_consonants", ())),
            midi_note=int(raw["midi_note"]) if raw.get("midi_note") is not None else None,
            cents_offset=float(raw.get("cents_offset", 0.0)),
            pitch_slope_cents_per_s=float(raw.get("pitch_slope_cents_per_s", 0.0)),
            vibrato_rate_hz=float(raw.get("vibrato_rate_hz", 0.0)),
            vibrato_depth_cents=float(raw.get("vibrato_depth_cents", 0.0)),
            energy_db=float(raw.get("energy_db", -60.0)),
            breathiness=float(raw.get("breathiness", 0.0)),
            mode=str(raw.get("mode", "speech")),
        )
        tok.validate()
        return tok


@dataclass(frozen=True)
class VocalScore:
    """Complete melody-of-speech or singing score aligned to TempoMap."""

    language: str
    sample_rate: int
    duration_s: float
    tokens: tuple[VocalToken, ...]
    contour: tuple[PitchContourPoint, ...]
    tempo_points: tuple[TempoPoint, ...]
    source_name: str = ""

    def validate(self) -> None:
        if self.language not in VALID_LANGUAGES:
            raise VocalValidationError(f"Unsupported language: {self.language!r}.")
        if not isinstance(self.sample_rate, int) or self.sample_rate < 8000 or self.sample_rate > 192000:
            raise VocalValidationError(f"sample_rate out of range [8000, 192000]: {self.sample_rate!r}.")
        if not math.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise VocalValidationError(f"duration_s must be positive finite, got {self.duration_s!r}.")
        if not self.tempo_points:
            raise VocalValidationError("VocalScore requires at least one TempoPoint.")
        # Reuse Bandleader's TempoMap validation for BPM/mode/hold bounds.
        TempoMap(self.tempo_points)

        prev_end = 0.0
        for tok in self.tokens:
            tok.validate()
            if tok.start_s + 1e-4 < prev_end:
                raise VocalValidationError(
                    f"Overlapping tokens at {tok.start_s:.4f}s (previous ended at {prev_end:.4f}s)."
                )
            if tok.end_s > self.duration_s + 0.05:
                raise VocalValidationError(
                    f"Token end_s={tok.end_s:.4f}s exceeds score duration_s={self.duration_s:.4f}s."
                )
            prev_end = tok.end_s

        prev_t = -1.0
        for pt in self.contour:
            pt.validate()
            if pt.time_s < prev_t - 1e-6:
                raise VocalValidationError("Pitch contour timestamps must be monotonically non-decreasing.")
            prev_t = pt.time_s

    def to_notation_text(self) -> str:
        """Format the score as compact annotated syllable-pitch text."""
        if not self.tokens:
            return "[EMPTY]"
        modes = [tok.mode for tok in self.tokens if tok.kind == "syllable"]
        dominant_mode = max(set(modes), key=modes.count).upper() if modes else "SILENCE"
        body = " ".join(tok.to_notation_fragment() for tok in self.tokens)
        return f"[{dominant_mode} | {self.language.upper()}] {body}"

    def summary_stats(self) -> dict[str, Any]:
        """Return objective prosodic and musical statistics for diagnostics."""
        syllables = [t for t in self.tokens if t.kind == "syllable"]
        pitched = [t for t in syllables if t.midi_note is not None]
        breaths = [t for t in self.tokens if t.kind == "breath"]
        midi_vals = [float(t.midi_note) + t.cents_offset / 100.0 for t in pitched if t.midi_note is not None]
        return {
            "language": self.language,
            "duration_s": round(self.duration_s, 3),
            "syllable_count": len(syllables),
            "pitched_syllable_count": len(pitched),
            "breath_count": len(breaths),
            "contour_frames": len(self.contour),
            "voiced_ratio": round(
                sum(1 for p in self.contour if p.voiced) / max(1, len(self.contour)),
                3,
            ),
            "min_midi": round(min(midi_vals), 2) if midi_vals else None,
            "max_midi": round(max(midi_vals), 2) if midi_vals else None,
            "pitch_span_semitones": round(max(midi_vals) - min(midi_vals), 2) if len(midi_vals) >= 2 else 0.0,
            "modes": {
                mode: sum(1 for t in syllables if t.mode == mode)
                for mode in ("speech", "sprechgesang", "singing")
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "vocal_score_v1",
            "source_name": self.source_name,
            "language": self.language,
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 4),
            "notation_text": self.to_notation_text(),
            "summary": self.summary_stats(),
            "tempo_points": [
                {
                    "beat": p.beat,
                    "bpm": p.bpm,
                    "mode": p.mode,
                    "hold_sec": p.hold_sec,
                }
                for p in self.tempo_points
            ],
            "tokens": [t.to_dict() for t in self.tokens],
            "contour": [c.to_dict() for c in self.contour],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VocalScore:
        if not isinstance(raw, dict):
            raise VocalValidationError("VocalScore payload must be a JSON object.")
        tempo_pts = tuple(
            TempoPoint(
                beat=float(p["beat"]),
                bpm=float(p["bpm"]),
                mode=str(p.get("mode", "a_tempo")),
                hold_sec=float(p.get("hold_sec", 0.0)),
            )
            for p in raw.get("tempo_points", ())
        )
        score = cls(
            language=str(raw["language"]),
            sample_rate=int(raw["sample_rate"]),
            duration_s=float(raw["duration_s"]),
            tokens=tuple(VocalToken.from_dict(t) for t in raw.get("tokens", ())),
            contour=tuple(PitchContourPoint.from_dict(c) for c in raw.get("contour", ())),
            tempo_points=tempo_pts,
            source_name=str(raw.get("source_name", "")),
        )
        score.validate()
        return score

    def to_midi_file(self, path: str | Path, ppq: int = 480) -> Path:
        """Export VocalScore to MIDI Type 1 with TempoMap, lyrics, and micro-pitch bends."""
        self.validate()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tmap = TempoMap(self.tempo_points)
        total_beats = max(
            (t.start_beat + t.duration_beats for t in self.tokens),
            default=1.0,
        )

        mid = mido.MidiFile(type=1, ticks_per_beat=ppq)

        tempo_track = mido.MidiTrack()
        mid.tracks.append(tempo_track)
        tempo_track.append(mido.MetaMessage("track_name", name="TempoMap", time=0))
        prev_tick = 0
        for tick, bpm in tmap.to_midi_tempo_events(total_beats=total_beats, ppq=ppq):
            delta = max(0, tick - prev_tick)
            tempo_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=delta))
            prev_tick = tick
        tempo_track.append(mido.MetaMessage("end_of_track", time=0))

        vocal_track = mido.MidiTrack()
        mid.tracks.append(vocal_track)
        vocal_track.append(mido.MetaMessage("track_name", name="VocalMelody", time=0))
        vocal_track.append(mido.Message("program_change", program=52, channel=0, time=0))

        events: list[tuple[int, int, mido.Message | mido.MetaMessage]] = []
        for tok in self.tokens:
            start_tick = max(0, int(round(tok.start_beat * ppq)))
            end_tick = max(start_tick + 1, int(round((tok.start_beat + tok.duration_beats) * ppq)))
            if tok.kind == "breath":
                events.append((start_tick, 0, mido.MetaMessage("lyrics", text="<BREATH>", time=0)))
                continue
            if tok.kind != "syllable" or tok.midi_note is None:
                continue

            # Standard +/-2 semitone pitch-bend wheel range (+/-200 cents -> +/-8191).
            bend = int(round(max(-200.0, min(200.0, tok.cents_offset)) / 200.0 * 8191.0))
            velocity = int(round(max(24.0, min(120.0, (tok.energy_db + 55.0) * 2.2))))
            events.append((start_tick, 0, mido.MetaMessage("lyrics", text=_to_midi_lyrics_text(tok.text), time=0)))
            events.append((start_tick, 1, mido.Message("pitchwheel", pitch=bend, channel=0, time=0)))
            events.append(
                (start_tick, 2, mido.Message("note_on", note=tok.midi_note, velocity=velocity, channel=0, time=0))
            )
            events.append(
                (end_tick, 0, mido.Message("note_off", note=tok.midi_note, velocity=0, channel=0, time=0))
            )

        events.sort(key=lambda item: (item[0], item[1]))
        cursor = 0
        for abs_tick, _, msg in events:
            delta = max(0, abs_tick - cursor)
            vocal_track.append(msg.copy(time=delta))
            cursor = abs_tick
        vocal_track.append(mido.MetaMessage("end_of_track", time=0))

        mid.save(str(out_path))
        return out_path
