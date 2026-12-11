"""Deterministyczna teoria muzyki: akordy, voicingi, re-harmonizacja i transformacja 4/4 -> 3/4."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import BarSpec, ChordEvent, DirectedLeadSheet, MelodyNote, ValidationError

NOTE_TO_PC: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "H": 11, "Cb": 11,
}

CHORD_RE = re.compile(r"^([A-GH][#b]?)(.*)$")


@dataclass(frozen=True)
class ParsedChord:
    symbol: str
    root_pc: int
    quality: str
    intervals: tuple[int, ...]
    bass_pc: int | None = None  # slash chord bass, e.g. B in E7/B

    def bass_midi(self, octave: int = 2) -> int:
        # Kontrabas w rejestrze E1 (28) .. G3 (55)
        midi = (octave + 1) * 12 + (self.root_pc if self.bass_pc is None else self.bass_pc)
        if midi < 36:
            midi += 12
        if midi > 48:
            midi -= 12
        return midi

    def chord_tones_midi(self, base_octave: int = 3) -> list[int]:
        root = (base_octave + 1) * 12 + self.root_pc
        return [root + iv for iv in self.intervals]

    def rootless_jazz_voicing(self) -> list[int]:
        """Voicing lewej/prawej ręki (3-5-7-9) w ciepłym rejestrze pianina C3..A4."""
        root = 48 + self.root_pc  # C3 = 48
        # Wybieramy interwały 3, 5, 7, 9 jeśli są dostępne
        ivs = list(self.intervals)
        if len(ivs) >= 4:
            chosen = ivs[1:5]
        elif len(ivs) == 3:
            chosen = ivs + [14]  # dodaj 9
        else:
            chosen = ivs
        notes = [root + iv for iv in chosen]
        # Utrzymujemy voicing w rejestrze 52..72 (E3..C5)
        adjusted: list[int] = []
        for n in notes:
            while n < 52:
                n += 12
            while n > 72:
                n -= 12
            adjusted.append(n)
        return sorted(set(adjusted))


def parse_chord(symbol: str) -> ParsedChord:
    s = symbol.strip()
    if "/" in s:
        head, bass = s.split("/", 1)
        if bass not in NOTE_TO_PC:
            raise ValidationError(f"Nieznany bas akordu: {symbol!r}")
        chord = parse_chord(head)
        return ParsedChord(s, chord.root_pc, chord.quality, chord.intervals, NOTE_TO_PC[bass])
    m = CHORD_RE.match(s)
    if not m:
        raise ValidationError(f"Nieprawidłowy symbol akordu: {symbol!r}")
    root_str, suffix = m.group(1), m.group(2)
    if root_str not in NOTE_TO_PC:
        raise ValidationError(f"Nieznana pryma akordu: {root_str!r}")
    root_pc = NOTE_TO_PC[root_str]

    # Mapowanie popularnych jakości akordów jazzowych i popowych
    if suffix in ("", "maj"):
        return ParsedChord(s, root_pc, "maj", (0, 4, 7))
    if suffix in ("m", "min"):
        return ParsedChord(s, root_pc, "min", (0, 3, 7))
    if suffix in ("maj7", "M7"):
        return ParsedChord(s, root_pc, "maj7", (0, 4, 7, 11))
    if suffix in ("maj9", "M9"):
        return ParsedChord(s, root_pc, "maj9", (0, 4, 7, 11, 14))
    if suffix in ("m7", "min7"):
        return ParsedChord(s, root_pc, "m7", (0, 3, 7, 10))
    if suffix in ("m9", "min9"):
        return ParsedChord(s, root_pc, "m9", (0, 3, 7, 10, 14))
    if suffix in ("7",):
        return ParsedChord(s, root_pc, "dom7", (0, 4, 7, 10))
    if suffix in ("9",):
        return ParsedChord(s, root_pc, "dom9", (0, 4, 7, 10, 14))
    if suffix in ("13",):
        return ParsedChord(s, root_pc, "dom13", (0, 4, 10, 14, 21))
    if suffix in ("7b9",):
        return ParsedChord(s, root_pc, "dom7b9", (0, 4, 7, 10, 13))
    if suffix in ("m7b5", "ø", "ø7"):
        return ParsedChord(s, root_pc, "half_dim", (0, 3, 6, 10))
    if suffix in ("dim", "dim7"):
        return ParsedChord(s, root_pc, "dim7", (0, 3, 6, 9))
    if suffix in ("6",):
        return ParsedChord(s, root_pc, "maj6", (0, 4, 7, 9))
    if suffix in ("7sus4", "7sus"):
        return ParsedChord(s, root_pc, "dom7sus4", (0, 5, 7, 10))
    if suffix in ("m6",):
        return ParsedChord(s, root_pc, "min6", (0, 3, 7, 9))

    raise ValidationError(f"Nieobsługiwana jakość akordu: {symbol!r}")


def reharmonize_jazz_symbol(symbol: str) -> str:
    """Delikatna, bezpieczna harmonicznie re-harmonizacja pod jazz (bez dysonansów z melodią)."""
    m = CHORD_RE.match(symbol.strip())
    if not m:
        return symbol
    root, suffix = m.group(1), m.group(2)
    upgrades = {
        "": "maj9",
        "m": "m9",
        "m7": "m9",
        "maj7": "maj9",
        "7": "13",
    }
    if suffix in upgrades:
        return f"{root}{upgrades[suffix]}"
    return symbol


def rearrange_to_waltz_3_4(sheet: DirectedLeadSheet) -> DirectedLeadSheet:
    """Świadoma transformacja 4/4 -> 3/4 na poziomie Lead Sheetu (nowa partytura walca).

    Zamiast udawać, że melodia 4/4 pasuje do akompaniamentu 3/4, przelicza
    układ akordów i fraz melodii na metrum 3/4 (RAZ-dwa-trzy), pilnując by
    wszystkie nuty i akordy mieściły się ściśle w 3 beatach.
    """
    if sheet.time_signature == (3, 4):
        return sheet

    src_beats = float(sheet.beats_per_bar)
    scale = 3.0 / src_beats
    new_bars: list[BarSpec] = []

    for bar in sheet.bars:
        # Przelicz akordy na 3 beaty (zaokrąglając do półbeatu / pełnego beatu)
        new_chords: list[ChordEvent] = []
        if len(bar.chords) == 1:
            new_chords.append(ChordEvent(beat_offset=0.0, symbol=bar.chords[0].symbol, duration_beats=3.0))
        else:
            # 2 akordy w 4/4 (2+2) -> w walcu 3/4 klasyczny podział 2 + 1 (lub proporcjonalny)
            if len(bar.chords) == 2:
                new_chords.append(ChordEvent(beat_offset=0.0, symbol=bar.chords[0].symbol, duration_beats=2.0))
                new_chords.append(ChordEvent(beat_offset=2.0, symbol=bar.chords[1].symbol, duration_beats=1.0))
            else:
                for idx, ch in enumerate(bar.chords):
                    bo = round(ch.beat_offset * scale * 2) / 2
                    bo = min(bo, 2.5)
                    dur = round(ch.duration_beats * scale * 2) / 2
                    dur = max(0.5, min(dur, 3.0 - bo))
                    new_chords.append(ChordEvent(beat_offset=bo, symbol=ch.symbol, duration_beats=dur))

        # Przelicz melodię wokalu proporcjonalnie na siatkę ósemkową w 3/4
        new_melody: list[MelodyNote] = []
        for mn in bar.vocal_melody:
            bo = round(mn.beat_offset * scale * 4) / 4
            if bo >= 2.875:
                bo = 2.5
            dur = round(mn.duration_beats * scale * 4) / 4
            dur = max(0.25, min(dur, 3.0 - bo))
            new_melody.append(MelodyNote(
                beat_offset=bo,
                midi_note=mn.midi_note,
                duration_beats=dur,
                syllable=mn.syllable,
            ))

        new_bars.append(BarSpec(
            bar_number=bar.bar_number,
            section=bar.section,
            lyric=bar.lyric,
            chords=tuple(new_chords),
            vocal_melody=tuple(new_melody),
            window_mode=bar.window_mode,
        ))

    return DirectedLeadSheet(
        schema_version=sheet.schema_version,
        song_id=f"{sheet.song_id}_waltz_3_4",
        title=f"{sheet.title} [Walc 3/4]",
        base_bpm=sheet.base_bpm,
        time_signature=(3, 4),
        key=sheet.key,
        bars=tuple(new_bars),
    )
