"""Czysty, bez-zależnościowy eksporter Standard MIDI File (SMF Type 1) dla 4 agentów + opcjonalnej melodii."""

from __future__ import annotations

import struct
from pathlib import Path

from .generator import ArrangementState
from .schema import PerformanceEvent

PPQ = 480  # Ticks per quarter note

# Mapowanie instrument -> (kanał MIDI 0..15, numer programu GM 0..127, nazwa ścieżki)
INSTRUMENT_MIDI_MAP: dict[str, tuple[int, int, str]] = {
    "piano": (0, 0, "Piano (Acoustic Grand)"),
    "bass": (1, 32, "Bass (Acoustic Contrabass)"),
    "brass": (2, 59, "Brass (Muted/Soft Trumpet)"),
    "drums": (9, 0, "Drums (GM Channel 10)"),
    "sax": (4, 66, "Tenor Sax"),
    "strings": (5, 48, "Strings (Ensemble)"),
    "woodwinds": (6, 71, "Woodwinds (Clarinet)"),
    "horns": (7, 60, "French Horns"),
    "guitar": (8, 26, "Electric Guitar (Jazz)"),
    "vocal_guide": (3, 73, "Vocal Guide (Flute/Lead)"),
}


def _encode_vlq(value: int) -> bytes:
    """Koduje liczbę całkowitą w formacie MIDI Variable-Length Quantity."""
    if value < 0:
        value = 0
    out = [value & 0x7F]
    value >>= 7
    while value > 0:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.reverse()
    return bytes(out)


def _build_track(events: list[tuple[int, bytes]]) -> bytes:
    """Buduje blok MTrk ze zdarzeń (abs_tick, raw_midi_bytes)."""
    events_sorted = sorted(events, key=lambda x: x[0])
    body = bytearray()
    last_tick = 0
    for tick, payload in events_sorted:
        delta = max(0, tick - last_tick)
        body.extend(_encode_vlq(delta))
        body.extend(payload)
        last_tick = max(last_tick, tick)
    # Meta-event End of Track
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _beat_and_micro_to_tick(musical_beat: float, micro_ms: float, bpm: float) -> int:
    ms_per_beat = 60000.0 / bpm
    total_beats = musical_beat + (micro_ms / ms_per_beat)
    return max(0, int(round(total_beats * PPQ)))


def export_to_midi(
    state: ArrangementState,
    events: list[PerformanceEvent],
    output_path: str | Path,
    include_vocal_guide: bool = False,
) -> Path:
    """Zapisuje wielościeżkowy plik MIDI Type 1 gotowy do odsłuchu w CoreAudio / sfizz / DAW."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tempo_map = state.active_tempo_map()
    total_beats = float(state.lead_sheet.total_bars * state.lead_sheet.beats_per_bar)
    num, den = state.lead_sheet.time_signature
    den_pow = {2: 1, 4: 2, 8: 3, 16: 4}[den]

    # Ścieżka 0: Tytuł + Metrum + pełna krzywa tempa (rubato, ritardando, fermaty!)
    meta_events: list[tuple[int, bytes]] = [
        (0, b"\xFF\x03" + _encode_vlq(len(state.lead_sheet.title.encode("utf-8"))) + state.lead_sheet.title.encode("utf-8")),
        (0, b"\xFF\x58\x04" + bytes([num, den_pow, 24, 8])),
    ]
    for tick, local_bpm in tempo_map.to_midi_tempo_events(total_beats=total_beats, ppq=PPQ):
        us_per_quarter = int(round(60_000_000 / max(8.0, local_bpm)))
        meta_events.append((tick, b"\xFF\x51\x03" + struct.pack(">I", us_per_quarter)[1:]))
    tracks: list[bytes] = [_build_track(meta_events)]

    # Grupowanie zdarzeń per instrument
    played = [k for k in INSTRUMENT_MIDI_MAP if k != "vocal_guide"]
    by_inst: dict[str, list[PerformanceEvent]] = {k: [] for k in played}
    for ev in events:
        if ev.instrument in by_inst:
            by_inst[ev.instrument].append(ev)

    for inst_name in played:
        if not by_inst[inst_name]:
            continue
        ch, prog, label = INSTRUMENT_MIDI_MAP[inst_name]
        raw_evs: list[tuple[int, bytes]] = [
            (0, b"\xFF\x03" + _encode_vlq(len(label)) + label.encode("ascii")),
        ]
        if inst_name != "drums":
            raw_evs.append((0, bytes([0xC0 | ch, prog])))
            # Domyślny Volume CC7 i Expression CC11
            vol = {"bass": 104, "brass": 86, "strings": 84, "woodwinds": 80, "horns": 78, "sax": 104, "guitar": 82}.get(inst_name, 92)
            raw_evs.append((0, bytes([0xB0 | ch, 7, vol])))
            raw_evs.append((0, bytes([0xB0 | ch, 11, 100])))

        for ev in by_inst[inst_name]:
            local_bpm = tempo_map.bpm_at(ev.musical_beat)
            start_tick = _beat_and_micro_to_tick(ev.musical_beat, ev.micro_timing_ms, local_bpm)
            dur_ticks = max(20, int(round(ev.duration_beats * PPQ)))
            end_tick = start_tick + dur_ticks

            # Ciągłe krzywe ekspresji (np. CC11 dla trąbek, CC64 sustain dla rubato_solo)
            for curve in ev.curves:
                for offset_b, val in curve.points:
                    c_beat = ev.musical_beat + offset_b
                    c_tick = _beat_and_micro_to_tick(c_beat, ev.micro_timing_ms, tempo_map.bpm_at(c_beat))
                    raw_evs.append((c_tick, bytes([0xB0 | ch, curve.cc_number, max(0, min(127, val))])))

            raw_evs.append((start_tick, bytes([0x90 | ch, ev.midi_note, ev.velocity])))
            raw_evs.append((end_tick, bytes([0x80 | ch, ev.midi_note, 0])))

        tracks.append(_build_track(raw_evs))

    # Opcjonalna ścieżka pomocnicza z melodią wokalu (do odsłuchu bez śpiewania)
    if include_vocal_guide:
        ch, prog, label = INSTRUMENT_MIDI_MAP["vocal_guide"]
        raw_evs = [
            (0, b"\xFF\x03" + _encode_vlq(len(label)) + label.encode("ascii")),
            (0, bytes([0xC0 | ch, prog])),
            (0, bytes([0xB0 | ch, 7, 98])),
        ]
        bpb = state.lead_sheet.beats_per_bar
        for bar in state.lead_sheet.bars:
            for mn in bar.vocal_melody:
                abs_b = (bar.bar_number - 1) * bpb + mn.beat_offset
                st = _beat_and_micro_to_tick(abs_b, 0.0, tempo_map.bpm_at(abs_b))
                en = st + max(20, int(round(mn.duration_beats * 0.9 * PPQ)))
                raw_evs.append((st, bytes([0x90 | ch, mn.midi_note, 88])))
                raw_evs.append((en, bytes([0x80 | ch, mn.midi_note, 0])))
        tracks.append(_build_track(raw_evs))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQ)
    path.write_bytes(header + b"".join(tracks))
    return path
