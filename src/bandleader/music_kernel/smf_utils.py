"""Minimal Standard MIDI File (Format 0) writer with exact wall-clock timing and CC events."""

from __future__ import annotations

import struct
from pathlib import Path

from bandleader.music_kernel.phrase_composer import CCEvent
from bandleader.music_kernel.schema import ScoreNote


def _encode_vlq(value: int) -> bytes:
    buf = [value & 0x7F]
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def write_smf_type0(
    out_path: Path,
    notes: list[ScoreNote],
    cc_events: list[CCEvent] | None = None,
    tempo_bpm: float = 120.0,
    ppq: int = 480,
) -> Path:
    """Write a Standard MIDI File (Format 0) with exact wall-clock timing and CC1/CC11 events."""
    ticks_per_sec = (tempo_bpm / 60.0) * ppq
    events: list[tuple[int, int, bytes]] = []

    us_per_quarter = int(round(60_000_000.0 / tempo_bpm))
    events.append((0, -1, b"\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big")))

    for cc in cc_events or []:
        tick = max(0, int(round(cc.time_s * ticks_per_sec)))
        status = 0xB0 | (cc.channel & 0x0F)
        events.append((tick, 0, bytes([status, cc.cc & 0x7F, max(0, min(127, cc.value))])))

    # Prevent same-pitch MIDI overlaps where a legato Note OFF from a previous
    # note arrives after a re-attack Note ON and truncates the new note.
    by_pitch: dict[int, list[tuple[int, int, int]]] = {}
    for n in notes:
        t_on = max(0, int(round(n.start_s * ticks_per_sec)))
        t_off = max(t_on + 1, int(round(n.end_s * ticks_per_sec)))
        vel = max(1, min(127, n.velocity))
        pitch = max(0, min(127, n.midi_pitch))
        by_pitch.setdefault(pitch, []).append((t_on, t_off, vel))

    for pitch, items in by_pitch.items():
        items.sort(key=lambda x: (x[0], x[1]))
        for idx, (t_on, t_off, vel) in enumerate(items):
            if idx + 1 < len(items):
                next_on = items[idx + 1][0]
                if t_off > next_on:
                    t_off = max(t_on + 1, next_on)
            # Event priority: Note OFF (1) sorts before Note ON (2) at identical ticks.
            events.append((t_on, 2, bytes([0x90, pitch, vel])))
            events.append((t_off, 1, bytes([0x80, pitch, 0])))

    events.sort(key=lambda e: (e[0], e[1]))

    track_data = bytearray()
    prev_tick = 0
    for tick, _, payload in events:
        delta = max(0, tick - prev_tick)
        track_data.extend(_encode_vlq(delta))
        track_data.extend(payload)
        prev_tick = tick
    track_data.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHhh", 6, 0, 1, ppq)
    track_chunk = b"MTrk" + struct.pack(">I", len(track_data)) + bytes(track_data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + track_chunk)
    return out_path
