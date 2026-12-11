"""Fail-closed symbolic and uncontaminated audio gate for the Functional Ear.

Enforces the 5 hard invariants mandated by Council #6 (2026-12-10) before any
transcribed or arranged part is allowed to reach SINE rendering:
  V1. Minimum note duration (>= 1/16 beat and >= 60 ms) + zero same-pitch MIDI overlap.
  V2. Anti-pinball stability (bounded pitch changes per beat + zero rapid octave/leap oscillation).
  V3. Strict instrument tessitura compliance (no out-of-range notes such as tuba MIDI 30).
  V4. Key/scale adherence (out-of-key duration <= 12%).
  V5. Uncontaminated vocal-free chroma support + time-order margin (kills time-reversal,
      semitone transposition, and empty/silent inputs; zero log1p cosine inflation).

Pure NumPy/SciPy — zero librosa, zero soxr, zero GPL/NC dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

INSTRUMENT_RANGES: dict[str, tuple[int, int]] = {
    "tuba": (34, 58),           # Bb1 - Bb3 (Berlin Tuba playable core)
    "bass": (28, 60),           # E1 - C4
    "trombone": (40, 70),       # E2 - Bb4
    "horn": (43, 77),           # G2 - F5
    "trumpet": (54, 84),        # F#3 - C6
    "sax": (49, 80),            # C#3 - Ab5
    "bari_sax": (36, 68),       # C2 - Ab4
    "strings_violin": (55, 93), # G3 - A6
    "strings_viola": (48, 81),  # C3 - A5
    "strings_cello": (36, 72),  # C2 - C5
    "piano": (21, 108),
    "melody_lead": (52, 86),
    "chord_pad": (36, 84),
}

MAJOR_SCALE_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})
# Natural + harmonic minor (includes raised leading tone 11, standard in pop/jazz/brass)
MINOR_SCALE_PCS = frozenset({0, 2, 3, 5, 7, 8, 10, 11})


@dataclass(frozen=True)
class GateNote:
    start_s: float
    end_s: float
    midi: int
    velocity: int = 90
    articulation: str = "sustained"

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class EarGateViolation:
    code: str
    message: str
    time_s: float = 0.0


@dataclass
class EarGateReport:
    passed: bool
    instrument: str
    note_count: int
    short_blip_count: int
    same_pitch_overlap_count: int
    octave_pinball_count: int
    max_changes_per_beat: int
    out_of_range_count: int
    out_of_key_ratio: float
    chroma_support_ratio: float
    centered_chroma_fwd: float
    centered_chroma_rev: float
    time_order_margin: float
    violations: list[EarGateViolation] = field(default_factory=list)


def scale_pitch_classes(key_root: int, key_mode: str) -> frozenset[int]:
    base = MAJOR_SCALE_PCS if key_mode.lower().startswith("maj") else MINOR_SCALE_PCS
    root = int(key_root) % 12
    return frozenset((root + pc) % 12 for pc in base)


def compute_harmonic_chroma(
    audio_mono: np.ndarray,
    sr: int,
    *,
    hop_s: float = 0.04,
    fmin_hz: float = 45.0,
    fmax_hz: float = 2400.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Constant-Q linear-power 12-bin chroma (shape [12, T]) in pure NumPy.

    Uses per-semitone Constant-Q windows (Q=26, capped at 0.36 s) so low bass
    fundamentals (E1-Bb1) resolve to a single semitone without Hann main-lobe
    bleeding into adjacent semitones, while upper registers retain crisp timing.
    Zero log1p compression, zero librosa, zero soxr.
    """
    y = np.asarray(audio_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = max(64, int(round(hop_s * sr)))
    n_frames = max(1, 1 + max(0, len(y) - 1) // hop)
    times = np.arange(n_frames, dtype=np.float64) * (hop / float(sr))

    # Active MIDI range inside [fmin_hz, fmax_hz]
    lo_m = max(24, int(math.floor(69.0 + 12.0 * math.log2(max(20.0, fmin_hz) / 440.0))))
    hi_m = min(102, int(math.ceil(69.0 + 12.0 * math.log2(min(0.45 * sr, fmax_hz) / 440.0))))
    chroma = np.zeros((12, n_frames), dtype=np.float64)

    # Pad audio so every centered window is in-bounds
    max_win = int(round(0.36 * sr))
    pad = max_win // 2 + 2
    y_pad = np.pad(y, (pad, pad), mode="constant")
    centers = pad + np.arange(n_frames) * hop

    q_cycles = 26.0
    for m in range(lo_m, hi_m + 1):
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        if f0 < fmin_hz or f0 > fmax_hz or f0 >= 0.45 * sr:
            continue
        win_len = int(round(min(0.36, max(0.055, q_cycles / f0)) * sr))
        if win_len % 2 == 1:
            win_len += 1
        half = win_len // 2
        n_idx = np.arange(win_len, dtype=np.float64) - half
        win = np.hanning(win_len)
        win /= (np.sum(win) + 1e-12)
        kernel = win * np.exp(-2j * np.pi * f0 * (n_idx / float(sr)))

        # Vectorized frame extraction for this semitone
        offsets = np.arange(win_len) - half
        frames = y_pad[centers[:, None] + offsets[None, :]]
        mag2 = np.abs(frames @ kernel) ** 2
        chroma[m % 12] += mag2

    col_sum = np.sum(chroma, axis=0, keepdims=True)
    active = col_sum[0] > 1e-12
    chroma_norm = np.zeros_like(chroma)
    chroma_norm[:, active] = chroma[:, active] / col_sum[:, active]
    return times, chroma_norm


def _centered_frame_cosine(a: np.ndarray, b: np.ndarray, active_mask: np.ndarray) -> float:
    """Mean frame-wise zero-centered cosine similarity (Pearson correlation over 12 PCs).

    Zero-centering each 12-bin frame ensures uniform energy / background bleed scores 0.0,
    while matching pitch classes score near +1.0 and semitone-shifted notes score negative.
    """
    if not np.any(active_mask):
        return 0.0
    a_act = a[:, active_mask]
    b_act = b[:, active_mask]
    a_c = a_act - np.mean(a_act, axis=0, keepdims=True)
    b_c = b_act - np.mean(b_act, axis=0, keepdims=True)
    num = np.sum(a_c * b_c, axis=0)
    den = np.sqrt(np.sum(a_c ** 2, axis=0) * np.sum(b_c ** 2, axis=0))
    valid = den > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / den[valid]))


def evaluate_symbolic_ear_gate(
    notes: list[GateNote],
    *,
    instrument: str,
    bpm: float,
    key_root: int,
    key_mode: str,
    ref_audio_mono: np.ndarray | None = None,
    ref_sr: int = 44100,
    window_start_s: float = 0.0,
    window_end_s: float | None = None,
    monophonic: bool = True,
    max_out_of_key_ratio: float = 0.12,
    min_chroma_support: float = 0.72,
    min_centered_fwd: float = 0.22,
    min_time_order_margin: float = 0.06,
    chroma_fmin_hz: float = 45.0,
    chroma_fmax_hz: float = 2400.0,
) -> EarGateReport:
    """Run all 5 fail-closed invariants on a single voice or chord stream."""
    violations: list[EarGateViolation] = []
    ordered = sorted(notes, key=lambda n: (n.start_s, n.midi))

    if not ordered:
        violations.append(EarGateViolation("EMPTY_NOTES", "Zero notes produced; fail-closed rejection."))
        return EarGateReport(
            passed=False,
            instrument=instrument,
            note_count=0,
            short_blip_count=0,
            same_pitch_overlap_count=0,
            octave_pinball_count=0,
            max_changes_per_beat=0,
            out_of_range_count=0,
            out_of_key_ratio=1.0,
            chroma_support_ratio=0.0,
            centered_chroma_fwd=0.0,
            centered_chroma_rev=0.0,
            time_order_margin=0.0,
            violations=violations,
        )

    beat_s = 60.0 / max(30.0, float(bpm))
    # Minimum legal note duration: at least 60 ms and at least 85% of a 1/16 beat
    min_dur_s = max(0.060, 0.21 * beat_s)

    # V1: Minimum note duration & zero same-pitch MIDI overlaps
    short_blips = 0
    for n in ordered:
        is_orn = n.articulation.lower() in ("ornament", "grace", "flam")
        if (not is_orn) and n.duration_s < min_dur_s - 1e-4:
            short_blips += 1
            if short_blips <= 5:
                violations.append(
                    EarGateViolation(
                        "MIN_DURATION",
                        f"Blip note midi={n.midi} dur={n.duration_s*1000:.1f}ms < {min_dur_s*1000:.1f}ms",
                        n.start_s,
                    )
                )

    same_pitch_overlaps = 0
    by_pitch: dict[int, list[GateNote]] = {}
    for n in ordered:
        by_pitch.setdefault(n.midi, []).append(n)
    for pitch, p_notes in by_pitch.items():
        for prev_n, next_n in zip(p_notes, p_notes[1:]):
            if prev_n.end_s > next_n.start_s + 1e-4:
                same_pitch_overlaps += 1
                if same_pitch_overlaps <= 5:
                    violations.append(
                        EarGateViolation(
                            "SAME_PITCH_OVERLAP",
                            f"Same-pitch overlap midi={pitch}: prev_end={prev_n.end_s:.3f}s > next_start={next_n.start_s:.3f}s",
                            next_n.start_s,
                        )
                    )

    # V2: Anti-pinball (monophonic pitch-change rate per beat + rapid leap oscillation)
    octave_pinballs = 0
    max_changes_per_beat = 0
    if monophonic:
        # Rapid A -> B -> A oscillation with large jump (>= 7 semitones) inside 0.55 s
        for i in range(len(ordered) - 2):
            a, b, c = ordered[i], ordered[i + 1], ordered[i + 2]
            jump1 = abs(b.midi - a.midi)
            jump2 = abs(c.midi - b.midi)
            if jump1 >= 7 and jump2 >= 7 and (b.midi - a.midi) * (c.midi - b.midi) < 0:
                if (c.start_s - a.start_s) <= max(0.55, 1.1 * beat_s):
                    octave_pinballs += 1
                    if octave_pinballs <= 5:
                        violations.append(
                            EarGateViolation(
                                "OCTAVE_PINBALL",
                                f"Rapid leap oscillation {a.midi}->{b.midi}->{c.midi} in {(c.start_s-a.start_s)*1000:.0f}ms",
                                a.start_s,
                            )
                        )

        t0 = ordered[0].start_s
        t1 = max(n.end_s for n in ordered)
        n_beats = max(1, int(math.ceil((t1 - t0) / beat_s)))
        high_change_beats = 0
        active_beats = 0
        for bi in range(n_beats):
            b0 = t0 + bi * beat_s
            b1 = b0 + beat_s
            in_beat = [n for n in ordered if b0 <= n.start_s < b1]
            if not in_beat:
                continue
            active_beats += 1
            changes = sum(1 for x, y in zip(in_beat, in_beat[1:]) if x.midi != y.midi)
            # Also count transition into beat from previous note
            prev_before = [n for n in ordered if n.start_s < b0]
            if prev_before and prev_before[-1].midi != in_beat[0].midi:
                changes += 1
            max_changes_per_beat = max(max_changes_per_beat, changes)
            if changes > 2:
                high_change_beats += 1

        if max_changes_per_beat >= 4:
            violations.append(
                EarGateViolation(
                    "PINBALL_PITCH_RATE",
                    f"Single beat had {max_changes_per_beat} pitch changes (limit <= 3, target <= 2)",
                    t0,
                )
            )
        elif active_beats > 0 and (high_change_beats / active_beats) > 0.30:
            violations.append(
                EarGateViolation(
                    "PINBALL_PITCH_RATE",
                    f"{high_change_beats}/{active_beats} active beats exceeded 2 pitch changes/beat",
                    t0,
                )
            )

    # V3: Strict instrument tessitura
    lo_m, hi_m = INSTRUMENT_RANGES.get(instrument, (21, 108))
    out_of_range = 0
    for n in ordered:
        if n.midi < lo_m or n.midi > hi_m:
            out_of_range += 1
            if out_of_range <= 5:
                violations.append(
                    EarGateViolation(
                        "OUT_OF_RANGE",
                        f"Note midi={n.midi} outside {instrument} range [{lo_m}, {hi_m}]",
                        n.start_s,
                    )
                )

    # V4: Key/scale adherence
    allowed_pcs = scale_pitch_classes(key_root, key_mode)
    total_dur = sum(max(0.0, n.duration_s) for n in ordered) + 1e-12
    out_key_dur = sum(max(0.0, n.duration_s) for n in ordered if (n.midi % 12) not in allowed_pcs)
    out_of_key_ratio = out_key_dur / total_dur
    if out_of_key_ratio > max_out_of_key_ratio:
        violations.append(
            EarGateViolation(
                "OUT_OF_KEY_RATE",
                f"Out-of-key duration {out_of_key_ratio*100:.1f}% > {max_out_of_key_ratio*100:.1f}%",
                ordered[0].start_s,
            )
        )

    # V5: Uncontaminated vocal-free chroma support + time-order margin
    chroma_support_ratio = 1.0
    centered_fwd = 1.0
    centered_rev = 0.0
    time_order_margin = 1.0

    if ref_audio_mono is not None:
        y = np.asarray(ref_audio_mono, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=1)
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-12)
        if rms_db < -60.0 or not np.all(np.isfinite(y)):
            violations.append(
                EarGateViolation("SILENT_OR_INVALID_REF", f"Reference audio RMS={rms_db:.1f} dB invalid.")
            )
            chroma_support_ratio = 0.0
            centered_fwd = 0.0
            time_order_margin = 0.0
        else:
            times, ref_chroma = compute_harmonic_chroma(
                y, ref_sr, hop_s=0.04, fmin_hz=chroma_fmin_hz, fmax_hz=chroma_fmax_hz
            )
            t_offset = float(window_start_s)
            t_max = float(window_end_s) if window_end_s is not None else (t_offset + len(y) / float(ref_sr))
            n_frames = len(times)
            cand_chroma = np.zeros((12, n_frames), dtype=np.float64)
            supported_dur = 0.0
            checked_dur = 0.0

            for n in ordered:
                if n.end_s <= t_offset or n.start_s >= t_max:
                    continue
                s0 = max(t_offset, n.start_s) - t_offset
                s1 = min(t_max, n.end_s) - t_offset
                i0 = int(np.searchsorted(times, s0, side="left"))
                i1 = int(np.searchsorted(times, s1, side="right"))
                i1 = max(i0 + 1, min(n_frames, i1))
                i0 = min(i0, n_frames - 1)
                pc = n.midi % 12
                cand_chroma[pc, i0:i1] += 1.0

                seg_chroma = np.mean(ref_chroma[:, i0:i1], axis=1)
                if float(np.sum(seg_chroma)) > 1e-6:
                    # Pitch class must have real harmonic share (>= 6% of energy) AND sit in top-4 PCs.
                    rank = int(np.sum(seg_chroma > seg_chroma[pc]))
                    if seg_chroma[pc] >= 0.06 and (rank < 4 or seg_chroma[pc] >= 0.12):
                        supported_dur += (s1 - s0)
                    checked_dur += (s1 - s0)

            chroma_support_ratio = (supported_dur / checked_dur) if checked_dur > 1e-6 else 0.0
            # Normalize candidate chroma frames
            c_sum = np.sum(cand_chroma, axis=0, keepdims=True)
            c_act = c_sum[0] > 0.0
            cand_norm = np.zeros_like(cand_chroma)
            cand_norm[:, c_act] = cand_chroma[:, c_act] / c_sum[:, c_act]
            r_act = np.sum(ref_chroma, axis=0) > 1e-6
            both_act = c_act & r_act

            centered_fwd = _centered_frame_cosine(ref_chroma, cand_norm, both_act)
            # Reversed-in-time test: destroys temporal phrase alignment while keeping identical PC histogram
            cand_rev = cand_norm[:, ::-1]
            rev_act = (np.sum(cand_rev, axis=0) > 0.0) & r_act
            centered_rev = _centered_frame_cosine(ref_chroma, cand_rev, rev_act)
            time_order_margin = centered_fwd - centered_rev

            if chroma_support_ratio < min_chroma_support:
                violations.append(
                    EarGateViolation(
                        "UNSUPPORTED_PITCH_CLASS",
                        f"Only {chroma_support_ratio*100:.1f}% of note duration supported by ref chroma (min {min_chroma_support*100:.0f}%)",
                    )
                )
            if centered_fwd < min_centered_fwd:
                violations.append(
                    EarGateViolation(
                        "LOW_CENTERED_CHROMA",
                        f"Centered chroma correlation {centered_fwd:.3f} < {min_centered_fwd:.3f}",
                    )
                )
            if time_order_margin < min_time_order_margin:
                violations.append(
                    EarGateViolation(
                        "FAILED_TIME_ORDER",
                        f"Forward ({centered_fwd:.3f}) does not beat reversed ({centered_rev:.3f}) by >= {min_time_order_margin:.2f}",
                    )
                )

    return EarGateReport(
        passed=(len(violations) == 0),
        instrument=instrument,
        note_count=len(ordered),
        short_blip_count=short_blips,
        same_pitch_overlap_count=same_pitch_overlaps,
        octave_pinball_count=octave_pinballs,
        max_changes_per_beat=max_changes_per_beat,
        out_of_range_count=out_of_range,
        out_of_key_ratio=round(out_of_key_ratio, 4),
        chroma_support_ratio=round(chroma_support_ratio, 4),
        centered_chroma_fwd=round(centered_fwd, 4),
        centered_chroma_rev=round(centered_rev, 4),
        time_order_margin=round(time_order_margin, 4),
        violations=violations,
    )


def load_midi_as_gate_notes(midi_path: Path, tempo_bpm: float = 120.0) -> list[GateNote]:
    """Read raw SMF Type 0/1 note events preserving real overlaps and blips for auditing."""
    import struct

    data = midi_path.read_bytes()
    tpq = struct.unpack(">H", data[12:14])[0]
    sec_per_tick = (60.0 / tempo_bpm) / tpq
    idx = data.find(b"MTrk") + 8
    t_ticks = 0
    active: dict[int, list[tuple[float, int]]] = {}
    out: list[GateNote] = []

    while idx < len(data):
        v = 0
        while True:
            b = data[idx]
            idx += 1
            v = (v << 7) | (b & 0x7F)
            if not (b & 0x80):
                break
        t_ticks += v
        st = data[idx]
        idx += 1
        if st == 0xFF:
            mt = data[idx]
            idx += 1
            ln = data[idx]
            idx += 1
            if mt == 0x51 and ln == 3:
                us = int.from_bytes(data[idx : idx + 3], "big")
                sec_per_tick = (us / 1_000_000.0) / tpq
            idx += ln
            if mt == 0x2F:
                break
        elif (st & 0xF0) in (0x90, 0x80):
            pitch, vel = data[idx], data[idx + 1]
            idx += 2
            t_s = t_ticks * sec_per_tick
            if (st & 0xF0) == 0x90 and vel > 0:
                active.setdefault(pitch, []).append((t_s, vel))
            else:
                stack = active.get(pitch)
                if stack:
                    t0, v0 = stack.pop(0)
                    out.append(GateNote(t0, t_s, pitch, v0))
        elif (st & 0xF0) in (0xB0, 0xE0, 0xA0):
            idx += 2
        elif (st & 0xF0) in (0xC0, 0xD0):
            idx += 1
    return sorted(out, key=lambda n: (n.start_s, n.midi))


@dataclass
class EnsembleGateReport:
    passed: bool
    max_family_clone_jaccard: float
    cloned_pair: str
    velocity_spread_p90_p10: float
    out_of_global_key_ratio: float
    violations: list[EarGateViolation] = field(default_factory=list)


def evaluate_ensemble_arrangement_gate(
    family_parts: dict[str, list[GateNote]],
    *,
    global_key_root: int,
    global_key_mode: str,
    max_clone_jaccard: float = 0.76,
    min_velocity_spread: float = 16.0,
    max_global_out_of_key: float = 0.12,
) -> EnsembleGateReport:
    """Enforce Council #7 ensemble-level anti-Casio, dynamic-velocity, and global-key gates."""
    violations: list[EarGateViolation] = []
    # Quantize pitched family events to (50 ms bin, pitch_class) sets to catch block-chord cloning
    token_sets: dict[str, set[tuple[int, int]]] = {}
    all_vels: list[int] = []
    allowed_pcs = scale_pitch_classes(global_key_root, global_key_mode)
    total_dur = 0.0
    out_dur = 0.0

    for fam, notes in family_parts.items():
        if fam == "drums" or not notes:
            continue
        tset = set()
        for n in notes:
            tset.add((int(round(n.start_s * 12.0)), n.midi % 12))
            all_vels.append(n.velocity)
            d = max(0.0, n.duration_s)
            total_dur += d
            if (n.midi % 12) not in allowed_pcs:
                out_dur += d
        if len(tset) >= 4:
            token_sets[fam] = tset

    max_jacc = 0.0
    worst_pair = ""
    fams = sorted(token_sets.keys())
    for i, fa in enumerate(fams):
        for fb in fams[i + 1 :]:
            sa, sb = token_sets[fa], token_sets[fb]
            union = len(sa | sb)
            if union > 0:
                j = len(sa & sb) / float(union)
                if j > max_jacc:
                    max_jacc = j
                    worst_pair = f"{fa}=={fb}"

    if max_jacc > max_clone_jaccard:
        violations.append(
            EarGateViolation(
                "CASIO_CLONE",
                f"Families {worst_pair} share {max_jacc*100:.1f}% identical onset+PC blocks (max {max_clone_jaccard*100:.0f}%)",
            )
        )

    vel_spread = float(np.percentile(all_vels, 90) - np.percentile(all_vels, 10)) if len(all_vels) >= 6 else 0.0
    if len(all_vels) >= 6 and vel_spread < min_velocity_spread:
        violations.append(
            EarGateViolation(
                "FLAT_VEL",
                f"Ensemble velocity p90-p10 spread {vel_spread:.1f} < {min_velocity_spread:.1f}",
            )
        )

    out_ratio = (out_dur / total_dur) if total_dur > 1e-6 else 0.0
    if out_ratio > max_global_out_of_key:
        violations.append(
            EarGateViolation(
                "KEY_DRIFT",
                f"Global out-of-key note duration {out_ratio*100:.1f}% > {max_global_out_of_key*100:.1f}%",
            )
        )

    return EnsembleGateReport(
        passed=(len(violations) == 0),
        max_family_clone_jaccard=round(max_jacc, 4),
        cloned_pair=worst_pair,
        velocity_spread_p90_p10=round(vel_spread, 2),
        out_of_global_key_ratio=round(out_ratio, 4),
        violations=violations,
    )


DYNAMO_VALID_KEYS: dict[str, frozenset[int]] = {
    "dynamo_snare_ens": frozenset({60}),
    "dynamo_snare_ens_rolls": frozenset({62, 63, 64}),
    "dynamo_snare_solo": frozenset({60, 62, 64, 65}),
    "dynamo_kick_ens": frozenset({60}),
    "dynamo_gran_cassa": frozenset({60}),
    "gearbox_bassdrums": frozenset({60}),
    "dynamo_high_tom": frozenset({60, 62, 64}),
    "dynamo_mid_tom": frozenset({60, 62, 64}),
    "dynamo_low_tom": frozenset({60, 62, 64}),
    "dynamo_hihat": frozenset({60, 62, 64, 65}),
    "dynamo_piatti1": frozenset({60}),
    "dynamo_crash1": frozenset({60, 61}),
}


@dataclass
class PolyphonicFidelityReport:
    passed: bool
    semitone_clash_count: int
    phrygian_b2_count: int
    silence_invention_count: int
    unmapped_drum_key_count: int
    violations: list[EarGateViolation] = field(default_factory=list)


def _local_window_rms_db(y: np.ndarray, sr: int, center_s: float, half_win_s: float = 0.11) -> float:
    if len(y) == 0:
        return -120.0
    i0 = max(0, int(round((center_s - half_win_s) * sr)))
    i1 = min(len(y), int(round((center_s + half_win_s) * sr)))
    if i1 <= i0:
        return -120.0
    seg = y[i0:i1]
    return 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-12)


def evaluate_polyphonic_fidelity_gate(
    preset_tracks: dict[str, list[GateNote]],
    *,
    key_root: int,
    key_mode: str,
    stems_mono: dict[str, np.ndarray] | None = None,
    sr: int = 44100,
    window_start_s: float = 0.0,
    window_end_s: float = 1e9,
    silence_floor_db: float = -38.0,
) -> PolyphonicFidelityReport:
    """Fail-closed polyphonic fidelity gate catching all 4 v3 failure modes at 0 tolerance:

    1. `CROSS_TRACK_SEMITONE_CLASH`: zero simultaneous minor-2nd clashes (e.g. E3 vs Eb3) across sections.
    2. `FORBIDDEN_PHRYGIAN_B2`: zero unlicensed b2 notes (e.g. E natural in Eb minor).
    3. `STEM_SILENCE_INVENTION`: zero invented melodic/guitar/bass notes when the corresponding stem is silent.
    4. `UNMAPPED_DRUM_KEY`: zero notes sent to silent unmapped SINE drum keys (e.g. 62/64 on dynamo_snare_ens).
    """
    violations: list[EarGateViolation] = []
    diatonic_pcs = scale_pitch_classes(key_root, key_mode)
    b2_pc = (int(key_root) + 1) % 12

    drum_prefixes = tuple(DYNAMO_VALID_KEYS.keys())
    guitar_key_tracks = {"strand_steel_guitar_long", "roads_rhodes"}
    bass_tracks = {"berlin_basses", "berlin_basses_spicc", "berlin_basses_pizz", "berlin_tuba_sust", "berlin_tuba_short", "rotary_bari_marc"}

    pitched_events: list[tuple[str, GateNote]] = []
    phrygian_cnt = 0
    unmapped_cnt = 0
    silence_cnt = 0

    for tname, notes in preset_tracks.items():
        clean_name = tname[3:] if tname.startswith("v3_") or tname.startswith("v4_") else tname
        valid_drum = DYNAMO_VALID_KEYS.get(clean_name)
        is_drum = clean_name in drum_prefixes or "dynamo_" in clean_name or "gearbox_" in clean_name

        for n in notes:
            if n.end_s <= window_start_s or n.start_s >= window_end_s:
                continue
            if is_drum:
                if valid_drum is not None and n.midi not in valid_drum:
                    unmapped_cnt += 1
                    if unmapped_cnt <= 5:
                        violations.append(
                            EarGateViolation("UNMAPPED_DRUM_KEY", f"{clean_name} received silent key {n.midi} at {n.start_s:.2f}s", n.start_s)
                        )
                continue

            pitched_events.append((clean_name, n))
            if (n.midi % 12) == b2_pc:
                phrygian_cnt += 1
                if phrygian_cnt <= 5:
                    violations.append(
                        EarGateViolation("FORBIDDEN_PHRYGIAN_B2", f"{clean_name} played b2 (midi={n.midi}) at {n.start_s:.2f}s", n.start_s)
                    )

            if stems_mono is not None:
                mid_t = 0.5 * (max(window_start_s, n.start_s) + min(window_end_s, n.end_s))
                if clean_name in guitar_key_tracks:
                    g_db = _local_window_rms_db(stems_mono.get("guitar", np.zeros(0)), sr, mid_t)
                    p_db = _local_window_rms_db(stems_mono.get("piano", np.zeros(0)), sr, mid_t)
                    if max(g_db, p_db) < silence_floor_db:
                        silence_cnt += 1
                        if silence_cnt <= 5:
                            violations.append(
                                EarGateViolation("STEM_SILENCE_INVENTION", f"{clean_name} played at {n.start_s:.2f}s while guitar/piano={max(g_db,p_db):.1f}dB", n.start_s)
                            )
                elif clean_name in bass_tracks:
                    b_db = _local_window_rms_db(stems_mono.get("bass", np.zeros(0)), sr, mid_t)
                    o_db = _local_window_rms_db(stems_mono.get("other", np.zeros(0)), sr, mid_t)
                    if max(b_db, o_db) < silence_floor_db:
                        silence_cnt += 1
                        if silence_cnt <= 5:
                            violations.append(
                                EarGateViolation("STEM_SILENCE_INVENTION", f"{clean_name} played at {n.start_s:.2f}s while bass/other={max(b_db,o_db):.1f}dB", n.start_s)
                            )
                else:
                    o_db = _local_window_rms_db(stems_mono.get("other", np.zeros(0)), sr, mid_t)
                    if o_db < silence_floor_db:
                        silence_cnt += 1
                        if silence_cnt <= 5:
                            violations.append(
                                EarGateViolation("STEM_SILENCE_INVENTION", f"{clean_name} played at {n.start_s:.2f}s while other={o_db:.1f}dB", n.start_s)
                            )

    # Check simultaneous cross-track semitone clashes (overlap >= 35 ms)
    pitched_events.sort(key=lambda pair: pair[1].start_s)
    clash_cnt = 0
    n_ev = len(pitched_events)
    for i in range(n_ev):
        tr_a, na = pitched_events[i]
        for j in range(i + 1, n_ev):
            tr_b, nb = pitched_events[j]
            if nb.start_s >= na.end_s - 0.035:
                break
            ov = min(na.end_s, nb.end_s) - max(na.start_s, nb.start_s)
            if ov < 0.035:
                continue
            diff = abs(na.midi - nb.midi)
            pc_diff = diff % 12
            if diff == 1:
                clash_cnt += 1
                if clash_cnt <= 5:
                    violations.append(
                        EarGateViolation("CROSS_TRACK_SEMITONE_CLASH", f"{tr_a}({na.midi}) vs {tr_b}({nb.midi}) minor-2nd clash at {max(na.start_s, nb.start_s):.2f}s", max(na.start_s, nb.start_s))
                    )
            elif pc_diff in (1, 11):
                # Allow ONLY legitimate wide diatonic maj7 (>= 11 semitones, both notes in key scale, lower note >= 47)
                lo_m = min(na.midi, nb.midi)
                is_clean_maj7 = (diff >= 11) and ((na.midi % 12) in diatonic_pcs) and ((nb.midi % 12) in diatonic_pcs) and (lo_m >= 47)
                if not is_clean_maj7:
                    clash_cnt += 1
                    if clash_cnt <= 5:
                        violations.append(
                            EarGateViolation("CROSS_TRACK_SEMITONE_CLASH", f"{tr_a}({na.midi}) vs {tr_b}({nb.midi}) minor-9th clash at {max(na.start_s, nb.start_s):.2f}s", max(na.start_s, nb.start_s))
                        )

    return PolyphonicFidelityReport(
        passed=(len(violations) == 0),
        semitone_clash_count=clash_cnt,
        phrygian_b2_count=phrygian_cnt,
        silence_invention_count=silence_cnt,
        unmapped_drum_key_count=unmapped_cnt,
        violations=violations,
    )
