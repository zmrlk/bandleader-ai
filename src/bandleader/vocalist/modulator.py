"""VocalScore pitch modulation and TD-PSOLA audio resynthesis (Step 0).

Transforms speech melody scores along the speech -> Sprechgesang -> singing
continuum, renders a pitched melody guide, and shifts voiced segments of real
speech recordings onto target notes using pure NumPy/SciPy TD-PSOLA while
leaving unvoiced consonants and breaths untouched.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .schema import (
    PitchContourPoint,
    VocalScore,
    VocalToken,
    VocalValidationError,
    assert_license_clean,
    midi_to_hz,
    note_name_to_midi,
)

SCALES: dict[str, tuple[int, ...]] = {
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
}


def _nearest_scale_midi(midi_float: float, root_midi: int, intervals: tuple[int, ...]) -> int:
    """Find the closest integer MIDI pitch belonging to the given scale."""
    root_pc = root_midi % 12
    allowed_pcs = frozenset((root_pc + iv) % 12 for iv in intervals)
    center = int(round(midi_float))
    best_note = center
    best_dist = 1e9
    for candidate in range(max(24, center - 6), min(108, center + 7)):
        if (candidate % 12) in allowed_pcs:
            dist = abs(candidate - midi_float)
            if dist < best_dist:
                best_dist = dist
                best_note = candidate
    return best_note


def _parse_target_notes(notes: Sequence[int | str]) -> list[int]:
    if not notes:
        raise VocalValidationError("target_notes must contain at least one note.")
    parsed: list[int] = []
    for item in notes:
        if isinstance(item, str):
            midi = note_name_to_midi(item)
        elif isinstance(item, int) and not isinstance(item, bool):
            midi = item
        else:
            raise VocalValidationError(f"Unsupported note specification: {item!r}.")
        if midi < 24 or midi > 108:
            raise VocalValidationError(f"Target vocal MIDI note {midi} out of range [24, 108].")
        parsed.append(midi)
    return parsed


def _rebuild_contour_for_tokens(
    original_contour: tuple[PitchContourPoint, ...],
    new_tokens: tuple[VocalToken, ...],
    flatten_ratio: float,
    vibrato_onset_s: float = 0.08,
) -> tuple[PitchContourPoint, ...]:
    """Warp frame-wise contour onto updated token target pitches with optional vibrato."""
    new_contour: list[PitchContourPoint] = []
    tok_idx = 0
    n_tok = len(new_tokens)

    for pt in original_contour:
        while tok_idx + 1 < n_tok and pt.time_s >= new_tokens[tok_idx].end_s:
            tok_idx += 1
        active_tok = new_tokens[tok_idx] if tok_idx < n_tok else None

        if (
            not pt.voiced
            or pt.midi_float is None
            or active_tok is None
            or active_tok.kind != "syllable"
            or active_tok.midi_note is None
            or not (active_tok.start_s - 0.01 <= pt.time_s <= active_tok.end_s + 0.01)
        ):
            new_contour.append(pt)
            continue

        target_midi = float(active_tok.midi_note) + active_tok.cents_offset / 100.0
        # Blend original intra-syllable inflection with target flat pitch.
        blended_midi = (1.0 - flatten_ratio) * pt.midi_float + flatten_ratio * target_midi

        # Apply delayed vibrato on sustained syllables so note attacks stay centered.
        rel_t = pt.time_s - active_tok.start_s
        if (
            active_tok.vibrato_depth_cents > 0.0
            and active_tok.vibrato_rate_hz > 0.0
            and rel_t > vibrato_onset_s
        ):
            ramp = min(1.0, (rel_t - vibrato_onset_s) / 0.12)
            vib_semitones = (
                ramp
                * (active_tok.vibrato_depth_cents / 100.0)
                * math.sin(2.0 * math.pi * active_tok.vibrato_rate_hz * (rel_t - vibrato_onset_s))
            )
            blended_midi += vib_semitones

        blended_midi = max(24.0, min(108.0, blended_midi))
        new_contour.append(
            PitchContourPoint(
                time_s=pt.time_s,
                hz=midi_to_hz(blended_midi),
                midi_float=blended_midi,
                confidence=pt.confidence,
                voiced=True,
                energy_db=pt.energy_db,
            )
        )
    return tuple(new_contour)


def quantize_score_to_scale(
    score: VocalScore,
    *,
    root_midi: int = 60,
    scale_name: str = "major",
    strength: float = 1.0,
    flatten_ratio: float = 0.75,
) -> VocalScore:
    """Pull spoken syllable pitches toward the nearest notes of a musical scale."""
    score.validate()
    if scale_name not in SCALES:
        raise VocalValidationError(
            f"Unknown scale {scale_name!r}; allowed: {', '.join(sorted(SCALES))}."
        )
    if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
        raise VocalValidationError(f"strength must be in [0, 1], got {strength!r}.")
    if not math.isfinite(flatten_ratio) or not (0.0 <= flatten_ratio <= 1.0):
        raise VocalValidationError(f"flatten_ratio must be in [0, 1], got {flatten_ratio!r}.")

    intervals = SCALES[scale_name]
    updated_tokens: list[VocalToken] = []
    for tok in score.tokens:
        if tok.kind != "syllable" or tok.midi_note is None:
            updated_tokens.append(tok)
            continue
        orig_midi = float(tok.midi_note) + tok.cents_offset / 100.0
        snap_note = _nearest_scale_midi(orig_midi, root_midi, intervals)
        blended = (1.0 - strength) * orig_midi + strength * float(snap_note)
        new_note = int(max(24, min(108, round(blended))))
        new_cents = max(-100.0, min(100.0, (blended - new_note) * 100.0))
        new_slope = tok.pitch_slope_cents_per_s * (1.0 - flatten_ratio)
        new_mode = "singing" if strength >= 0.8 else ("sprechgesang" if strength >= 0.35 else tok.mode)
        updated_tokens.append(
            VocalToken(
                kind=tok.kind,
                text=tok.text,
                start_s=tok.start_s,
                end_s=tok.end_s,
                start_beat=tok.start_beat,
                duration_beats=tok.duration_beats,
                phonemes=tok.phonemes,
                onset_consonants=tok.onset_consonants,
                vowel_nucleus=tok.vowel_nucleus,
                coda_consonants=tok.coda_consonants,
                midi_note=new_note,
                cents_offset=new_cents,
                pitch_slope_cents_per_s=new_slope,
                vibrato_rate_hz=tok.vibrato_rate_hz,
                vibrato_depth_cents=tok.vibrato_depth_cents,
                energy_db=tok.energy_db,
                breathiness=tok.breathiness,
                mode=new_mode,
            )
        )

    new_tokens_tuple = tuple(updated_tokens)
    new_contour = _rebuild_contour_for_tokens(score.contour, new_tokens_tuple, flatten_ratio=flatten_ratio)
    out = VocalScore(
        language=score.language,
        sample_rate=score.sample_rate,
        duration_s=score.duration_s,
        tokens=new_tokens_tuple,
        contour=new_contour,
        tempo_points=score.tempo_points,
        source_name=f"{score.source_name}:scale_{scale_name}",
    )
    out.validate()
    return out


def apply_melody_to_score(
    score: VocalScore,
    target_notes: Sequence[int | str],
    *,
    flatten_ratio: float = 0.88,
    vibrato_rate_hz: float = 5.4,
    vibrato_depth_cents: float = 16.0,
) -> VocalScore:
    """Assign an explicit sequence of musical notes onto the syllables of a VocalScore."""
    score.validate()
    parsed_notes = _parse_target_notes(target_notes)
    if not math.isfinite(flatten_ratio) or not (0.0 <= flatten_ratio <= 1.0):
        raise VocalValidationError(f"flatten_ratio must be in [0, 1], got {flatten_ratio!r}.")

    updated_tokens: list[VocalToken] = []
    note_cursor = 0
    for tok in score.tokens:
        if tok.kind != "syllable":
            updated_tokens.append(tok)
            continue
        chosen = parsed_notes[note_cursor % len(parsed_notes)]
        note_cursor += 1
        use_vib = tok.duration_s >= 0.24
        updated_tokens.append(
            VocalToken(
                kind=tok.kind,
                text=tok.text,
                start_s=tok.start_s,
                end_s=tok.end_s,
                start_beat=tok.start_beat,
                duration_beats=tok.duration_beats,
                phonemes=tok.phonemes,
                onset_consonants=tok.onset_consonants,
                vowel_nucleus=tok.vowel_nucleus,
                coda_consonants=tok.coda_consonants,
                midi_note=chosen,
                cents_offset=0.0,
                pitch_slope_cents_per_s=tok.pitch_slope_cents_per_s * (1.0 - flatten_ratio),
                vibrato_rate_hz=vibrato_rate_hz if use_vib else 0.0,
                vibrato_depth_cents=vibrato_depth_cents if use_vib else 0.0,
                energy_db=tok.energy_db,
                breathiness=tok.breathiness,
                mode="singing",
            )
        )

    new_tokens_tuple = tuple(updated_tokens)
    new_contour = _rebuild_contour_for_tokens(score.contour, new_tokens_tuple, flatten_ratio=flatten_ratio)
    out = VocalScore(
        language=score.language,
        sample_rate=score.sample_rate,
        duration_s=score.duration_s,
        tokens=new_tokens_tuple,
        contour=new_contour,
        tempo_points=score.tempo_points,
        source_name=f"{score.source_name}:melody",
    )
    out.validate()
    return out


def _to_stereo_44k(mono: np.ndarray, sr: int, out_sr: int = 44100) -> np.ndarray:
    """Resample mono audio cleanly with scipy.resample_poly and output stereo float32."""
    y = np.asarray(mono, dtype=np.float64)
    if sr != out_sr and y.size > 0:
        g = math.gcd(sr, out_sr)
        y = resample_poly(y, out_sr // g, sr // g)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.95:
        y = y * (0.95 / peak)
    y32 = y.astype(np.float32)
    return np.column_stack((y32, y32))


def render_melody_guide(score: VocalScore, out_sr: int = 44100) -> np.ndarray:
    """Synthesize a clean vocal-like guide tone tracing the score's continuous F0 contour."""
    assert_license_clean()
    score.validate()
    n_samples = max(1, int(round(score.duration_s * out_sr)))
    if not score.contour:
        return np.zeros((n_samples, 2), dtype=np.float32)

    t_grid = np.arange(n_samples, dtype=np.float64) / float(out_sr)
    c_times = np.array([p.time_s for p in score.contour], dtype=np.float64)
    c_voiced = np.array([1.0 if p.voiced else 0.0 for p in score.contour], dtype=np.float64)
    c_db = np.array([p.energy_db for p in score.contour], dtype=np.float64)

    # Interpolate F0 across voiced points only to avoid glissando down to 0 Hz on silences.
    voiced_idx = np.where(c_voiced > 0.5)[0]
    if voiced_idx.size == 0:
        return np.zeros((n_samples, 2), dtype=np.float32)
    c_hz_voiced = np.array([score.contour[i].hz for i in voiced_idx], dtype=np.float64)
    f0_t = np.interp(t_grid, c_times[voiced_idx], c_hz_voiced)

    voiced_env = np.interp(t_grid, c_times, c_voiced)
    # 12 ms smoothing avoids clicks at voiced/unvoiced transitions.
    smooth_len = max(1, int(round(0.012 * out_sr)))
    voiced_env = np.convolve(voiced_env, np.ones(smooth_len) / smooth_len, mode="same")

    db_t = np.interp(t_grid, c_times, c_db)
    peak_db = float(np.max(c_db))
    amp_t = np.clip(10.0 ** ((db_t - peak_db) / 20.0), 0.0, 1.0) * 0.45

    phase = np.cumsum(2.0 * math.pi * f0_t / float(out_sr))
    # Warm 4-harmonic timbre makes speech melody intervals easy to judge by ear.
    sig = (
        0.58 * np.sin(phase)
        + 0.24 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
        + 0.06 * np.sin(4.0 * phase)
    )
    mono = sig * voiced_env * amp_t
    return _to_stereo_44k(mono, out_sr, out_sr=out_sr)


def _find_pitch_marks(
    seg: np.ndarray,
    sr: int,
    f0_samples: np.ndarray,
) -> list[tuple[int, float]]:
    """Locate pitch-synchronous glottal peaks inside a contiguous voiced audio segment."""
    n = seg.size
    if n < 32:
        return []
    nyq = 0.5 * sr
    sos = butter(3, min(900.0, nyq - 100.0) / nyq, btype="lowpass", output="sos")
    low = sosfiltfilt(sos, seg) if n > 24 else seg

    t0_first = float(sr) / max(60.0, float(f0_samples[0]))
    first_end = min(n, max(4, int(round(t0_first))))
    p = int(np.argmax(low[:first_end]))
    marks: list[tuple[int, float]] = [(p, t0_first)]

    while True:
        t0 = float(sr) / max(60.0, float(f0_samples[min(n - 1, p)]))
        pred = p + t0
        if pred >= n - 2:
            break
        lo = max(p + max(2, int(round(0.65 * t0))), int(round(pred - 0.30 * t0)))
        hi = min(n, int(round(pred + 0.30 * t0)) + 1)
        if lo >= hi:
            break
        nxt = lo + int(np.argmax(low[lo:hi]))
        marks.append((nxt, t0))
        p = nxt
    return marks


def _td_psola_voiced_segment(
    seg: np.ndarray,
    sr: int,
    f0_src: np.ndarray,
    f0_tgt: np.ndarray,
) -> np.ndarray:
    """Resynthesize a single voiced segment from f0_src(n) to f0_tgt(n) via TD-PSOLA."""
    n = seg.size
    marks = _find_pitch_marks(seg, sr, f0_src)
    if len(marks) < 2:
        return seg.copy()

    mark_pos = np.array([m[0] for m in marks], dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    weights = np.zeros(n, dtype=np.float64)

    syn_pos = float(marks[0][0])
    while syn_pos < n - 1:
        idx_int = min(n - 1, max(0, int(round(syn_pos))))
        tgt_hz = max(55.0, min(1000.0, float(f0_tgt[idx_int])))
        t0_tgt = float(sr) / tgt_hz

        nearest = int(np.argmin(np.abs(mark_pos - syn_pos)))
        ana_pos, t0_src = marks[nearest]
        half_win = max(8, int(round(t0_src)))

        # Extract symmetric 2*T0_src Hanning grain centered on the analysis pitch mark.
        win_len = 2 * half_win + 1
        win = np.hanning(win_len)
        a0 = ana_pos - half_win
        a1 = ana_pos + half_win + 1
        grain = np.zeros(win_len, dtype=np.float64)
        src_lo = max(0, a0)
        src_hi = min(n, a1)
        grain[src_lo - a0 : src_hi - a0] = seg[src_lo:src_hi]
        grain *= win

        s0 = idx_int - half_win
        s1 = idx_int + half_win + 1
        dst_lo = max(0, s0)
        dst_hi = min(n, s1)
        out[dst_lo:dst_hi] += grain[dst_lo - s0 : dst_hi - s0]
        weights[dst_lo:dst_hi] += win[dst_lo - s0 : dst_hi - s0]

        syn_pos += t0_tgt

    # Preserve edges where overlap coverage tapers near segment boundaries.
    valid = weights > 1e-4
    res = seg.copy()
    res[valid] = out[valid] / weights[valid]
    return res


def modulate_audio_to_score(
    audio: np.ndarray,
    sr: int,
    original_score: VocalScore,
    target_score: VocalScore,
    *,
    out_sr: int = 44100,
) -> np.ndarray:
    """Shift voiced frames of an audio recording from original_score pitch to target_score pitch."""
    assert_license_clean()
    original_score.validate()
    target_score.validate()
    if sr < 8000:
        raise VocalValidationError(f"Unsupported sample rate: {sr}.")
    if len(original_score.contour) != len(target_score.contour):
        raise VocalValidationError("original_score and target_score must share contour frame alignment.")

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float64)
    n = mono.size
    if n == 0 or not original_score.contour:
        return _to_stereo_44k(mono, sr, out_sr=out_sr)

    t_grid = np.arange(n, dtype=np.float64) / float(sr)
    c_times = np.array([p.time_s for p in original_score.contour], dtype=np.float64)
    voiced_flags = np.array(
        [
            p_orig.voiced and p_tgt.voiced and p_orig.hz > 0.0 and p_tgt.hz > 0.0
            for p_orig, p_tgt in zip(original_score.contour, target_score.contour)
        ],
        dtype=bool,
    )

    if not np.any(voiced_flags):
        return _to_stereo_44k(mono, sr, out_sr=out_sr)

    voiced_idx = np.where(voiced_flags)[0]
    f0_src_pts = np.array([original_score.contour[i].hz for i in voiced_idx], dtype=np.float64)
    f0_tgt_pts = np.array([target_score.contour[i].hz for i in voiced_idx], dtype=np.float64)

    f0_src_sample = np.interp(t_grid, c_times[voiced_idx], f0_src_pts)
    f0_tgt_sample = np.interp(t_grid, c_times[voiced_idx], f0_tgt_pts)
    voiced_sample = np.interp(t_grid, c_times, voiced_flags.astype(np.float64)) >= 0.5

    out = mono.copy()
    xfade = max(8, int(round(0.008 * sr)))

    # Process each contiguous voiced island independently so unvoiced consonants stay crisp.
    idx = 0
    while idx < n:
        if not voiced_sample[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and voiced_sample[idx]:
            idx += 1
        end = idx
        if end - start < int(round(0.025 * sr)):
            continue

        # Clamp pitch ratio to [-12, +12] semitones to prevent extreme artifact explosion.
        ratio = np.clip(f0_tgt_sample[start:end] / np.maximum(f0_src_sample[start:end], 55.0), 0.5, 2.0)
        clamped_tgt = f0_src_sample[start:end] * ratio
        shifted = _td_psola_voiced_segment(mono[start:end], sr, f0_src_sample[start:end], clamped_tgt)

        # Match segment RMS to original so vocal dynamics remain intact.
        rms_orig = float(np.sqrt(np.mean(mono[start:end] ** 2) + 1e-12))
        rms_new = float(np.sqrt(np.mean(shifted ** 2) + 1e-12))
        shifted *= rms_orig / max(rms_new, 1e-9)

        # Crossfade edges cleanly back into unvoiced surroundings.
        fade_len = min(xfade, (end - start) // 4)
        if fade_len > 1:
            ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
            shifted[:fade_len] = (1.0 - ramp) * mono[start : start + fade_len] + ramp * shifted[:fade_len]
            shifted[-fade_len:] = (1.0 - ramp[::-1]) * mono[end - fade_len : end] + ramp[::-1] * shifted[-fade_len:]

        out[start:end] = shifted

    return _to_stereo_44k(out, sr, out_sr=out_sr)


def write_stereo_flac(path: str | Path, stereo_audio: np.ndarray, sr: int = 44100) -> Path:
    """Write 44.1 kHz stereo FLAC proof file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo_audio, sr, format="FLAC", subtype="PCM_24")
    return out_path
