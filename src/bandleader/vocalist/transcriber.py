"""Audio-to-VocalScore speech and singing melody transcriber.

Extracts continuous F0 contour (YIN CMNDF), syllable spans, breaths, micro-pitch
slope, vibrato, and TempoMap-aligned musical timings using only NumPy/SciPy and
soundfile (zero soxr, librosa, pedalboard, fluidsynth, or basic_pitch).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, medfilt, resample_poly, sosfiltfilt

from ..tempo_map import TempoMap, TempoPoint
from .phonetics import SyllableUnit, syllabify_text
from .schema import (
    PitchContourPoint,
    VocalScore,
    VocalToken,
    VocalValidationError,
    assert_license_clean,
    hz_to_midi,
)


@dataclass(frozen=True)
class TranscribeConfig:
    """Signal analysis parameters for melody-of-speech extraction."""

    analysis_sr: int = 16000
    frame_ms: float = 64.0
    hop_ms: float = 10.0
    fmin_hz: float = 65.0
    fmax_hz: float = 880.0
    yin_threshold: float = 0.20
    min_syllable_ms: float = 75.0
    min_pause_ms: float = 90.0
    default_bpm: float = 100.0


def seconds_to_beat(tempo_map: TempoMap, target_sec: float) -> float:
    """Invert TempoMap.beat_to_seconds via bisection for rubato-safe alignment."""
    if target_sec <= 0.0:
        return 0.0
    lo = 0.0
    hi = max(1.0, target_sec * 4.0)
    while tempo_map.beat_to_seconds(hi) < target_sec:
        hi *= 2.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if tempo_map.beat_to_seconds(mid) < target_sec:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _resample_to_mono(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Convert audio to mono float64 and polyphase-resample without soxr."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float64)
    if orig_sr == target_sr or mono.size == 0:
        return mono
    g = math.gcd(orig_sr, target_sr)
    return resample_poly(mono, target_sr // g, orig_sr // g).astype(np.float64, copy=False)


def _yin_candidates(
    frame: np.ndarray,
    sr: int,
    tau_min: int,
    tau_max: int,
    max_candidates: int = 5,
) -> list[tuple[float, float]]:
    """Return up to max_candidates (hz, cmndf) local minima for Viterbi F0 tracking."""
    n = frame.size
    if tau_max >= n:
        tau_max = n - 1
    if tau_min >= tau_max:
        return []

    half = n - tau_max
    if half < 16:
        return []

    x = frame - np.mean(frame)
    if float(np.dot(x, x)) < 1e-10:
        return []

    fft_len = 1 << int(math.ceil(math.log2(2 * n)))
    x_head = np.zeros(fft_len, dtype=np.float64)
    x_head[:half] = x[:half]
    x_full = np.zeros(fft_len, dtype=np.float64)
    x_full[:n] = x
    acf = np.fft.irfft(np.conj(np.fft.rfft(x_head)) * np.fft.rfft(x_full), n=fft_len)[: tau_max + 1]

    sq_cumsum = np.concatenate(([0.0], np.cumsum(x * x)))
    e_head = sq_cumsum[half]
    e_shifted = sq_cumsum[half : half + tau_max + 1] - sq_cumsum[: tau_max + 1]
    diff = np.maximum(0.0, e_head + e_shifted - 2.0 * acf)

    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    cmndf[1:] = np.where(running > 1e-12, diff[1:] * taus / np.maximum(running, 1e-12), 1.0)

    # Collect all local valleys in [tau_min, tau_max) below 0.55 so reverberant singing stays tracked.
    valleys: list[tuple[int, float]] = []
    for tau in range(max(2, tau_min), tau_max):
        v = float(cmndf[tau])
        if v < 0.55 and v <= float(cmndf[tau - 1]) and v < float(cmndf[tau + 1]):
            valleys.append((tau, v))

    if not valleys:
        rel_idx = int(np.argmin(cmndf[tau_min : tau_max + 1]))
        tau_best = tau_min + rel_idx
        v_best = float(cmndf[tau_best])
        if v_best > 0.50:
            return []
        valleys = [(tau_best, v_best)]

    # Keep shortest-period good valleys plus deepest global valleys so both T0 and sub-octaves enter Viterbi.
    valleys.sort(key=lambda item: item[1])
    selected = valleys[:max_candidates]
    selected.sort(key=lambda item: item[0])

    candidates: list[tuple[float, float]] = []
    for tau_best, val in selected:
        tau_refined = float(tau_best)
        if 1 <= tau_best < tau_max:
            y0, y1, y2 = cmndf[tau_best - 1], cmndf[tau_best], cmndf[tau_best + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                shift = 0.5 * (y0 - y2) / denom
                if abs(shift) <= 1.0:
                    tau_refined = tau_best + shift
        hz = float(sr) / max(1.0, tau_refined)
        candidates.append((hz, val))
    return candidates


def _viterbi_decode_pitch(
    frame_candidates: list[list[tuple[float, float]]],
    voiced_mask: np.ndarray,
    yin_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode continuous F0 track across voiced frames via Viterbi DP to eliminate octave flips."""
    n_frames = len(frame_candidates)
    midi_out = np.full(n_frames, np.nan, dtype=np.float64)
    conf_out = np.zeros(n_frames, dtype=np.float64)

    voiced_indices = [i for i in range(n_frames) if voiced_mask[i] and frame_candidates[i]]
    if not voiced_indices:
        return midi_out, conf_out

    # Pre-convert candidates to (midi, emission_cost, confidence).
    states: list[list[tuple[float, float, float]]] = []
    for idx in voiced_indices:
        cands = frame_candidates[idx]
        min_v = min(v for _, v in cands)
        frame_states: list[tuple[float, float, float]] = []
        for rank, (hz, v) in enumerate(cands):
            m = hz_to_midi(hz)
            # Small rank bias favors fundamental T0 over 2*T0 when CMNDF values are tied.
            emit = (v - min_v) * 6.0 + v * 2.0 + 0.08 * rank
            if v > yin_threshold:
                emit += 0.6
            frame_states.append((m, emit, max(0.0, min(1.0, 1.0 - v))))
        states.append(frame_states)

    n_v = len(voiced_indices)
    dp: list[np.ndarray] = [np.array([s[1] for s in states[0]], dtype=np.float64)]
    back: list[np.ndarray] = [np.zeros(len(states[0]), dtype=int)]

    for pos in range(1, n_v):
        dt = voiced_indices[pos] - voiced_indices[pos - 1]
        prev_states = states[pos - 1]
        cur_states = states[pos]
        prev_dp = dp[pos - 1]
        cur_dp = np.empty(len(cur_states), dtype=np.float64)
        cur_back = np.empty(len(cur_states), dtype=int)

        for j, (m_cur, emit_cur, _) in enumerate(cur_states):
            best_cost = 1e18
            best_i = 0
            for i, (m_prev, _, _) in enumerate(prev_states):
                delta = abs(m_cur - m_prev)
                if dt <= 4:
                    # Physical human voice cannot jump an octave and back inside 40 ms.
                    trans = 0.22 * delta + (4.5 if delta > 4.5 else 0.0)
                else:
                    trans = 0.05 * delta + (1.2 if delta > 10.0 else 0.0)
                cost = prev_dp[i] + trans + emit_cur
                if cost < best_cost:
                    best_cost = cost
                    best_i = i
            cur_dp[j] = best_cost
            cur_back[j] = best_i
        dp.append(cur_dp)
        back.append(cur_back)

    chosen = [0] * n_v
    chosen[-1] = int(np.argmin(dp[-1]))
    for pos in range(n_v - 2, -1, -1):
        chosen[pos] = int(back[pos + 1][chosen[pos + 1]])

    for pos, frame_idx in enumerate(voiced_indices):
        m_val, _, conf_val = states[pos][chosen[pos]]
        midi_out[frame_idx] = m_val
        conf_out[frame_idx] = conf_val

    return midi_out, conf_out


def extract_pitch_contour(
    audio: np.ndarray,
    sr: int,
    config: TranscribeConfig | None = None,
) -> tuple[list[PitchContourPoint], np.ndarray, np.ndarray]:
    """Extract frame-wise PitchContourPoint list, speech-band RMS, and HF breathiness ratio."""
    assert_license_clean()
    cfg = config or TranscribeConfig()
    if sr < 8000:
        raise VocalValidationError(f"Sample rate too low for vocal analysis: {sr}.")

    y = _resample_to_mono(audio, sr, cfg.analysis_sr)
    asr = cfg.analysis_sr
    if y.size == 0:
        return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Pre-compute speech core band (80-3600 Hz) and breath/fricative band (2400-7200 Hz).
    nyq = 0.5 * asr
    sos_voice = butter(4, [80.0 / nyq, min(3600.0, nyq - 100.0) / nyq], btype="bandpass", output="sos")
    sos_hf = butter(4, [2400.0 / nyq, min(7200.0, nyq - 100.0) / nyq], btype="bandpass", output="sos")
    if y.size > 32:
        y_voice = sosfiltfilt(sos_voice, y)
        y_hf = sosfiltfilt(sos_hf, y)
    else:
        y_voice = y.copy()
        y_hf = np.zeros_like(y)

    frame_len = max(64, int(round(cfg.frame_ms * 1e-3 * asr)))
    hop_len = max(16, int(round(cfg.hop_ms * 1e-3 * asr)))
    tau_min = max(2, int(math.floor(asr / cfg.fmax_hz)))
    tau_max = min(frame_len // 2, int(math.ceil(asr / cfg.fmin_hz)))

    # Center-pad analysis signal so frame idx aligns to exact timestamp idx * hop_len / asr.
    pad_half = frame_len // 2
    y_pad = np.pad(y, (pad_half, pad_half), mode="edge")
    y_voice_pad = np.pad(y_voice, (pad_half, pad_half), mode="edge")
    y_hf_pad = np.pad(y_hf, (pad_half, pad_half), mode="edge")

    n_frames = max(1, 1 + max(0, y.size - 1) // hop_len)
    frame_candidates: list[list[tuple[float, float]]] = []
    best_conf = np.zeros(n_frames, dtype=np.float64)
    rms_all = np.zeros(n_frames, dtype=np.float64)
    rms_voice = np.zeros(n_frames, dtype=np.float64)
    hf_ratio = np.zeros(n_frames, dtype=np.float64)

    for idx in range(n_frames):
        s0 = idx * hop_len
        seg = y_pad[s0 : s0 + frame_len]
        if seg.size < frame_len:
            seg = np.pad(seg, (0, frame_len - seg.size))
        seg_v = y_voice_pad[s0 : s0 + frame_len]
        if seg_v.size < frame_len:
            seg_v = np.pad(seg_v, (0, frame_len - seg_v.size))
        seg_h = y_hf_pad[s0 : s0 + frame_len]
        if seg_h.size < frame_len:
            seg_h = np.pad(seg_h, (0, frame_len - seg_h.size))

        e_all = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        e_v = float(np.sqrt(np.mean(seg_v * seg_v) + 1e-12))
        e_h = float(np.sqrt(np.mean(seg_h * seg_h) + 1e-12))
        rms_all[idx] = e_all
        rms_voice[idx] = e_v
        hf_ratio[idx] = min(1.0, e_h / max(e_all, 1e-9))

        cands = _yin_candidates(seg, asr, tau_min, tau_max)
        frame_candidates.append(cands)
        best_conf[idx] = max((1.0 - v for _, v in cands), default=0.0)

    energy_db = 20.0 * np.log10(np.maximum(rms_all, 1e-6))
    peak_db = float(np.max(energy_db)) if energy_db.size else -90.0
    noise_floor_db = float(np.percentile(energy_db, 15)) if energy_db.size else -90.0
    # Cap floor-relative gate below peak so continuous singing without pauses is not muted.
    floor_gate = min(noise_floor_db + 10.0, peak_db - 18.0)
    voice_gate_db = max(floor_gate, peak_db - 36.0, -52.0)

    voiced_mask = (
        (best_conf >= 0.48)
        & (energy_db >= voice_gate_db)
        & (hf_ratio < 0.88)
    )

    midi_raw, raw_conf = _viterbi_decode_pitch(frame_candidates, voiced_mask, cfg.yin_threshold)

    # Bridge brief (<= 5 frame) unvoiced dips inside voiced notes when endpoints agree within 4 semitones.
    gap_idx = 0
    while gap_idx < n_frames:
        if not voiced_mask[gap_idx]:
            g0 = gap_idx
            while gap_idx < n_frames and not voiced_mask[gap_idx]:
                gap_idx += 1
            g1 = gap_idx
            if (
                g0 > 0
                and g1 < n_frames
                and (g1 - g0) <= 5
                and math.isfinite(midi_raw[g0 - 1])
                and math.isfinite(midi_raw[g1])
                and abs(midi_raw[g1] - midi_raw[g0 - 1]) <= 4.0
                and float(np.min(energy_db[g0:g1])) >= voice_gate_db - 6.0
            ):
                interp_vals = np.linspace(midi_raw[g0 - 1], midi_raw[g1], (g1 - g0) + 2)[1:-1]
                midi_raw[g0:g1] = interp_vals
                voiced_mask[g0:g1] = True
                raw_conf[g0:g1] = 0.75
        else:
            gap_idx += 1

    midi_smooth = midi_raw.copy()
    valid_indices = np.where(voiced_mask & np.isfinite(midi_raw))[0]
    if valid_indices.size >= 3:
        splits = np.where(np.diff(valid_indices) > 2)[0] + 1
        for run in np.split(valid_indices, splits):
            if run.size >= 3:
                midi_smooth[run] = medfilt(midi_raw[run], kernel_size=3)

    contour: list[PitchContourPoint] = []
    for idx in range(n_frames):
        t_s = (idx * hop_len) / float(asr)
        is_v = bool(voiced_mask[idx] and math.isfinite(midi_smooth[idx]))
        if is_v:
            m_val = float(midi_smooth[idx])
            hz_val = 440.0 * (2.0 ** ((m_val - 69.0) / 12.0))
        else:
            m_val = None
            hz_val = 0.0
        contour.append(
            PitchContourPoint(
                time_s=t_s,
                hz=hz_val,
                midi_float=m_val,
                confidence=float(raw_conf[idx]),
                voiced=is_v,
                energy_db=float(energy_db[idx]),
            )
        )
    return contour, rms_voice, hf_ratio


def _estimate_vibrato(times: np.ndarray, midi_vals: np.ndarray, hop_s: float) -> tuple[float, float]:
    """Estimate vibrato frequency (4-7.5 Hz) and depth (cents) on sustained pitched segments."""
    if times.size < 18 or (times[-1] - times[0]) < 0.22:
        return 0.0, 0.0
    cents = (midi_vals - np.median(midi_vals)) * 100.0
    slope, intercept = np.polyfit(times - times[0], cents, 1)
    residual = cents - (slope * (times - times[0]) + intercept)
    if float(np.std(residual)) < 8.0:
        return 0.0, 0.0

    win = np.hanning(residual.size)
    spec = np.abs(np.fft.rfft(residual * win))
    freqs = np.fft.rfftfreq(residual.size, d=hop_s)
    band = (freqs >= 4.0) & (freqs <= 7.5)
    if not np.any(band):
        return 0.0, 0.0
    band_spec = spec[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_spec))
    peak_mag = float(band_spec[peak_idx])
    mean_mag = float(np.mean(spec[1:])) if spec.size > 1 else 1e-9
    if peak_mag < 2.2 * max(mean_mag, 1e-6):
        return 0.0, 0.0

    # Peak-to-center amplitude in cents recovered from Hanning-windowed DFT bin.
    depth = float(2.0 * peak_mag / max(1.0, float(np.sum(win))))
    return float(band_freqs[peak_idx]), min(150.0, depth)


def _classify_mode(duration_s: float, slope_abs: float, iqr_cents: float, pitched: bool) -> str:
    """Classify a syllable along the speech -> Sprechgesang -> singing continuum."""
    if not pitched:
        return "speech"
    if duration_s >= 0.26 and slope_abs < 180.0 and iqr_cents < 70.0:
        return "singing"
    if duration_s >= 0.17 and slope_abs < 340.0 and iqr_cents < 115.0:
        return "sprechgesang"
    return "speech"


def _detect_spans(
    contour: list[PitchContourPoint],
    rms_voice: np.ndarray,
    hf_ratio: np.ndarray,
    cfg: TranscribeConfig,
) -> list[tuple[str, int, int]]:
    """Segment contour frames into ordered ('syllable' | 'breath' | 'silence', i0, i1) spans."""
    n = len(contour)
    if n == 0:
        return []

    hop_s = cfg.hop_ms * 1e-3
    energy_db = np.array([c.energy_db for c in contour], dtype=np.float64)
    peak_db = float(np.max(energy_db))
    if peak_db < -50.0:
        return [("silence", 0, n)]

    noise_floor = float(np.percentile(energy_db, 15))
    floor_gate = min(noise_floor + 8.0, peak_db - 16.0)
    active_gate = max(floor_gate, peak_db - 32.0, -48.0)
    voiced = np.array([c.voiced for c in contour], dtype=bool)
    active = voiced | ((energy_db >= active_gate) & (hf_ratio < 0.85))

    # Bridge brief consonant closures (< 65 ms) inside phrases.
    bridge_frames = max(1, int(round(0.065 / hop_s)))
    idx = 0
    while idx < n:
        if not active[idx]:
            start = idx
            while idx < n and not active[idx]:
                idx += 1
            if start > 0 and idx < n and (idx - start) <= bridge_frames:
                active[start:idx] = True
        else:
            idx += 1

    # Extract active phrase runs and inter-phrase gaps.
    raw_runs: list[tuple[bool, int, int]] = []
    idx = 0
    while idx < n:
        flag = bool(active[idx])
        start = idx
        while idx < n and bool(active[idx]) == flag:
            idx += 1
        raw_runs.append((flag, start, idx))

    min_syl_frames = max(3, int(round(cfg.min_syllable_ms / cfg.hop_ms)))
    min_pause_frames = max(4, int(round(cfg.min_pause_ms / cfg.hop_ms)))

    # Smooth speech-band envelope for syllable peak splitting inside active phrases.
    smooth_k = max(3, int(round(50.0 / cfg.hop_ms)))
    env_smooth = np.convolve(rms_voice, np.ones(smooth_k) / smooth_k, mode="same")
    env_db = 20.0 * np.log10(np.maximum(env_smooth, 1e-6))

    spans: list[tuple[str, int, int]] = []
    for is_active, i0, i1 in raw_runs:
        length = i1 - i0
        if not is_active:
            if length < min_pause_frames:
                continue
            seg_hf = float(np.mean(hf_ratio[i0:i1]))
            seg_db = float(np.mean(energy_db[i0:i1]))
            kind = "breath" if (seg_hf >= 0.38 and seg_db >= noise_floor + 3.0) else "silence"
            spans.append((kind, i0, i1))
            continue

        if length < min_syl_frames:
            continue

        sub_env = env_db[i0:i1]
        peaks, _ = find_peaks(
            sub_env,
            distance=max(min_syl_frames, int(round(115.0 / cfg.hop_ms))),
            prominence=2.8,
        )
        if peaks.size <= 1:
            spans.append(("syllable", i0, i1))
            continue

        # Split at lowest energy valley between adjacent syllable nuclei.
        cuts = [i0]
        for p0, p1 in zip(peaks, peaks[1:]):
            valley_rel = int(np.argmin(sub_env[p0 : p1 + 1]))
            cuts.append(i0 + int(p0) + valley_rel)
        cuts.append(i1)
        for c0, c1 in zip(cuts, cuts[1:]):
            if c1 - c0 >= min_syl_frames:
                spans.append(("syllable", c0, c1))

    return spans


def _align_lyrics_to_spans(
    spans: list[tuple[str, int, int]],
    syllables: list[SyllableUnit],
) -> list[tuple[str, int, int, SyllableUnit | None]]:
    """Map lyric SyllableUnits onto detected syllable spans, preserving breaths and silences."""
    if not syllables:
        return [(kind, i0, i1, None) for kind, i0, i1 in spans]

    # Collect contiguous acoustic syllable intervals so lyrics stay inside spoken regions.
    syl_slots = [idx for idx, (kind, _, _) in enumerate(spans) if kind == "syllable"]
    if not syl_slots:
        return [(kind, i0, i1, None) for kind, i0, i1 in spans]

    # Build proportional mapping of lyric syllables across detected speech spans by duration.
    slot_weights = np.array([max(1, spans[idx][2] - spans[idx][1]) for idx in syl_slots], dtype=np.float64)
    total_w = float(np.sum(slot_weights))
    n_syl = len(syllables)

    # Allocate at least 0 or more lyrics to each acoustic span proportionally.
    raw_counts = slot_weights / total_w * n_syl
    counts = np.floor(raw_counts).astype(int)
    remainder = n_syl - int(np.sum(counts))
    if remainder > 0:
        order = np.argsort(-(raw_counts - counts))
        for k in order[:remainder]:
            counts[k] += 1

    # Redistribute so active speech spans without a syllable merge cleanly when n_syl < len(syl_slots).
    aligned: list[tuple[str, int, int, SyllableUnit | None]] = []
    lyric_cursor = 0
    slot_lookup = {slot_idx: int(counts[pos]) for pos, slot_idx in enumerate(syl_slots)}

    for idx, (kind, i0, i1) in enumerate(spans):
        if kind != "syllable":
            aligned.append((kind, i0, i1, None))
            continue
        k = slot_lookup.get(idx, 0)
        if k <= 0:
            # Acoustic micro-segment with no matching lyric syllable; drop rather than inventing text.
            continue
        if k == 1:
            aligned.append(("syllable", i0, i1, syllables[lyric_cursor]))
            lyric_cursor += 1
        else:
            edges = np.linspace(i0, i1, k + 1)
            for part in range(k):
                p0 = int(round(edges[part]))
                p1 = int(round(edges[part + 1]))
                if p1 <= p0:
                    p1 = min(i1, p0 + 1)
                aligned.append(("syllable", p0, p1, syllables[lyric_cursor]))
                lyric_cursor += 1

    return aligned


def transcribe_audio_array(
    audio: np.ndarray,
    sr: int,
    *,
    language: str = "pl",
    lyrics: str | None = None,
    tempo_map: TempoMap | None = None,
    source_name: str = "",
    config: TranscribeConfig | None = None,
) -> VocalScore:
    """Transcribe speech or singing audio array into a validated VocalScore."""
    assert_license_clean()
    cfg = config or TranscribeConfig()
    if language not in ("pl", "en"):
        raise VocalValidationError(f"Unsupported language {language!r}; expected 'pl' or 'en'.")
    if sr < 8000 or sr > 192000:
        raise VocalValidationError(f"Sample rate out of range [8000, 192000]: {sr}.")

    duration_s = float(audio.shape[0]) / float(sr) if audio.size > 0 else 0.0
    if duration_s <= 0.0:
        raise VocalValidationError("Cannot transcribe empty audio signal.")

    tmap = tempo_map or TempoMap([TempoPoint(beat=0.0, bpm=cfg.default_bpm, mode="a_tempo")])
    contour, rms_voice, hf_ratio = extract_pitch_contour(audio, sr, config=cfg)
    raw_spans = _detect_spans(contour, rms_voice, hf_ratio, cfg)

    lyric_units = syllabify_text(lyrics, language=language) if lyrics and lyrics.strip() else []
    aligned_spans = _align_lyrics_to_spans(raw_spans, lyric_units)

    hop_s = cfg.hop_ms * 1e-3
    tokens: list[VocalToken] = []
    auto_syl_idx = 0

    for kind, i0, i1, syl_unit in aligned_spans:
        start_s = max(0.0, i0 * hop_s)
        end_s = min(duration_s, max(start_s + hop_s, i1 * hop_s))
        if tokens and start_s < tokens[-1].end_s:
            start_s = tokens[-1].end_s
            if end_s <= start_s + 1e-4:
                continue

        start_beat = seconds_to_beat(tmap, start_s)
        end_beat = seconds_to_beat(tmap, end_s)
        dur_beats = max(1e-4, end_beat - start_beat)

        seg_frames = contour[i0:i1]
        seg_db = float(np.mean([f.energy_db for f in seg_frames])) if seg_frames else -60.0
        seg_hf = float(np.mean(hf_ratio[i0:i1])) if i1 > i0 else 0.0

        if kind != "syllable":
            tokens.append(
                VocalToken(
                    kind=kind,
                    text="",
                    start_s=start_s,
                    end_s=end_s,
                    start_beat=start_beat,
                    duration_beats=dur_beats,
                    energy_db=seg_db,
                    breathiness=min(1.0, max(0.0, seg_hf)),
                    mode="speech",
                )
            )
            continue

        voiced_pts = [f for f in seg_frames if f.voiced and f.midi_float is not None]
        if voiced_pts:
            times = np.array([f.time_s for f in voiced_pts], dtype=np.float64)
            midis = np.array([float(f.midi_float) for f in voiced_pts], dtype=np.float64)
            med_midi = float(np.median(midis))
            midi_note = int(max(24, min(108, round(med_midi))))
            cents_offset = max(-100.0, min(100.0, (med_midi - midi_note) * 100.0))
            if times.size >= 3 and (times[-1] - times[0]) > 0.02:
                slope_semitones_s = float(np.polyfit(times - times[0], midis, 1)[0])
                pitch_slope = max(-2400.0, min(2400.0, slope_semitones_s * 100.0))
            else:
                pitch_slope = 0.0
            iqr_cents = float((np.percentile(midis, 75) - np.percentile(midis, 25)) * 100.0)
            vib_rate, vib_depth = _estimate_vibrato(times, midis, hop_s)
            mode = _classify_mode(end_s - start_s, abs(pitch_slope), iqr_cents, pitched=True)
        else:
            midi_note = None
            cents_offset = 0.0
            pitch_slope = 0.0
            vib_rate, vib_depth = 0.0, 0.0
            mode = "speech"

        auto_syl_idx += 1
        if syl_unit is not None:
            text = syl_unit.text
            phonemes = syl_unit.phonemes
            onset = syl_unit.onset_consonants
            nucleus = syl_unit.vowel_nucleus
            coda = syl_unit.coda_consonants
        else:
            text = f"syl{auto_syl_idx}"
            phonemes = ()
            onset = ()
            nucleus = ()
            coda = ()

        tokens.append(
            VocalToken(
                kind="syllable",
                text=text,
                start_s=start_s,
                end_s=end_s,
                start_beat=start_beat,
                duration_beats=dur_beats,
                phonemes=phonemes,
                onset_consonants=onset,
                vowel_nucleus=nucleus,
                coda_consonants=coda,
                midi_note=midi_note,
                cents_offset=cents_offset,
                pitch_slope_cents_per_s=pitch_slope,
                vibrato_rate_hz=vib_rate,
                vibrato_depth_cents=vib_depth,
                energy_db=seg_db,
                breathiness=min(1.0, max(0.0, seg_hf)),
                mode=mode,
            )
        )

    score = VocalScore(
        language=language,
        sample_rate=sr,
        duration_s=duration_s,
        tokens=tuple(tokens),
        contour=tuple(contour),
        tempo_points=tmap.points,
        source_name=source_name,
    )
    score.validate()
    return score


def transcribe_audio_file(
    path: str | Path,
    *,
    language: str = "pl",
    lyrics: str | None = None,
    tempo_map: TempoMap | None = None,
    config: TranscribeConfig | None = None,
) -> VocalScore:
    """Load an audio file and transcribe its vocal melody into a VocalScore."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    audio, sr = sf.read(str(audio_path), dtype="float32")
    return transcribe_audio_array(
        audio,
        int(sr),
        language=language,
        lyrics=lyrics,
        tempo_map=tempo_map,
        source_name=audio_path.name,
        config=config,
    )
