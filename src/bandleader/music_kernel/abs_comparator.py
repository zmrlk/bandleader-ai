"""Octave-sensitive Analysis-by-Synthesis (ABS) Comparator for Bandleader AI (MIT/BSD).

Compares a reference audio clip against a synthesized candidate using 5 orthogonal acoustic
metrics (NEVER a single collapsed STFT loss!):
  1. Octave-preserving 57-semitone CQT grid cosine (`MIDI 30..86`) + NNLS pitch-activation cosine
     (catches octave errors, wrong pitches, and missing inner chord voices!).
  2. Onset alignment F1 (`+-45 ms`) + positive-flux cross-correlation lag (`ms`) (catches timing shifts!).
  3. Loudness envelope Pearson correlation + active dynamic range delta (`dB`) (catches flat dynamics!).
  4. Spectral brassiness / brightness correlation (`1.4-5.5 kHz / 120-1400 Hz`) (checks decoupled CC1!).
  5. Harmonic-deconvolved NNLS + direct-f0 positive residual missing-pitch pointer (pinpoints
     exact missing inner-voice MIDI notes & time spans for closed-loop autonomous repair, with
     a strict complexity guard so intact renders trigger 0 false repairs!).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly

from bandleader.music_kernel.brass_transcriber import _deconvolve_stft_nnls, _midi_to_hz, _stft_mag, midi_to_name


@dataclass(frozen=True)
class MissingPitchSuggestion:
    start_s: float
    end_s: float
    midi: int
    note_name: str
    deficit_ratio: float
    f0_ratio: float


@dataclass(frozen=True)
class ABSReport:
    passed: bool
    alarms: tuple[str, ...]
    pitch_grid_cosine: float
    nnls_cosine: float
    onset_f1: float
    onset_lag_ms: float
    dynamics_corr: float
    dynamic_range_delta_db: float
    brightness_corr: float
    missing_pitches: tuple[MissingPitchSuggestion, ...]
    extra_pitch_count: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alarms"] = list(self.alarms)
        d["missing_pitches"] = [asdict(m) for m in self.missing_pitches]
        return d


def _load_mono_aligned(
    ref_wav: Path,
    cand_wav: Path,
    *,
    offset_ref_s: float = 0.0,
    offset_cand_s: float = 0.0,
    duration_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    r, sr_r = sf.read(str(ref_wav), dtype="float64", always_2d=True)
    c, sr_c = sf.read(str(cand_wav), dtype="float64", always_2d=True)
    r_m = r.mean(axis=1)
    c_m = c.mean(axis=1)
    if sr_c != sr_r:
        g = math.gcd(sr_c, sr_r)
        c_m = resample_poly(c_m, sr_r // g, sr_c // g)
    i0_r = int(round(offset_ref_s * sr_r))
    i0_c = int(round(offset_cand_s * sr_r))
    if duration_s is not None:
        n = int(round(duration_s * sr_r))
        r_m = r_m[i0_r : i0_r + n]
        c_m = c_m[i0_c : i0_c + n]
    else:
        r_m = r_m[i0_r:]
        c_m = c_m[i0_c:]
    n_min = min(len(r_m), len(c_m))
    return r_m[:n_min], c_m[:n_min], sr_r


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 1.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-9 and sb < 1e-9:
        return 1.0
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _onset_metrics(
    r_m: np.ndarray,
    c_m: np.ndarray,
    sr: int,
    *,
    hop_length: int = 256,
    tol_s: float = 0.045,
) -> tuple[float, float]:
    """Return `(onset_f1, flux_lag_ms)` where positive lag means candidate is LATE vs ref."""
    _, _, S_r_raw = _stft_mag(r_m, n_fft=2048, win_length=2048, hop_length=hop_length, sr=sr)
    _, _, S_c_raw = _stft_mag(c_m, n_fft=2048, win_length=2048, hop_length=hop_length, sr=sr)
    S_r = np.log1p(15.0 * S_r_raw)
    S_c = np.log1p(15.0 * S_c_raw)
    fl_r = np.mean(np.maximum(0.0, np.diff(S_r, axis=1, prepend=S_r[:, :1])), axis=0)
    fl_c = np.mean(np.maximum(0.0, np.diff(S_c, axis=1, prepend=S_c[:, :1])), axis=0)
    dt_ms = 1000.0 * hop_length / float(sr)

    # Cross-correlation peak lag within +-150 ms
    max_lag_f = max(1, int(round(150.0 / dt_ms)))
    fr_z = fl_r - float(np.mean(fl_r))
    fc_z = fl_c - float(np.mean(fl_c))
    denom = float(np.linalg.norm(fr_z) * np.linalg.norm(fc_z)) + 1e-12
    best_lag = 0
    best_cc = -1e9
    for lag in range(-max_lag_f, max_lag_f + 1):
        if lag >= 0:
            v = float(np.dot(fr_z[: len(fr_z) - lag], fc_z[lag:])) / denom
        else:
            v = float(np.dot(fr_z[-lag:], fc_z[: len(fc_z) + lag])) / denom
        if v > best_cc:
            best_cc = v
            best_lag = lag
    lag_ms = best_lag * dt_ms

    # Peak-to-peak onset F1 (+-45 ms greedy bipartite matching)
    nr = fl_r / (float(np.max(fl_r)) + 1e-12)
    nc = fl_c / (float(np.max(fl_c)) + 1e-12)
    min_dist = max(4, int(round(0.08 * sr / hop_length)))
    pk_r, _ = find_peaks(nr, height=0.16, prominence=0.07, distance=min_dist)
    pk_c, _ = find_peaks(nc, height=0.16, prominence=0.07, distance=min_dist)
    tr = (pk_r.astype(np.float64) * hop_length) / float(sr)
    tc = (pk_c.astype(np.float64) * hop_length) / float(sr)
    if len(tr) == 0 and len(tc) == 0:
        return 1.0, round(lag_ms, 2)
    if len(tr) == 0 or len(tc) == 0:
        return 0.0, round(lag_ms, 2)

    used: set[int] = set()
    tp = 0
    for t in tr:
        best_j, best_d = -1, tol_s + 1.0
        for j, u in enumerate(tc):
            if j in used:
                continue
            d = abs(float(t - u))
            if d <= tol_s and d < best_d:
                best_j, best_d = j, d
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    prec = tp / len(tc)
    rec = tp / len(tr)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(f1, 4), round(lag_ms, 2)


def _dynamics_and_brightness(
    r_m: np.ndarray,
    c_m: np.ndarray,
    sr: int,
    *,
    hop_length: int = 512,
) -> tuple[float, float, float]:
    """Return `(dynamics_corr, dynamic_range_delta_db, brightness_corr)`."""
    freqs, _, S_r = _stft_mag(r_m, n_fft=2048, win_length=2048, hop_length=hop_length, sr=sr)
    _, _, S_c = _stft_mag(c_m, n_fft=2048, win_length=2048, hop_length=hop_length, sr=sr)
    hi = (freqs >= 1400.0) & (freqs <= 5500.0)
    lo = (freqs >= 120.0) & (freqs < 1400.0)

    rms_r = 20.0 * np.log10(np.sqrt(np.mean(S_r ** 2, axis=0)) + 1e-12)
    rms_c = 20.0 * np.log10(np.sqrt(np.mean(S_c ** 2, axis=0)) + 1e-12)
    br_r = np.log10((np.sum(S_r[hi, :], axis=0) + 1e-12) / (np.sum(S_r[lo, :], axis=0) + 1e-12))
    br_c = np.log10((np.sum(S_c[hi, :], axis=0) + 1e-12) / (np.sum(S_c[lo, :], axis=0) + 1e-12))

    # Evaluate on active music frames (above -30 dB below peak) so trailing silence doesn't inflate corr!
    act = rms_r >= (float(np.max(rms_r)) - 28.0)
    if int(np.sum(act)) < 5:
        act = np.ones_like(rms_r, dtype=bool)

    dyn_corr = _safe_pearson(rms_r[act], rms_c[act])
    dr_r = float(np.percentile(rms_r[act], 95) - np.percentile(rms_r[act], 15))
    dr_c = float(np.percentile(rms_c[act], 95) - np.percentile(rms_c[act], 15))
    dr_delta = abs(dr_r - dr_c)
    br_corr = _safe_pearson(br_r[act], br_c[act])
    return round(dyn_corr, 4), round(dr_delta, 3), round(br_corr, 4)


def _extract_missing_pitch_residuals(
    r_norm: np.ndarray,
    c_norm: np.ndarray,
    sr: int,
    *,
    midi_lo: int = 48,
    midi_hi: int = 84,
    min_dur_s: float = 0.14,
) -> tuple[float, list[MissingPitchSuggestion], int]:
    """Compare harmonic-deconvolved NNLS pitch grids of normalized ref vs cand.

    Returns `(nnls_cosine, missing_pitch_suggestions, extra_pitch_count)`.
    Using harmonic-deconvolved NNLS + direct f0 verification collapses upper harmonics onto
    their true fundamental so a missing inner voice produces ONE clean MIDI suggestion instead
    of 4 harmonic false alarms!
    """
    t_r, p_r, a_r, _, f0_r = _deconvolve_stft_nnls(
        r_norm,
        sr,
        midi_lo,
        midi_hi,
        n_fft=8192,
        win_length=2048,
        hop_length=512,
        freq_min_hz=90.0,
        freq_max_hz=5600.0,
        n_harmonics=8,
        rolloff=0.60,
        gamma=0.78,
        smooth_frames=3,
    )
    _, _, a_c, _, f0_c = _deconvolve_stft_nnls(
        c_norm,
        sr,
        midi_lo,
        midi_hi,
        n_fft=8192,
        win_length=2048,
        hop_length=512,
        freq_min_hz=90.0,
        freq_max_hz=5600.0,
        n_harmonics=8,
        rolloff=0.60,
        gamma=0.78,
        smooth_frames=3,
    )
    n_f = min(a_r.shape[1], a_c.shape[1])
    a_r, a_c = a_r[:, :n_f], a_c[:, :n_f]
    f0_r, f0_c = f0_r[:, :n_f], f0_c[:, :n_f]
    times = t_r[:n_f]
    dt = float(times[1] - times[0]) if n_f > 1 else 0.0107

    # Active-frame NNLS cosine similarity (octave-preserving!)
    r_energy = np.sum(a_r, axis=0)
    act = r_energy >= (0.12 * float(np.percentile(r_energy, 95)) + 1e-12)
    vr = a_r[:, act].ravel()
    vc = a_c[:, act].ravel()
    nnls_cos = float(np.dot(vr, vc) / (np.linalg.norm(vr) * np.linalg.norm(vc) + 1e-12))

    # Positive residual: pitches present in REF with genuine f0 but missing/weak in CAND
    ref_pk = float(np.percentile(np.max(a_r, axis=0), 96)) + 1e-12
    f0_pk = float(np.percentile(np.max(f0_r, axis=0), 96)) + 1e-12
    diff = np.maximum(0.0, a_r - a_c)

    # Strict complexity guard: require strong NNLS deficit + either clear direct f0 drop OR
    # near-complete NNLS disappearance (`a_c <= 0.22 * a_r`, catches -12 st octave drops onto
    # an existing lower pitch whose 2nd harmonic occupies the missing note's f0 bin!).
    miss_mask = (
        (diff >= 0.14 * ref_pk)
        & (a_r >= 0.18 * ref_pk)
        & (a_c <= 0.45 * a_r)
        & (f0_r >= 0.06 * f0_pk)
        & ((f0_r >= 1.75 * (f0_c + 1e-9)) | (a_c <= 0.22 * a_r))
    )
    miss_mask = median_filter(miss_mask.astype(np.int8), size=(1, 5)).astype(bool)

    extra_mask = (
        (np.maximum(0.0, a_c - a_r) >= 0.16 * ref_pk)
        & (a_c >= 0.20 * ref_pk)
        & (a_r <= 0.40 * a_c)
        & (f0_c >= 0.06 * f0_pk)
        & (f0_c >= 1.85 * (f0_r + 1e-9))
    )
    extra_mask = median_filter(extra_mask.astype(np.int8), size=(1, 5)).astype(bool)

    def _mask_to_events(mask: np.ndarray, is_missing: bool) -> list[MissingPitchSuggestion]:
        evs: list[MissingPitchSuggestion] = []
        for i, m in enumerate(p_r):
            in_ev = False
            s0 = 0
            for k in range(n_f):
                if mask[i, k] and not in_ev:
                    in_ev = True
                    s0 = k
                elif not mask[i, k] and in_ev:
                    t0, t1 = float(times[s0]), float(times[k])
                    if (t1 - t0) >= min_dur_s:
                        seg_r = float(np.mean(a_r[i, s0:k]))
                        seg_c = float(np.mean(a_c[i, s0:k]))
                        seg_f0r = float(np.mean(f0_r[i, s0:k]))
                        seg_f0c = float(np.mean(f0_c[i, s0:k]))
                        deficit = (seg_r - seg_c) / ref_pk if is_missing else (seg_c - seg_r) / ref_pk
                        f0_rat = (seg_f0r / (seg_f0c + 1e-9)) if is_missing else (seg_f0c / (seg_f0r + 1e-9))
                        evs.append(
                            MissingPitchSuggestion(
                                start_s=round(t0, 3),
                                end_s=round(t1, 3),
                                midi=int(m),
                                note_name=midi_to_name(int(m)),
                                deficit_ratio=round(deficit, 3),
                                f0_ratio=round(min(99.0, f0_rat), 2),
                            )
                        )
                    in_ev = False
            if in_ev:
                t0, t1 = float(times[s0]), float(times[-1]) + dt
                if (t1 - t0) >= min_dur_s:
                    seg_r = float(np.mean(a_r[i, s0:]))
                    seg_c = float(np.mean(a_c[i, s0:]))
                    seg_f0r = float(np.mean(f0_r[i, s0:]))
                    seg_f0c = float(np.mean(f0_c[i, s0:]))
                    deficit = (seg_r - seg_c) / ref_pk if is_missing else (seg_c - seg_r) / ref_pk
                    f0_rat = (seg_f0r / (seg_f0c + 1e-9)) if is_missing else (seg_f0c / (seg_f0r + 1e-9))
                    evs.append(
                        MissingPitchSuggestion(
                            start_s=round(t0, 3),
                            end_s=round(t1, 3),
                            midi=int(m),
                            note_name=midi_to_name(int(m)),
                            deficit_ratio=round(deficit, 3),
                            f0_ratio=round(min(99.0, f0_rat), 2),
                        )
                    )
        # Suppress adjacent-semitone spectral leakage when a much stronger neighbor is already flagged
        evs.sort(key=lambda e: -e.deficit_ratio)
        pruned: list[MissingPitchSuggestion] = []
        for e in evs:
            smear = False
            for k_ev in pruned:
                ov = min(e.end_s, k_ev.end_s) - max(e.start_s, k_ev.start_s)
                if abs(e.midi - k_ev.midi) == 1 and ov >= 0.08 and e.deficit_ratio < 0.72 * k_ev.deficit_ratio:
                    smear = True
                    break
            if not smear:
                pruned.append(e)
        pruned.sort(key=lambda e: (e.start_s, e.midi))
        return pruned

    missing = _mask_to_events(miss_mask, is_missing=True)
    extras = _mask_to_events(extra_mask, is_missing=False)
    return round(nnls_cos, 4), missing, len(extras)


def compare_audio_abs(
    ref_wav: Path,
    cand_wav: Path,
    *,
    offset_ref_s: float = 0.0,
    offset_cand_s: float = 0.0,
    duration_s: float | None = None,
    strict_identical_render: bool = True,
) -> ABSReport:
    """Run the full 5-metric octave-sensitive Analysis-by-Synthesis audit.

    Args:
        strict_identical_render: When True (synthetic fault validation / same-engine ABS loop),
            thresholds catch even single missing inner voices (`pitch_grid_cosine < 0.965`).
            When False (cross-recording comparison like real DCI hornline vs SINE), still reports
            all 5 raw metrics honestly with real-world cross-timbre alarm bands.
    """
    r_m, c_m, sr = _load_mono_aligned(
        ref_wav, cand_wav, offset_ref_s=offset_ref_s, offset_cand_s=offset_cand_s, duration_s=duration_s
    )
    # Normalize RMS only for pitch/spectral-grid metrics (preserve raw dynamics for dynamic range!)
    r_rms = float(np.sqrt(np.mean(r_m ** 2))) + 1e-12
    c_rms = float(np.sqrt(np.mean(c_m ** 2))) + 1e-12
    r_norm = r_m / r_rms
    c_norm = c_m / c_rms

    # 1. Octave-preserving 57-semitone log-frequency pitch grid (MIDI 30..86, pure SciPy zero-soxr!)
    freqs_q, _, Sr_q = _stft_mag(r_norm, n_fft=8192, win_length=2048, hop_length=512, sr=sr)
    _, _, Sc_q = _stft_mag(c_norm, n_fft=8192, win_length=2048, hop_length=512, sr=sr)
    valid_q = freqs_q > 25.0
    log_fq = np.zeros_like(freqs_q)
    log_fq[valid_q] = np.log2(freqs_q[valid_q])
    sigma_oct = 32.0 / 1200.0
    fb = np.zeros((57, len(freqs_q)), dtype=np.float64)
    for b_i, midi in enumerate(range(30, 87)):
        lf0 = math.log2(_midi_to_hz(midi))
        w = np.zeros_like(freqs_q)
        w[valid_q] = np.exp(-0.5 * ((log_fq[valid_q] - lf0) / sigma_oct) ** 2)
        fb[b_i, :] = w / (float(np.sum(w)) + 1e-12)
    C_r = np.log1p(12.0 * (fb @ Sr_q))
    C_c = np.log1p(12.0 * (fb @ Sc_q))
    c_act = np.sum(C_r, axis=0) >= (0.15 * float(np.percentile(np.sum(C_r, axis=0), 95)) + 1e-12)
    vr = C_r[:, c_act].ravel()
    vc = C_c[:, c_act].ravel()
    pitch_grid_cos = round(float(np.dot(vr, vc) / (np.linalg.norm(vr) * np.linalg.norm(vc) + 1e-12)), 4)

    # 2. Onset alignment F1 & lag
    onset_f1, onset_lag_ms = _onset_metrics(r_norm, c_norm, sr)

    # 3 & 4. Dynamics correlation, dynamic range delta, spectral brightness correlation
    dyn_corr, dr_delta_db, br_corr = _dynamics_and_brightness(r_m, c_m, sr)

    # 5. Harmonic-deconvolved NNLS cosine + missing-pitch pointer
    nnls_cos, missing_pitches, extra_cnt = _extract_missing_pitch_residuals(r_norm, c_norm, sr)

    alarms: list[str] = []
    if strict_identical_render:
        if pitch_grid_cos < 0.965 or nnls_cos < 0.925:
            alarms.append(f"PITCH_OR_VOICING_MISMATCH(cqt={pitch_grid_cos},nnls={nnls_cos})")
        if len(missing_pitches) >= 1:
            alarms.append(f"MISSING_INNER_VOICE(count={len(missing_pitches)})")
        if extra_cnt >= 2:
            alarms.append(f"EXTRA_WRONG_PITCH(count={extra_cnt})")
        if abs(onset_lag_ms) >= 25.0 or onset_f1 < 0.80:
            alarms.append(f"TIMING_SHIFT(lag_ms={onset_lag_ms},onset_f1={onset_f1})")
        if dyn_corr < 0.92 or dr_delta_db >= 1.8 or br_corr < 0.84:
            alarms.append(f"DYNAMICS_OR_TIMBRE_MISMATCH(dyn={dyn_corr},dr_delta={dr_delta_db}dB,br={br_corr})")
    else:
        if pitch_grid_cos < 0.72 or nnls_cos < 0.55:
            alarms.append(f"PITCH_OR_VOICING_MISMATCH(cqt={pitch_grid_cos},nnls={nnls_cos})")
        if abs(onset_lag_ms) >= 45.0 or onset_f1 < 0.50:
            alarms.append(f"TIMING_SHIFT(lag_ms={onset_lag_ms},onset_f1={onset_f1})")
        if dyn_corr < 0.65 or br_corr < 0.45:
            alarms.append(f"DYNAMICS_OR_TIMBRE_MISMATCH(dyn={dyn_corr},dr_delta={dr_delta_db}dB,br={br_corr})")

    return ABSReport(
        passed=(len(alarms) == 0),
        alarms=tuple(alarms),
        pitch_grid_cosine=pitch_grid_cos,
        nnls_cosine=nnls_cos,
        onset_f1=onset_f1,
        onset_lag_ms=onset_lag_ms,
        dynamics_corr=dyn_corr,
        dynamic_range_delta_db=dr_delta_db,
        brightness_corr=br_corr,
        missing_pitches=tuple(missing_pitches),
        extra_pitch_count=extra_cnt,
    )
