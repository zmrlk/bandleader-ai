"""Functional Ear v1: Musical Clock, Beat-Synchronous Harmony HMM, and Clean Monophonic F0.

Implements the Council #6 (2026-12-10) Functional Ear architecture:
  1. Beat/meter clock (regularized onset-autocorrelation pulse grid or external BeatGrid).
  2. Beat-synchronous 24-key + 24-chord Viterbi HMM on vocal-free Constant-Q chroma.
  3. Isolated monophonic Bass F0 via pure-NumPy YIN + key/chord/tessitura-constrained Viterbi.
  4. Isolated monophonic Lead F0 via YIN + voicing-clarity gating + anti-pinball Viterbi.
  5. Clean voice-led chord voicing generator from verified chord symbols (never raw FFT bins).

Every emitted note stream is designed to pass all 5 fail-closed invariants in `ear_gate.py`.
Pure NumPy/SciPy — zero librosa, zero soxr, zero GPL/NC dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from bandleader.music_kernel.ear_gate import (
    INSTRUMENT_RANGES,
    GateNote,
    compute_harmonic_chroma,
    scale_pitch_classes,
)

PC_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

# Temperley / Krumhansl-inspired key profiles (major & minor, C-aligned)
_MAJ_KEY_PROF = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN_KEY_PROF = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass(frozen=True)
class BeatGrid:
    bpm: float
    beat_times_s: tuple[float, ...]
    downbeat_indices: tuple[int, ...] = ()
    meter: int = 4


_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}

_CHORD_SUFFIX: dict[str, str] = {
    "maj": "",
    "min": "m",
    "7": "7",
    "m7": "m7",
    "maj7": "maj7",
    "m7b5": "m7b5",
    "dim7": "dim7",
}


@dataclass(frozen=True)
class ChordBeat:
    beat_index: int
    start_s: float
    end_s: float
    root_pc: int
    quality: str  # "maj" | "min" | "7" | "m7" | "maj7"

    @property
    def symbol(self) -> str:
        return f"{PC_NAMES[self.root_pc % 12]}{_CHORD_SUFFIX.get(self.quality, '')}"

    @property
    def chord_pcs(self) -> frozenset[int]:
        r = self.root_pc % 12
        ivs = _CHORD_INTERVALS.get(self.quality, (0, 4, 7))
        return frozenset((r + iv) % 12 for iv in ivs)


@dataclass
class FunctionalEarAnalysis:
    beat_grid: BeatGrid
    key_root: int
    key_mode: str  # "major" | "minor"
    key_confidence: float
    chords: list[ChordBeat] = field(default_factory=list)
    bass_notes: list[GateNote] = field(default_factory=list)
    lead_notes: list[GateNote] = field(default_factory=list)

    @property
    def key_name(self) -> str:
        return f"{PC_NAMES[self.key_root % 12]} {self.key_mode}"


def extract_beat_grid(
    audio_mono: np.ndarray,
    sr: int,
    *,
    bpm_min: float = 65.0,
    bpm_max: float = 165.0,
    hint_bpm: float | None = None,
) -> BeatGrid:
    """Estimate a steady local beat grid via zero-phase wideband onset autocorrelation."""
    y = np.asarray(audio_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur_s = len(y) / float(sr)
    if dur_s < 0.5:
        return BeatGrid(bpm=hint_bpm or 120.0, beat_times_s=(0.0,), downbeat_indices=(0,))

    hop = max(64, int(round(0.01 * sr)))  # 10 ms frame rate (100 Hz)
    dt = hop / float(sr)
    n_f = max(4, len(y) // hop)
    sq = y[: n_f * hop].reshape(n_f, hop) ** 2
    env = np.sqrt(np.mean(sq, axis=1) + 1e-12)
    flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    flux = flux - uniform_filter1d(flux, size=min(len(flux), 21))
    flux = np.maximum(0.0, flux)

    if hint_bpm is not None and bpm_min <= hint_bpm <= bpm_max:
        bpm = float(hint_bpm)
    else:
        ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
        lag_lo = max(1, int(round((60.0 / bpm_max) / dt)))
        lag_hi = min(len(ac) - 1, int(round((60.0 / bpm_min) / dt)))
        if lag_hi <= lag_lo or float(np.max(ac[lag_lo : lag_hi + 1])) <= 1e-12:
            bpm = 120.0
        else:
            # Mild perceptual prior centered near 115 BPM to avoid double/half-tempo flips
            lags = np.arange(lag_lo, lag_hi + 1, dtype=np.float64)
            bpms = 60.0 / (lags * dt)
            prior = np.exp(-0.5 * ((np.log2(bpms / 115.0)) / 0.55) ** 2)
            score = ac[lag_lo : lag_hi + 1] * prior
            best_lag = int(lags[int(np.argmax(score))])
            bpm = float(60.0 / (best_lag * dt))

    beat_s = 60.0 / bpm
    # Find optimal phase offset in [0, beat_s) maximizing onset flux alignment
    best_phase = 0.0
    best_val = -1.0
    for phase in np.linspace(0.0, beat_s, 40, endpoint=False):
        grid = np.arange(phase, dur_s, beat_s)
        idx = np.clip(np.round(grid / dt).astype(int), 0, len(flux) - 1)
        val = float(np.sum(flux[idx]))
        if val > best_val:
            best_val = val
            best_phase = float(phase)

    beats = tuple(round(float(t), 4) for t in np.arange(best_phase, dur_s + 1e-6, beat_s))
    if not beats or beats[0] > 0.15 * beat_s:
        beats = (0.0,) + beats
    downbeats = tuple(range(0, len(beats), 4))
    return BeatGrid(bpm=round(bpm, 2), beat_times_s=beats, downbeat_indices=downbeats, meter=4)


def estimate_key_from_chroma(chroma: np.ndarray) -> tuple[int, str, float]:
    """Estimate global key (root_pc, 'major'|'minor', confidence) from 12xT chroma."""
    mean_c = np.mean(chroma, axis=1)
    if float(np.sum(mean_c)) < 1e-9:
        return 0, "major", 0.0
    mean_c = mean_c - np.mean(mean_c)
    norm_c = float(np.linalg.norm(mean_c)) + 1e-12

    scores: list[tuple[float, int, str]] = []
    for root in range(12):
        for mode, prof in (("major", _MAJ_KEY_PROF), ("minor", _MIN_KEY_PROF)):
            p = np.roll(prof, root)
            p = p - np.mean(p)
            corr = float(np.dot(mean_c, p) / (norm_c * (float(np.linalg.norm(p)) + 1e-12)))
            scores.append((corr, root, mode))
    scores.sort(reverse=True)
    best_corr, best_root, best_mode = scores[0]
    second_corr = scores[1][0] if len(scores) > 1 else 0.0
    conf = max(0.0, min(1.0, best_corr - 0.5 * max(0.0, second_corr)))
    return best_root, best_mode, round(conf, 4)


def _chord_template(root: int, quality: str) -> np.ndarray:
    v = np.zeros(12, dtype=np.float64)
    ivs = _CHORD_INTERVALS.get(quality, (0, 4, 7))
    weights = (1.0, 0.85, 0.72, 0.65)
    for iv, w in zip(ivs, weights):
        v[(root + iv) % 12] = w
    return v / np.linalg.norm(v)


def decode_beat_chords_hmm(
    times: np.ndarray,
    chroma: np.ndarray,
    beat_grid: BeatGrid,
    key_root: int,
    key_mode: str,
    *,
    bass_chroma: np.ndarray | None = None,
    change_penalty: float = 0.26,
    off_beat_extra_penalty: float = 0.16,
    allow_sevenths: bool = True,
) -> list[ChordBeat]:
    """Decode a beat-synchronous chord progression (triads + optional 7ths) via Viterbi HMM."""
    beats = list(beat_grid.beat_times_s)
    dur_s = float(times[-1]) + (float(times[1] - times[0]) if len(times) > 1 else 0.04)
    if not beats:
        return []
    seg_bounds: list[tuple[float, float]] = []
    for i, b0 in enumerate(beats):
        b1 = beats[i + 1] if i + 1 < len(beats) else dur_s
        if b1 - b0 >= 0.12:
            seg_bounds.append((b0, b1))
    if not seg_bounds:
        return []

    qualities = ("maj", "min", "7", "m7", "maj7", "m7b5", "dim7") if allow_sevenths else ("maj", "min")
    states = [(r, q) for r in range(12) for q in qualities]
    n_st = len(states)
    templates = np.stack([_chord_template(r, q) for r, q in states], axis=0)
    scale_pcs = scale_pitch_classes(key_root, key_mode)

    # Precompute out-of-scale pitch classes per state for Evidence-Licensed secondary dominants & harmonic minor (`Claude Opus 5.5` law)
    state_out_pcs: list[list[int]] = []
    base_prior = np.zeros(n_st, dtype=np.float64)
    for si, (r, q) in enumerate(states):
        ivs = _CHORD_INTERVALS[q]
        pcs = [(r + iv) % 12 for iv in ivs]
        out_pcs = [pc for pc in pcs if pc not in scale_pcs]
        state_out_pcs.append(out_pcs)
        ratio = (len(pcs) - len(out_pcs)) / float(len(pcs))
        seventh_pen = -0.042 if len(ivs) == 4 else 0.0
        if q in ("m7b5", "dim7"):
            seventh_pen -= 0.025
        base_prior[si] = (0.14 if ratio >= 0.99 else (-0.18)) + seventh_pen

    n_b = len(seg_bounds)
    emit = np.zeros((n_b, n_st), dtype=np.float64)
    for bi, (s0, s1) in enumerate(seg_bounds):
        i0 = int(np.searchsorted(times, s0, side="left"))
        i1 = int(np.searchsorted(times, s1, side="right"))
        i1 = max(i0 + 1, min(chroma.shape[1], i1))
        i0 = min(i0, chroma.shape[1] - 1)
        c_vec = np.mean(chroma[:, i0:i1], axis=1)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 1e-9:
            c_unit = c_vec / c_norm
            c_max = float(np.max(c_unit)) + 1e-12
            loc_prior = base_prior.copy()
            # Evidence License: grant +0.10 to secondary dominant / harmonic-minor / half-dim states ONLY when every
            # chromatic tone actually exceeds its diatonic semitone neighbors by >= 1.3x in `c_unit`!
            for si, (r, q) in enumerate(states):
                out_pcs = state_out_pcs[si]
                if len(out_pcs) == 1:
                    pc_chr = out_pcs[0]
                    diat_nb = max(
                        c_unit[(pc_chr - 1) % 12] if ((pc_chr - 1) % 12) in scale_pcs else 0.0,
                        c_unit[(pc_chr + 1) % 12] if ((pc_chr + 1) % 12) in scale_pcs else 0.0,
                    )
                    if c_unit[pc_chr] >= 1.30 * (diat_nb + 1e-6) and c_unit[pc_chr] >= 0.28 * c_max:
                        loc_prior[si] = 0.10 + (0.0 if (q == "7" and c_unit[(r + 10) % 12] >= 0.34 * c_max) else -0.035)
                elif len(out_pcs) == 0 and q == "7" and c_unit[(r + 10) % 12] >= 0.36 * c_max:
                    loc_prior[si] += 0.035
            emit[bi] = templates @ c_unit + loc_prior
        else:
            emit[bi] = base_prior

        if bass_chroma is not None and bass_chroma.shape[1] == chroma.shape[1]:
            b_vec = np.mean(bass_chroma[:, i0:i1], axis=1)
            b_sum = float(np.sum(b_vec))
            if b_sum > 1e-6:
                b_prob = b_vec / b_sum
                for si, (r, q) in enumerate(states):
                    ivs = _CHORD_INTERVALS[q]
                    third = (r + ivs[1]) % 12
                    fifth = (r + ivs[2]) % 12
                    emit[bi, si] += 0.36 * b_prob[r] + 0.12 * b_prob[fifth] + 0.08 * b_prob[third]

    # Viterbi decoding with `downbeat_indices`-aligned metric weights + circle-of-fifths V(7)->I/i resolution bonus!
    db_set = set(int(d) for d in beat_grid.downbeat_indices if 0 <= int(d) < len(beats))
    half_set = set((int(d) + 2) for d in db_set)
    # Precompute functional resolution matrix `res_bonus[prev_st, cur_st]`
    res_bonus = np.zeros((n_st, n_st), dtype=np.float64)
    for pi, (pr, pq) in enumerate(states):
        for ci, (cr, cq) in enumerate(states):
            if pi == ci:
                continue
            if pq in ("7", "maj") and cr == (pr + 5) % 12 and cq in ("maj", "min", "m7", "maj7", "7"):
                res_bonus[pi, ci] = 0.14  # V(7) -> I / i dominant resolution
            elif pq == "dim7" and cr == (pr + 1) % 12 and cq in ("maj", "min", "m7", "7"):
                res_bonus[pi, ci] = 0.14  # vii°7 -> I / i leading-tone resolution
            elif pq == "m7b5" and cr == (pr + 5) % 12 and cq in ("7", "maj"):
                res_bonus[pi, ci] = 0.11  # iiø7 -> V7 minor cadence

    dp = np.zeros((n_b, n_st), dtype=np.float64)
    back = np.zeros((n_b, n_st), dtype=int)
    dp[0] = emit[0]

    for bi in range(1, n_b):
        if db_set:
            if bi in db_set:
                pen = max(0.10, change_penalty - 0.04)
            elif bi in half_set:
                pen = change_penalty + 0.02
            else:
                pen = change_penalty + off_beat_extra_penalty
        else:
            pen = change_penalty if (bi % 2 == 0) else (change_penalty + off_beat_extra_penalty)
        for cur in range(n_st):
            scores = dp[bi - 1] - np.maximum(0.06, pen - res_bonus[:, cur])
            scores[cur] = dp[bi - 1, cur]  # Zero cost to sustain same chord
            best_prev = int(np.argmax(scores))
            dp[bi, cur] = scores[best_prev] + emit[bi, cur]
            back[bi, cur] = best_prev

    path = [0] * n_b
    path[-1] = int(np.argmax(dp[-1]))
    for bi in range(n_b - 2, -1, -1):
        path[bi] = int(back[bi + 1, path[bi + 1]])

    return [
        ChordBeat(
            beat_index=bi,
            start_s=round(s0, 4),
            end_s=round(s1, 4),
            root_pc=states[path[bi]][0],
            quality=states[path[bi]][1],
        )
        for bi, (s0, s1) in enumerate(seg_bounds)
    ]


def _yin_frame_f0(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> tuple[float, float]:
    """Compute YIN F0 (Hz) and CMND clarity (lower = cleaner harmonic pitch) for one frame."""
    n = len(frame)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return 0.0, 1.0

    # FFT-accelerated difference function d(tau)
    x = frame - np.mean(frame)
    n_fft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(fx * np.conj(fx), n=n_fft)[: tau_max + 2]
    sq = x ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    w = n - tau_max
    if w < 16:
        return 0.0, 1.0
    # Compute energy terms for fixed integration window [0, w)
    e0 = cs[w]
    taus = np.arange(tau_max + 1)
    e_tau = cs[taus + w] - cs[taus]
    # Exact cross-correlation over [0, w)
    x_head = x[:w]
    fx_h = np.fft.rfft(x_head, n=n_fft)
    fx_full = np.fft.rfft(x, n=n_fft)
    cross = np.fft.irfft(np.conj(fx_h) * fx_full, n=n_fft)[: tau_max + 1]
    d = np.maximum(0.0, e0 + e_tau - 2.0 * cross)

    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += d[tau]
        cmnd[tau] = (d[tau] * tau / running) if running > 1e-12 else 1.0

    # First local minimum below threshold 0.25, else global minimum in [tau_min, tau_max]
    seg = cmnd[tau_min : tau_max + 1]
    tau_best = -1
    for i in range(1, len(seg) - 1):
        if seg[i] < 0.22 and seg[i] <= seg[i - 1] and seg[i] <= seg[i + 1]:
            tau_best = tau_min + i
            break
    if tau_best < 0:
        tau_best = tau_min + int(np.argmin(seg))

    clarity = float(cmnd[tau_best])
    # Parabolic interpolation around tau_best
    if 1 <= tau_best < tau_max:
        y0, y1, y2 = cmnd[tau_best - 1], cmnd[tau_best], cmnd[tau_best + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            tau_f = tau_best + shift
        else:
            tau_f = float(tau_best)
    else:
        tau_f = float(tau_best)

    return float(sr / max(1.0, tau_f)), clarity


def _fold_into_range(midi: int, lo_m: int, hi_m: int) -> int:
    m = int(midi)
    while m < lo_m:
        m += 12
    while m > hi_m:
        m -= 12
    return max(lo_m, min(hi_m, m))


def extract_monophonic_bass(
    bass_mono: np.ndarray,
    sr: int,
    beat_grid: BeatGrid,
    chords: list[ChordBeat],
    key_root: int,
    key_mode: str,
    *,
    instrument: str = "tuba",
    hop_s: float = 0.04,
) -> list[GateNote]:
    """Extract a clean, tessitura-safe, anti-pinball monophonic bass line from isolated `bass.wav`."""
    y = np.asarray(bass_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    # Bandpass 35..340 Hz to strip upper bleed while preserving fundamentals + 2nd harmonic
    nyq = 0.5 * sr
    sos = butter(4, [35.0 / nyq, min(0.95, 340.0 / nyq)], btype="bandpass", output="sos")
    y_bp = sosfiltfilt(sos, y)

    lo_m, hi_m = INSTRUMENT_RANGES.get(instrument, (34, 58))
    # Search YIN from 38 Hz up to instrument top so sub-octave roots are caught cleanly then folded
    fmin = 38.0
    fmax = 440.0 * (2.0 ** ((hi_m - 69) / 12.0))

    hop = max(64, int(round(hop_s * sr)))
    win = max(int(round(0.085 * sr)), int(2.2 * sr / fmin))  # >= 2.2 periods of lowest bass note
    n_frames = max(1, 1 + max(0, len(y_bp) - win) // hop)
    times = (np.arange(n_frames) * hop + win // 2) / float(sr)

    rms_arr = np.zeros(n_frames, dtype=np.float64)
    yin_midi = np.full(n_frames, -1, dtype=int)
    yin_clarity = np.ones(n_frames, dtype=np.float64)

    for fi in range(n_frames):
        s0 = fi * hop
        fr = y_bp[s0 : s0 + win]
        rms_arr[fi] = float(np.sqrt(np.mean(fr ** 2)) + 1e-12)
        if rms_arr[fi] < 1e-4:
            continue
        f0, clar = _yin_frame_f0(fr, sr, fmin, fmax)
        if f0 > 0.0 and clar < 0.48:
            m = int(round(69.0 + 12.0 * math.log2(f0 / 440.0)))
            yin_midi[fi] = _fold_into_range(m, lo_m, hi_m)
            yin_clarity[fi] = clar

    rms_db = 20.0 * np.log10(rms_arr)
    peak_db = float(np.percentile(rms_db, 95)) if len(rms_db) else -80.0
    if peak_db < -50.0:
        return []
    active_thresh = max(-48.0, peak_db - 22.0)

    # Also compute Constant-Q bass chroma so Viterbi combines YIN F0 + harmonic energy
    c_times, b_chroma = compute_harmonic_chroma(y_bp, sr, hop_s=hop_s, fmin_hz=38.0, fmax_hz=340.0)
    scale_pcs = scale_pitch_classes(key_root, key_mode)

    # States: 0 = REST, 1..K = playable MIDI pitches [lo_m..hi_m]
    pitches = list(range(lo_m, hi_m + 1))
    n_p = len(pitches)
    n_st = n_p + 1
    dp = np.full((n_frames, n_st), -1e9, dtype=np.float64)
    back = np.zeros((n_frames, n_st), dtype=int)

    def _chord_at(t_s: float) -> ChordBeat | None:
        for ch in chords:
            if ch.start_s <= t_s < ch.end_s:
                return ch
        return chords[-1] if chords else None

    for fi in range(n_frames):
        t_s = float(times[fi])
        is_active = rms_db[fi] >= active_thresh
        ci = min(b_chroma.shape[1] - 1, int(np.searchsorted(c_times, t_s)))
        ch = _chord_at(t_s)

        emit = np.zeros(n_st, dtype=np.float64)
        if not is_active:
            emit[0] = 2.5
            emit[1:] = -2.0
        else:
            emit[0] = -1.2
            ym = int(yin_midi[fi])
            clar = float(yin_clarity[fi])
            conf = max(0.0, 1.0 - clar / 0.50)
            for pi, m in enumerate(pitches):
                pc = m % 12
                sc = 1.6 * float(b_chroma[pc, ci])
                # Strong YIN F0 match (exact pitch > octave equivalent)
                if ym >= 0:
                    if m == ym:
                        sc += 2.2 * conf
                    elif abs(m - ym) == 12:
                        sc += 0.5 * conf
                    elif abs(m - ym) == 1:
                        sc += 0.2 * conf
                # Music-theory prior (chord root > chord fifth/third > scale tone > chromatic)
                if ch is not None:
                    if pc == ch.root_pc:
                        sc += 0.65
                    elif pc in ch.chord_pcs:
                        sc += 0.25
                if pc in scale_pcs:
                    sc += 0.20
                else:
                    sc -= 0.45
                # Slight preference for core register (avoid extreme top of tuba unless needed)
                if m > lo_m + 14:
                    sc -= 0.15
                emit[pi + 1] = sc

        if fi == 0:
            dp[0] = emit
            continue

        # Transition costs: high self-stay prevents frame jitter & octave pinball!
        for cur in range(n_st):
            if cur == 0:
                trans = np.full(n_st, -0.6)
                trans[0] = 0.0
            else:
                m_cur = pitches[cur - 1]
                trans = np.full(n_st, -2.6, dtype=np.float64)
                trans[0] = -0.8  # Re-entering from rest
                for prev in range(1, n_st):
                    if prev == cur:
                        trans[prev] = 0.0
                    else:
                        dist = abs(m_cur - pitches[prev - 1])
                        # Penalize wide leaps and especially octave flips!
                        if dist == 12:
                            trans[prev] = -3.8
                        else:
                            trans[prev] = -(1.45 + 0.14 * dist)
            scores = dp[fi - 1] + trans
            bp = int(np.argmax(scores))
            dp[fi, cur] = scores[bp] + emit[cur]
            back[fi, cur] = bp

    path = [0] * n_frames
    path[-1] = int(np.argmax(dp[-1]))
    for fi in range(n_frames - 2, -1, -1):
        path[fi] = int(back[fi + 1, path[fi + 1]])

    # Convert state path to clean GateNotes, enforcing hard minimum duration (>= 1/8 beat & >= 80 ms)
    beat_s = 60.0 / max(30.0, beat_grid.bpm)
    min_dur_s = max(0.080, 0.24 * beat_s)
    dur_total = len(y) / float(sr)

    raw_notes: list[GateNote] = []
    cur_st = 0
    s_idx = 0
    for fi in range(n_frames + 1):
        st = path[fi] if fi < n_frames else 0
        if st != cur_st:
            if cur_st > 0:
                t0 = max(0.0, float(times[s_idx]) - 0.5 * hop_s)
                t1 = min(dur_total, float(times[fi - 1]) + 0.5 * hop_s)
                if t1 - t0 >= min_dur_s:
                    seg_rms = float(np.mean(rms_db[s_idx:fi]))
                    vel = int(round(max(58, min(116, 72 + 1.8 * (seg_rms - active_thresh)))))
                    raw_notes.append(GateNote(round(t0, 4), round(t1, 4), pitches[cur_st - 1], vel, "sustained"))
            cur_st = st
            s_idx = fi

    return _merge_and_clean_monophonic(raw_notes, min_dur_s=min_dur_s)


def _merge_and_clean_monophonic(notes: list[GateNote], *, min_dur_s: float) -> list[GateNote]:
    """Ensure strictly non-overlapping, blip-free, pinball-free monophonic notes."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: n.start_s)
    merged: list[GateNote] = []
    for n in ordered:
        if n.duration_s < min_dur_s:
            continue
        if merged:
            prev = merged[-1]
            # Merge tiny gaps (< 45 ms) between identical pitches into one smooth sustained note
            if prev.midi == n.midi and (n.start_s - prev.end_s) <= 0.045:
                merged[-1] = GateNote(prev.start_s, n.end_s, prev.midi, max(prev.velocity, n.velocity), prev.articulation)
                continue
            # Strictly prevent any overlap
            if prev.end_s > n.start_s:
                new_end = round(n.start_s, 4)
                if new_end - prev.start_s >= min_dur_s:
                    merged[-1] = GateNote(prev.start_s, new_end, prev.midi, prev.velocity, prev.articulation)
                else:
                    merged.pop()
        merged.append(n)
    return merged


def arrange_chords_to_clean_voicing(
    chords: list[ChordBeat],
    *,
    instrument: str = "horn",
    register_center: int = 60,
    min_dur_s: float = 0.22,
    harmonic_mono: np.ndarray | None = None,
    sr: int = 44100,
    rest_drop_db: float = 16.0,
    articulate_hits: bool = False,
) -> list[GateNote]:
    """Convert beat-synchronous chord symbols into clash-free voice-led triad/7th voicings.

    Supports both sustained orchestral pads and rhythmic Hit-Lock brass punches (`articulate_hits=True`),
    gating out genuine acoustic rests/cuts when `harmonic_mono` is supplied.
    """
    if not chords:
        return []
    lo_m, hi_m = INSTRUMENT_RANGES.get(instrument, (48, 76))

    y_harm = None
    if harmonic_mono is not None and len(harmonic_mono) > 0:
        y_harm = np.asarray(harmonic_mono, dtype=np.float64)
        if y_harm.ndim > 1:
            y_harm = y_harm.mean(axis=1)

    active_chords: list[ChordBeat] = []
    if y_harm is not None:
        beat_rms = []
        for ch in chords:
            i0 = max(0, int(round(ch.start_s * sr)))
            i1 = min(len(y_harm), int(round(ch.end_s * sr)))
            seg = y_harm[i0:i1] if i1 > i0 else np.zeros(1)
            beat_rms.append(20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-12))
        ref_top = float(np.percentile(beat_rms, 90)) if beat_rms else -80.0
        gate_db = max(-48.0, ref_top - rest_drop_db)
        for ch, db in zip(chords, beat_rms):
            if db >= gate_db:
                active_chords.append(ch)
    else:
        active_chords = list(chords)

    if not active_chords:
        return []

    spans: list[tuple[float, float, int, str]] = []
    for ch in active_chords:
        if (
            spans
            and spans[-1][2] == ch.root_pc
            and spans[-1][3] == ch.quality
            and abs(ch.start_s - spans[-1][1]) <= 0.05
        ):
            s0, _, r, q = spans[-1]
            spans[-1] = (s0, ch.end_s, r, q)
        else:
            spans.append((ch.start_s, ch.end_s, ch.root_pc, ch.quality))

    # Optional rhythmic Hit-Lock splitting: re-articulate on strong harmonic envelope punches
    if articulate_hits and y_harm is not None:
        hop = max(64, int(round(0.02 * sr)))
        dt = hop / float(sr)
        n_f = max(4, len(y_harm) // hop)
        env = np.sqrt(np.mean(y_harm[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
        env_db = 20.0 * np.log10(env)
        flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
        p95 = float(np.percentile(flux, 95)) + 1e-12
        pks, _ = find_peaks(flux / p95, height=0.52, prominence=0.28, distance=max(2, int(round(min_dur_s / dt))))
        hit_times = [float(pk) * dt for pk in pks]

        split_spans: list[tuple[float, float, int, str]] = []
        top_db = float(np.percentile(env_db, 92))
        cut_db = max(-48.0, top_db - rest_drop_db)
        for s0, s1, r, q in spans:
            cuts = [s0] + [ht for ht in hit_times if s0 + min_dur_s <= ht <= s1 - min_dur_s] + [s1]
            for a, b in zip(cuts, cuts[1:]):
                # Trim silent tail inside sub-span so brass cuts cleanly on rests
                f0 = max(0, int(round(a / dt)))
                f1 = min(n_f, int(round(b / dt)))
                if f1 <= f0:
                    continue
                act = np.where(env_db[f0:f1] >= cut_db)[0]
                if len(act) == 0:
                    continue
                aa = a + float(act[0]) * dt
                bb = a + float(act[-1] + 1) * dt
                if bb - aa >= min_dur_s:
                    split_spans.append((aa, bb, r, q))
        spans = split_spans

    out: list[GateNote] = []
    valid_spans: list[tuple[float, float, int, str]] = []
    voicing_list: list[list[int]] = []
    prev_voicing: list[int] | None = None
    for s0, s1, root_pc, quality in spans:
        if s1 - s0 < min_dur_s:
            continue
        ivs = _CHORD_INTERVALS.get(quality, (0, 4, 7))
        # For 7th chords use lush shell+color voicing (root, 3rd, 7th) so 3 voices stay clash-free
        pcs = [(root_pc + ivs[0]) % 12, (root_pc + ivs[1]) % 12, (root_pc + ivs[-1]) % 12]
        if prev_voicing is None:
            base = _fold_into_range(60 + root_pc, max(lo_m, register_center - 8), min(hi_m - 7, register_center + 4))
            voicing = [
                base,
                _fold_into_range(base + ivs[1], lo_m, hi_m),
                _fold_into_range(base + ivs[-1], lo_m, hi_m),
            ]
        else:
            voicing = []
            for v_prev, pc in zip(prev_voicing, pcs):
                cands = [m for m in range(lo_m, hi_m + 1) if m % 12 == pc]
                best = min(cands, key=lambda m: abs(m - v_prev)) if cands else v_prev
                voicing.append(best)
        # Drop any rare minor-2nd clash inside the voicing (fail-safe harmony guard)
        clean_v: list[int] = []
        for m in sorted(set(voicing)):
            if any(abs(m - x) == 1 for x in clean_v):
                continue
            clean_v.append(m)
        prev_voicing = clean_v
        valid_spans.append((s0, s1, root_pc, quality))
        voicing_list.append(clean_v)

    # Dynamic velocity & articulation per span from real acoustic envelope (kills FLAT_VEL!)
    span_vels: list[int] = []
    span_arts: list[str] = []
    if y_harm is not None:
        raw_dbs = []
        crests = []
        for s0, s1, _, _ in valid_spans:
            i0 = max(0, int(round(s0 * sr)))
            i1 = min(len(y_harm), int(round(s1 * sr)))
            seg = y_harm[i0:i1] if i1 > i0 else np.zeros(1)
            rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
            # Peak 40 ms attack RMS vs tail RMS for sforzando / accent detection
            att_n = min(len(seg), max(1, int(0.05 * sr)))
            att_rms = float(np.sqrt(np.mean(seg[:att_n] ** 2)) + 1e-12)
            raw_dbs.append(20.0 * math.log10(rms))
            crests.append(20.0 * math.log10(att_rms / rms))
        lo_db = float(np.percentile(raw_dbs, 10)) if raw_dbs else -40.0
        hi_db = float(np.percentile(raw_dbs, 95)) if raw_dbs else -15.0
        span_db = max(6.0, hi_db - lo_db)
        for (s0, s1, _, _), db, cr in zip(valid_spans, raw_dbs, crests):
            u = max(0.0, min(1.0, (db - lo_db) / span_db))
            v = int(round(52 + u * 62))
            dur = s1 - s0
            if articulate_hits and dur <= 0.36:
                art = "staccato"
            elif cr >= 4.2:
                art = "sforzando"
                v = min(122, v + 8)
            else:
                art = "marcato" if articulate_hits else "sustained"
            span_vels.append(v)
            span_arts.append(art)
    else:
        span_vels = [88 if articulate_hits else 76 for _ in valid_spans]
        span_arts = ["marcato" if articulate_hits else "sustained" for _ in valid_spans]

    for (s0, s1, _, _), clean_v, vel, art in zip(valid_spans, voicing_list, span_vels, span_arts):
        for m in clean_v:
            out.append(GateNote(round(s0, 4), round(max(s0 + min_dur_s, s1 - 0.018), 4), m, vel, art))
    return out


def extract_clean_lead_melody(
    harmonic_mono: np.ndarray,
    sr: int,
    beat_grid: BeatGrid,
    chords: list[ChordBeat],
    key_root: int,
    key_mode: str,
    *,
    vocals_mono: np.ndarray | None = None,
    instrument: str = "trumpet",
    hop_s: float = 0.04,
    vocal_duck_db: float = -26.0,
) -> list[GateNote]:
    """Extract an anti-pinball, chord/key-guided monophonic lead line.

    Uses Constant-Q harmonic-summation pitch salience with sub-octave penalty
    (preventing 2nd-harmonic overtone jumps) plus strict vocal-gap awareness so brass
    leads stay silent while vocals dominate and step forward cleanly in vocal gaps.
    """
    y = np.asarray(harmonic_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    lo_m, hi_m = INSTRUMENT_RANGES.get(instrument, (60, 82))
    if instrument == "trumpet":
        # Keep lead trumpet in singing upper register (Eb4-Bb5) to prevent octave drops across rests.
        lo_m = max(lo_m, 63)
        hi_m = min(hi_m, 82)
    else:
        lo_m = max(lo_m, 58)
        hi_m = min(hi_m, 82)

    hop = max(64, int(round(hop_s * sr)))
    n_frames = max(1, 1 + max(0, len(y) - 1) // hop)
    times = np.arange(n_frames, dtype=np.float64) * (hop / float(sr))

    # Build Constant-Q energy per MIDI note from lo_m-12 to hi_m+19 for harmonic summation
    all_lo = max(36, lo_m - 12)
    all_hi = min(103, hi_m + 19)
    max_win = int(round(0.22 * sr))
    pad = max_win // 2 + 2
    y_pad = np.pad(y, (pad, pad), mode="constant")
    centers = pad + np.arange(n_frames) * hop

    note_pow: dict[int, np.ndarray] = {}
    for m in range(all_lo, all_hi + 1):
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        if f0 >= 0.45 * sr:
            continue
        win_len = int(round(min(0.22, max(0.055, 22.0 / f0)) * sr))
        if win_len % 2 == 1:
            win_len += 1
        half = win_len // 2
        n_idx = np.arange(win_len, dtype=np.float64) - half
        win = np.hanning(win_len)
        win /= (np.sum(win) + 1e-12)
        kernel = win * np.exp(-2j * np.pi * f0 * (n_idx / float(sr)))
        frames = y_pad[centers[:, None] + (np.arange(win_len) - half)[None, :]]
        note_pow[m] = np.abs(frames @ kernel) ** 2

    pitches = list(range(lo_m, hi_m + 1))
    salience = np.zeros((len(pitches), n_frames), dtype=np.float64)
    for pi, m in enumerate(pitches):
        e0 = note_pow.get(m, np.zeros(n_frames))
        e12 = note_pow.get(m + 12, np.zeros(n_frames))
        e19 = note_pow.get(m + 19, np.zeros(n_frames))
        e_sub = note_pow.get(m - 12, np.zeros(n_frames))
        # Reward fundamental + 2nd/3rd harmonics while penalizing if an octave below is strong!
        salience[pi] = np.maximum(0.0, e0 + 0.45 * e12 + 0.25 * e19 - 0.55 * e_sub)

    # Frame-wise normalize salience & compute harmonic RMS + optional vocal presence mask
    s_max = np.max(salience, axis=0, keepdims=True) + 1e-12
    sal_norm = salience / s_max

    h_rms = np.array([
        float(np.sqrt(np.mean(y[max(0, fi * hop - hop) : min(len(y), fi * hop + hop)] ** 2)) + 1e-12)
        for fi in range(n_frames)
    ])
    h_db = 20.0 * np.log10(h_rms)
    h_top = float(np.percentile(h_db, 92))
    h_active_thresh = max(-42.0, h_top - 14.0)

    vocal_loud = np.zeros(n_frames, dtype=bool)
    if vocals_mono is not None and len(vocals_mono) > 0:
        yv = np.asarray(vocals_mono, dtype=np.float64)
        if yv.ndim > 1:
            yv = yv.mean(axis=1)
        v_rms = np.array([
            float(np.sqrt(np.mean(yv[max(0, fi * hop - 2 * hop) : min(len(yv), fi * hop + 2 * hop)] ** 2)) + 1e-12)
            for fi in range(n_frames)
        ])
        vocal_loud = (20.0 * np.log10(v_rms)) > vocal_duck_db

    scale_pcs = scale_pitch_classes(key_root, key_mode)
    n_st = len(pitches) + 1  # 0 = REST
    dp = np.full((n_frames, n_st), -1e9, dtype=np.float64)
    back = np.zeros((n_frames, n_st), dtype=int)
    # Octave-memory anchor across rests so lead trumpet never suffers octave amnesia after a breath!
    anchor_midi = float(pitches[len(pitches) // 2])
    has_sung = False

    def _chord_at(t_s: float) -> ChordBeat | None:
        for ch in chords:
            if ch.start_s <= t_s < ch.end_s:
                return ch
        return chords[-1] if chords else None

    for fi in range(n_frames):
        t_s = float(times[fi])
        ch = _chord_at(t_s)
        emit = np.zeros(n_st, dtype=np.float64)
        if vocal_loud[fi] or h_db[fi] < h_active_thresh:
            emit[0] = 2.8
            emit[1:] = -2.2
        else:
            emit[0] = 0.2
            for pi, m in enumerate(pitches):
                pc = m % 12
                sc = 2.4 * float(sal_norm[pi, fi])
                if ch is not None and pc in ch.chord_pcs:
                    sc += 0.55
                if pc in scale_pcs:
                    sc += 0.30
                else:
                    sc -= 0.90  # Strong diatonic guard against chromatic noise
                emit[pi + 1] = sc

        if fi == 0:
            dp[0] = emit
            best_p = int(np.argmax(dp[0, 1:]))
            if dp[0, best_p + 1] > dp[0, 0]:
                anchor_midi = float(pitches[best_p])
                has_sung = True
            continue

        for cur in range(n_st):
            if cur == 0:
                trans = np.full(n_st, -0.5)
                trans[0] = 0.0
            else:
                m_cur = pitches[cur - 1]
                trans = np.full(n_st, -3.5, dtype=np.float64)
                # Preserve register memory across rests: penalize re-entering >= 7 semitones away!
                rest_pen = -0.9 - (0.16 * abs(m_cur - anchor_midi) if has_sung else 0.0)
                trans[0] = rest_pen
                for prev in range(1, n_st):
                    if prev == cur:
                        trans[prev] = 0.0
                    else:
                        dist = abs(m_cur - pitches[prev - 1])
                        if dist >= 10:
                            trans[prev] = -5.5  # Hard wall against octave/wide pinball!
                        else:
                            trans[prev] = -(1.8 + 0.22 * dist)
            scores = dp[fi - 1] + trans
            bp = int(np.argmax(scores))
            dp[fi, cur] = scores[bp] + emit[cur]
            back[fi, cur] = bp

        best_cur = int(np.argmax(dp[fi]))
        if best_cur > 0:
            anchor_midi = 0.80 * anchor_midi + 0.20 * float(pitches[best_cur - 1]) if has_sung else float(pitches[best_cur - 1])
            has_sung = True

    path = [0] * n_frames
    path[-1] = int(np.argmax(dp[-1]))
    for fi in range(n_frames - 2, -1, -1):
        path[fi] = int(back[fi + 1, path[fi + 1]])

    beat_s = 60.0 / max(30.0, beat_grid.bpm)
    min_dur_s = max(0.090, 0.24 * beat_s)
    dur_total = len(y) / float(sr)

    raw_notes: list[GateNote] = []
    cur_st = 0
    s_idx = 0
    for fi in range(n_frames + 1):
        st = path[fi] if fi < n_frames else 0
        if st != cur_st:
            if cur_st > 0:
                t0 = max(0.0, float(times[s_idx]) - 0.5 * hop_s)
                t1 = min(dur_total, float(times[fi - 1]) + 0.5 * hop_s)
                if t1 - t0 >= min_dur_s:
                    vel = int(round(max(66, min(114, 78 + 1.5 * (float(np.mean(h_db[s_idx:fi])) - h_active_thresh)))))
                    raw_notes.append(GateNote(round(t0, 4), round(t1, 4), pitches[cur_st - 1], vel, "sustained"))
            cur_st = st
            s_idx = fi

    # Clean semitone wobble (A -> B -> A within 0.9s where |A-B|==1) and stray isolated <0.40s blips
    cleaned = _merge_and_clean_monophonic(raw_notes, min_dur_s=min_dur_s)
    if len(cleaned) >= 3:
        stabilized: list[GateNote] = []
        i = 0
        while i < len(cleaned):
            if (
                i + 2 < len(cleaned)
                and cleaned[i].midi == cleaned[i + 2].midi
                and abs(cleaned[i + 1].midi - cleaned[i].midi) == 1
                and (cleaned[i + 2].start_s - cleaned[i].start_s) <= 1.2
            ):
                # Collapse back-and-forth semitone wobble onto the stable outer pitch
                span_end = cleaned[i + 2].end_s
                j = i + 3
                while (
                    j < len(cleaned)
                    and abs(cleaned[j].midi - cleaned[i].midi) <= 1
                    and (cleaned[j].start_s - span_end) <= 0.12
                ):
                    span_end = cleaned[j].end_s
                    j += 1
                stabilized.append(
                    GateNote(
                        cleaned[i].start_s,
                        span_end,
                        cleaned[i].midi,
                        max(n.velocity for n in cleaned[i:j]),
                        cleaned[i].articulation,
                    )
                )
                i = j
            else:
                stabilized.append(cleaned[i])
                i += 1
        cleaned = _merge_and_clean_monophonic(stabilized, min_dur_s=min_dur_s)

    # Drop isolated stray fragments (< 0.42 s) surrounded by silence or stranded at window edges
    final_notes: list[GateNote] = []
    for idx, n in enumerate(cleaned):
        gap_before = n.start_s if idx == 0 else (n.start_s - cleaned[idx - 1].end_s)
        gap_after = (dur_total - n.end_s) if idx + 1 == len(cleaned) else (cleaned[idx + 1].start_s - n.end_s)
        stranded_start = (idx == 0 and n.start_s < 0.15 and gap_after >= 1.2)
        stranded_end = (idx + 1 == len(cleaned) and (dur_total - n.end_s) < 0.15 and gap_before >= 1.2)
        if n.duration_s < 0.42 and ((gap_before >= 1.2 and gap_after >= 1.2) or stranded_start or stranded_end):
            continue
        final_notes.append(n)
    return final_notes


def extract_expression_cc(
    harmonic_mono: np.ndarray,
    sr: int,
    *,
    vocals_mono: np.ndarray | None = None,
    step_s: float = 0.06,
    preroll_s: float = 0.04,
    cc1_range: tuple[int, int] = (34, 114),
    cc11_range: tuple[int, int] = (46, 118),
    vocal_duck_cc: int = 24,
) -> list[tuple[float, int, int]]:
    """Extract smooth continuous (time_s, cc_num, value) CC1/CC11 expression curves.

    Follows the true acoustic dynamic swell/decay of the harmonic stem while softly ducking
    when vocals are loud so orchestral layers breathe inside the mix instead of sounding pasted on.
    """
    y = np.asarray(harmonic_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = max(64, int(round(step_s * sr)))
    n_f = max(2, len(y) // hop)
    env = np.sqrt(np.mean(y[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    env_db = uniform_filter1d(20.0 * np.log10(env), size=5)
    p15 = float(np.percentile(env_db, 15))
    p95 = float(np.percentile(env_db, 95))
    span = max(6.0, p95 - p15)
    norm = np.clip((env_db - p15) / span, 0.0, 1.0)

    duck = np.zeros(n_f, dtype=np.float64)
    if vocals_mono is not None and len(vocals_mono) > 0:
        yv = np.asarray(vocals_mono, dtype=np.float64)
        if yv.ndim > 1:
            yv = yv.mean(axis=1)
        nv = min(n_f, len(yv) // hop)
        if nv > 1:
            v_env = np.sqrt(np.mean(yv[: nv * hop].reshape(nv, hop) ** 2, axis=1) + 1e-12)
            v_db = uniform_filter1d(20.0 * np.log10(v_env), size=5)
            # Smoothly ramp ducking from 0 at -26 dB to 1 at -16 dB
            duck[:nv] = np.clip((v_db - (-26.0)) / 10.0, 0.0, 1.0)

    out: list[tuple[float, int, int]] = []
    lo1, hi1 = cc1_range
    lo11, hi11 = cc11_range
    for fi in range(n_f):
        t_s = max(0.0, round(fi * step_s - preroll_s, 4))
        v1 = int(round(max(18, min(124, lo1 + norm[fi] * (hi1 - lo1) - vocal_duck_cc * duck[fi]))))
        v11 = int(round(max(24, min(124, lo11 + norm[fi] * (hi11 - lo11) - 0.7 * vocal_duck_cc * duck[fi]))))
        out.append((t_s, 1, v1))
        out.append((t_s, 11, v11))
    return out


def extract_grid_drums(
    drums_mono: np.ndarray,
    sr: int,
    beat_grid: BeatGrid,
) -> dict[str, list[GateNote]]:
    """Beat-grid-aware 4-voice drum extractor (42 ms snare resolution for rolls & flams).

    Replaces the legacy 95 ms blind-spot detector by allowing fast DCI snare rolls/flams
    while softly snapping regular backbeats/kicks onto the 16th/triplet BeatGrid.
    """
    y = np.asarray(drums_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    nyq = 0.5 * sr
    hop = 128  # ~2.7 ms resolution at 48 kHz for crisp flams & rolls
    dt = hop / float(sr)

    def _band_env(lo_hz: float, hi_hz: float) -> np.ndarray:
        sos = butter(4, [lo_hz / nyq, min(0.97, hi_hz / nyq)], btype="bandpass", output="sos")
        b = sosfiltfilt(sos, y)
        win = 256
        n_f = max(1, (len(b) - win) // hop)
        sq = b[: n_f * hop + win] ** 2
        cs = np.concatenate([[0.0], np.cumsum(sq)])
        idx = np.arange(n_f) * hop
        return np.sqrt(np.maximum(0.0, (cs[idx + win] - cs[idx]) / float(win)))

    e_full = _band_env(35.0, 14000.0)
    local_db = 20.0 * np.log10(uniform_filter1d(e_full, size=max(3, int(round(0.25 / dt)))) + 1e-12)
    active = local_db >= -44.0

    # Build combined 16th + triplet candidate grid times from BeatGrid for soft snapping
    grid_slots: list[float] = []
    beats = list(beat_grid.beat_times_s)
    beat_s = 60.0 / max(30.0, beat_grid.bpm)
    for bi, b0 in enumerate(beats):
        span = (beats[bi + 1] - b0) if bi + 1 < len(beats) else beat_s
        for div in (4, 3):
            for k in range(div):
                grid_slots.append(b0 + span * (k / float(div)))
    grid_arr = np.array(sorted(set(round(t, 4) for t in grid_slots)), dtype=np.float64)

    def _soft_snap(t_s: float, tol_s: float = 0.020) -> float:
        if len(grid_arr) == 0:
            return t_s
        idx = int(np.argmin(np.abs(grid_arr - t_s)))
        if abs(float(grid_arr[idx]) - t_s) <= tol_s:
            return float(grid_arr[idx])
        return t_s

    def _pick(env: np.ndarray, *, rel_h: float, prom: float, min_gap_s: float, snap_tol: float) -> list[tuple[float, float]]:
        em = np.where(active, env, 0.0)
        flux = np.maximum(0.0, np.diff(em, prepend=em[0]))
        if not np.any(active):
            return []
        p99 = float(np.percentile(flux[active], 99)) + 1e-12
        e99 = float(np.percentile(em[active], 99)) + 1e-12
        pks, _ = find_peaks(flux / p99, height=rel_h, prominence=prom, distance=max(2, int(round(min_gap_s / dt))))
        hits = []
        for pk in pks:
            t_raw = float(pk) * dt
            t_q = _soft_snap(t_raw, tol_s=snap_tol) if snap_tol > 0 else t_raw
            amp = float(np.max(em[pk : min(len(em), pk + 4)])) / e99
            hits.append((round(t_q, 4), min(1.3, amp)))
        return hits

    e_kick = _band_env(38.0, 120.0)
    e_tom = _band_env(130.0, 350.0)
    e_snare = _band_env(450.0, 3800.0)
    e_cym = _band_env(5500.0, 14500.0)

    kicks = _pick(e_kick, rel_h=0.20, prom=0.10, min_gap_s=0.12, snap_tol=0.022)
    # 42 ms min gap lets genuine 32nd-note / triplet DCI snare rolls & flams pass cleanly without buzz!
    snares = _pick(e_snare, rel_h=0.24, prom=0.11, min_gap_s=0.042, snap_tol=0.014)
    toms = _pick(e_tom, rel_h=0.24, prom=0.11, min_gap_s=0.090, snap_tol=0.018)
    cyms = _pick(e_cym, rel_h=0.38, prom=0.18, min_gap_s=0.70, snap_tol=0.024)

    out: dict[str, list[GateNote]] = {"kick": [], "snare": [], "toms": [], "cymbals": []}
    for t, s in kicks:
        v = int(round(max(62, min(124, 66 + 54 * min(1.0, s)))))
        out["kick"].append(GateNote(t, round(t + 0.16, 4), 60, v, "marcato"))

    # Tag rapid snare bursts (< 95 ms gap) as rolls/flams and alternate round-robin keys 60/62/64
    for idx, (t, s) in enumerate(snares):
        prev_gap = (t - snares[idx - 1][0]) if idx > 0 else 1.0
        next_gap = (snares[idx + 1][0] - t) if idx + 1 < len(snares) else 1.0
        art = "flam" if min(prev_gap, next_gap) < 0.095 else "marcato"
        v = int(round(max(56, min(124, 58 + 62 * min(1.0, s)))))
        out["snare"].append(GateNote(t, round(t + 0.10, 4), 60 + (idx % 3) * 2, v, art))

    sn_t = [t for t, _ in snares]
    kk_t = [t for t, _ in kicks]
    for idx, (t, s) in enumerate(toms):
        if any(abs(t - kt) < 0.045 for kt in kk_t) and any(abs(t - st) < 0.040 for st in sn_t):
            continue
        v = int(round(max(58, min(118, 60 + 52 * min(1.0, s)))))
        out["toms"].append(GateNote(t, round(t + 0.14, 4), 60 + (idx % 2) * 2, v, "marcato"))

    for idx, (t, s) in enumerate(cyms):
        v = int(round(max(76, min(120, 78 + 38 * min(1.0, s)))))
        out["cymbals"].append(GateNote(t, round(t + 0.50, 4), 60 + (idx % 2) * 2, v, "marcato"))

    return out


def analyze_functional_ear(
    harmonic_mono: np.ndarray,
    bass_mono: np.ndarray,
    drums_mono: np.ndarray,
    sr: int,
    *,
    bass_instrument: str = "tuba",
    hint_bpm: float | None = None,
) -> FunctionalEarAnalysis:
    """Run the full Functional Ear v1 pipeline on vocal-free isolated stems."""
    # 1. Beat grid from drums (or harmonic if drums silent)
    d_rms = float(np.sqrt(np.mean(np.asarray(drums_mono, dtype=np.float64) ** 2)))
    clock_src = drums_mono if d_rms > 1e-3 else harmonic_mono
    grid = extract_beat_grid(clock_src, sr, hint_bpm=hint_bpm)

    # 2. Constant-Q chroma on vocal-free harmonic + bass stems
    times, h_chroma = compute_harmonic_chroma(harmonic_mono, sr, hop_s=0.04, fmin_hz=55.0, fmax_hz=2200.0)
    b_rms = float(np.sqrt(np.mean(np.asarray(bass_mono, dtype=np.float64) ** 2)))
    if b_rms > 1e-3:
        _, b_chroma = compute_harmonic_chroma(bass_mono, sr, hop_s=0.04, fmin_hz=38.0, fmax_hz=340.0)
        # Blend harmonic + bass chroma for robust key detection
        comb_chroma = 0.70 * h_chroma + 0.30 * b_chroma
    else:
        b_chroma = None
        comb_chroma = h_chroma

    key_root, key_mode, key_conf = estimate_key_from_chroma(comb_chroma)

    # 3. Beat-synchronous chord progression HMM
    chords = decode_beat_chords_hmm(
        times,
        h_chroma,
        grid,
        key_root,
        key_mode,
        bass_chroma=b_chroma,
    )

    # 4. Isolated monophonic bass line
    bass_src = bass_mono if b_rms > 1e-3 else harmonic_mono
    bass_notes = extract_monophonic_bass(
        bass_src,
        sr,
        grid,
        chords,
        key_root,
        key_mode,
        instrument=bass_instrument,
    )

    return FunctionalEarAnalysis(
        beat_grid=grid,
        key_root=key_root,
        key_mode=key_mode,
        key_confidence=key_conf,
        chords=chords,
        bass_notes=bass_notes,
        lead_notes=[],
    )


@dataclass
class BarEarContext:
    """Per-bar musical context exported from Global Functional Ear to System 1 (`arranger_s1`)."""

    bar_index: int
    start_s: float
    end_s: float
    bpm: float
    key_root: int
    key_mode: str
    modulation_flag: bool
    phrase_pos_4: int
    phrase_pos_8: int
    is_cadence_bar: bool
    chord_symbol: str
    root_pc: int
    chord_pcs: tuple[int, ...]
    chord_change_slots: tuple[int, ...]
    anticipation_slot: int | None
    cut_slots: tuple[int, ...]
    vocal_active_ratio: float
    vocal_breath_slots: tuple[int, ...]
    vocal_contour: str  # "rising" | "falling" | "held" | "silent"
    guitar_rms_db: float
    bass_rms_db: float
    brass_band_rms_db: float
    harmonic_flux: float
    kick_slots: tuple[int, ...]
    snare_slots: tuple[int, ...]
    tom_or_cym_slots: tuple[int, ...]


@dataclass
class GlobalSongEarReport:
    beat_grid: BeatGrid
    home_key_root: int
    home_key_mode: str
    bar_keys: list[tuple[int, str, bool]]  # (root, mode, modulation_flag) per bar
    chords: list[ChordBeat]
    bass_notes: list[GateNote]
    lead_notes: list[GateNote]
    bars: list[BarEarContext]


def decode_global_key_trajectory(
    times: np.ndarray,
    chroma: np.ndarray,
    beat_grid: BeatGrid,
    *,
    mod_penalty: float = 2.6,
) -> tuple[int, str, list[tuple[int, str, bool]]]:
    """Decode song-wide key trajectory across all bars with a high modulation barrier.

    Prevents 10-second chunk key drift (e.g. Eb minor -> Bb major / Ab minor) while still
    allowing genuine structural modulations sustained over >= 6-8 bars.
    """
    home_root, home_mode, _ = estimate_key_from_chroma(chroma)
    beats = list(beat_grid.beat_times_s)
    dbs = list(beat_grid.downbeat_indices)
    if not beats or not dbs:
        return home_root, home_mode, [(home_root, home_mode, False)]

    dur_s = float(times[-1]) + 0.04
    beat_s = 60.0 / max(30.0, beat_grid.bpm)
    states = [(r, m) for r in range(12) for m in ("major", "minor")]
    profs = []
    for r, m in states:
        p = np.roll(_MAJ_KEY_PROF if m == "major" else _MIN_KEY_PROF, r)
        p = p - np.mean(p)
        profs.append(p / (float(np.linalg.norm(p)) + 1e-12))
    prof_mat = np.stack(profs, axis=0)  # [24, 12]

    n_bars = len(dbs)
    emit = np.zeros((n_bars, 24), dtype=np.float64)
    for bi, db_i in enumerate(dbs):
        if db_i >= len(beats):
            break
        s0 = beats[db_i]
        next_db = dbs[bi + 1] if bi + 1 < n_bars else len(beats)
        s1 = beats[next_db] if next_db < len(beats) else max(s0 + beat_s, dur_s)
        i0 = int(np.searchsorted(times, s0, side="left"))
        i1 = max(i0 + 1, min(chroma.shape[1], int(np.searchsorted(times, s1, side="right"))))
        i0 = min(i0, chroma.shape[1] - 1)
        c_vec = np.mean(chroma[:, i0:i1], axis=1)
        if float(np.sum(c_vec)) > 1e-6:
            c_c = c_vec - np.mean(c_vec)
            emit[bi] = prof_mat @ (c_c / (float(np.linalg.norm(c_c)) + 1e-12))
        # Mild anchor toward global home key so quiet/sparse bars never drift
        home_idx = states.index((home_root, home_mode))
        emit[bi, home_idx] += 0.12

    dp = np.zeros((n_bars, 24), dtype=np.float64)
    back = np.zeros((n_bars, 24), dtype=int)
    dp[0] = emit[0]
    for bi in range(1, n_bars):
        for cur in range(24):
            scores = dp[bi - 1] - mod_penalty
            scores[cur] = dp[bi - 1, cur]
            bp = int(np.argmax(scores))
            dp[bi, cur] = scores[bp] + emit[bi, cur]
            back[bi, cur] = bp

    path = [0] * n_bars
    path[-1] = int(np.argmax(dp[-1]))
    for bi in range(n_bars - 2, -1, -1):
        path[bi] = int(back[bi + 1, path[bi + 1]])

    bar_keys: list[tuple[int, str, bool]] = []
    for bi, st_i in enumerate(path):
        r, m = states[st_i]
        mod_flag = (bi > 0) and (st_i != path[bi - 1])
        bar_keys.append((r, m, mod_flag))
    return home_root, home_mode, bar_keys


def analyze_global_song_ear(
    other_mono: np.ndarray,
    piano_mono: np.ndarray,
    guitar_mono: np.ndarray,
    bass_mono: np.ndarray,
    drums_mono: np.ndarray,
    vocals_mono: np.ndarray | None,
    sr: int,
    *,
    bass_instrument: str = "tuba",
    kick_slots_by_bar: list[tuple[int, ...]] | None = None,
    snare_slots_by_bar: list[tuple[int, ...]] | None = None,
    tom_cym_slots_by_bar: list[tuple[int, ...]] | None = None,
) -> GlobalSongEarReport:
    """Analyze an entire song continuously with ONE clock, ONE global key HMM, and per-bar contexts."""
    y_oth = np.asarray(other_mono, dtype=np.float64)
    y_pno = np.asarray(piano_mono, dtype=np.float64)
    y_gtr = np.asarray(guitar_mono, dtype=np.float64)
    y_bas = np.asarray(bass_mono, dtype=np.float64)
    y_drm = np.asarray(drums_mono, dtype=np.float64)
    y_voc = np.asarray(vocals_mono, dtype=np.float64) if vocals_mono is not None else np.zeros_like(y_oth)
    y_harm = y_oth + y_pno + y_gtr

    # 1. Single song-wide BeatGrid anchored on active drum body (avoiding quiet rubato intro skew)
    d_rms = float(np.sqrt(np.mean(y_drm ** 2)))
    grid = extract_beat_grid(y_drm if d_rms > 1e-3 else y_harm, sr)

    # 2. Single song-wide Constant-Q chroma (vocal-free!) + global Key HMM
    times, h_chroma = compute_harmonic_chroma(y_harm, sr, hop_s=0.04, fmin_hz=55.0, fmax_hz=2200.0)
    _, b_chroma = compute_harmonic_chroma(y_bas, sr, hop_s=0.04, fmin_hz=38.0, fmax_hz=340.0)
    comb_chroma = 0.72 * h_chroma + 0.28 * b_chroma
    home_root, home_mode, bar_keys = decode_global_key_trajectory(times, comb_chroma, grid, mod_penalty=2.6)

    # 3. Song-wide beat-synchronous 7th-chord progression anchored to global home key
    chords = decode_beat_chords_hmm(
        times, h_chroma, grid, home_root, home_mode, bass_chroma=b_chroma
    )

    # 4. Continuous song-wide Bass F0 (falls back to harmonic low end during silent bass intro/outro)
    # Build composite bass source where silent (< -46 dB) 1-second spans read low-passed harmonic stem
    win_1s = max(1, sr)
    n_sec = max(1, len(y_bas) // win_1s)
    bas_comp = y_bas.copy()
    for si in range(n_sec + 1):
        a, b = si * win_1s, min(len(y_bas), (si + 1) * win_1s)
        if b > a:
            seg_db = 20.0 * math.log10(float(np.sqrt(np.mean(y_bas[a:b] ** 2))) + 1e-12)
            if seg_db < -46.0:
                bas_comp[a:b] = y_harm[a:b]
    bass_notes = extract_monophonic_bass(
        bas_comp, sr, grid, chords, home_root, home_mode, instrument=bass_instrument
    )

    # 5. Continuous song-wide Lead Melody with octave-memory across rests & vocal-gap mask
    lead_notes = extract_clean_lead_melody(
        y_oth, sr, grid, chords, home_root, home_mode, vocals_mono=y_voc, instrument="trumpet"
    )

    # 6. Export per-bar `BarEarContext` for System 1 (`arranger_s1`)
    beats = list(grid.beat_times_s)
    dbs = list(grid.downbeat_indices)
    beat_s = 60.0 / max(30.0, grid.bpm)
    dur_total = len(y_oth) / float(sr)
    bars: list[BarEarContext] = []

    for bi, db_i in enumerate(dbs):
        if db_i >= len(beats):
            break
        b0 = beats[db_i]
        next_db = dbs[bi + 1] if bi + 1 < len(dbs) else len(beats)
        b1 = beats[next_db] if next_db < len(beats) else min(dur_total, b0 + 4.0 * beat_s)
        bar_dur = max(0.25, b1 - b0)
        s0, s1 = max(0, int(round(b0 * sr))), min(len(y_oth), int(round(b1 * sr)))
        if s1 <= s0:
            continue

        k_root, k_mode, mod_flag = bar_keys[bi] if bi < len(bar_keys) else (home_root, home_mode, False)
        bar_chords = [c for c in chords if b0 - 0.05 <= c.start_s < b1 - 0.05]
        dom_ch = bar_chords[0] if bar_chords else (chords[-1] if chords else ChordBeat(0, b0, b1, k_root, "min"))

        # Detect chord change slots (0..15) and 4& anticipation (slot 14)
        chg_slots = []
        prev_sym = dom_ch.symbol
        for c in bar_chords[1:]:
            if c.symbol != prev_sym:
                sl = int(round(((c.start_s - b0) / bar_dur) * 16)) % 16
                chg_slots.append(sl)
                prev_sym = c.symbol

        # 16-slot envelopes for cuts, vocal breaths, and harmonic flux
        slot_len = max(1, (s1 - s0) // 16)
        h_slot_db = []
        v_slot_db = []
        for sl in range(16):
            ia = s0 + sl * slot_len
            ib = min(s1, ia + slot_len)
            h_slot_db.append(20.0 * math.log10(float(np.sqrt(np.mean(y_harm[ia:ib] ** 2))) + 1e-12))
            v_slot_db.append(20.0 * math.log10(float(np.sqrt(np.mean(y_voc[ia:ib] ** 2))) + 1e-12))

        h_bar_top = max(h_slot_db) if h_slot_db else -80.0
        cut_slots = tuple(sl for sl, db in enumerate(h_slot_db) if h_bar_top > -40.0 and db < h_bar_top - 15.0)
        voc_act_slots = [sl for sl, db in enumerate(v_slot_db) if db > -27.0]
        voc_breath_slots = tuple(sl for sl, db in enumerate(v_slot_db) if db <= -27.0)
        voc_ratio = round(len(voc_act_slots) / 16.0, 3)

        if voc_ratio < 0.15:
            voc_contour = "silent"
        else:
            first_h = float(np.mean(v_slot_db[:8]))
            second_h = float(np.mean(v_slot_db[8:]))
            voc_contour = "rising" if second_h - first_h > 2.5 else ("falling" if first_h - second_h > 2.5 else "held")

        # Anticipation on slot 14 if harmonic spike (> +3.5 dB over slot 12-13) right at bar tail
        antic_slot = 14 if (len(h_slot_db) == 16 and h_slot_db[14] > max(h_slot_db[12], h_slot_db[13]) + 3.5) else None

        g_db = round(20.0 * math.log10(float(np.sqrt(np.mean(y_gtr[s0:s1] ** 2))) + 1e-12), 2)
        b_db = round(20.0 * math.log10(float(np.sqrt(np.mean(y_bas[s0:s1] ** 2))) + 1e-12), 2)
        br_db = round(20.0 * math.log10(float(np.sqrt(np.mean(y_oth[s0:s1] ** 2))) + 1e-12), 2)
        h_flux = round(float(np.mean(np.maximum(0.0, np.diff(h_slot_db)))), 3)

        # Cadence V -> I check into next bar
        next_chords = [c for c in chords if b1 - 0.05 <= c.start_s < b1 + bar_dur]
        next_root = next_chords[0].root_pc if next_chords else k_root
        is_cad = ((dom_ch.root_pc - next_root) % 12) == 7

        bars.append(
            BarEarContext(
                bar_index=bi,
                start_s=round(b0, 4),
                end_s=round(b1, 4),
                bpm=grid.bpm,
                key_root=k_root,
                key_mode=k_mode,
                modulation_flag=mod_flag,
                phrase_pos_4=(bi % 4) + 1,
                phrase_pos_8=(bi % 8) + 1,
                is_cadence_bar=is_cad,
                chord_symbol=dom_ch.symbol,
                root_pc=dom_ch.root_pc,
                chord_pcs=tuple(sorted(dom_ch.chord_pcs)),
                chord_change_slots=tuple(sorted(set(chg_slots))),
                anticipation_slot=antic_slot,
                cut_slots=cut_slots,
                vocal_active_ratio=voc_ratio,
                vocal_breath_slots=voc_breath_slots,
                vocal_contour=voc_contour,
                guitar_rms_db=g_db,
                bass_rms_db=b_db,
                brass_band_rms_db=br_db,
                harmonic_flux=h_flux,
                kick_slots=kick_slots_by_bar[bi] if (kick_slots_by_bar and bi < len(kick_slots_by_bar)) else (),
                snare_slots=snare_slots_by_bar[bi] if (snare_slots_by_bar and bi < len(snare_slots_by_bar)) else (),
                tom_or_cym_slots=tom_cym_slots_by_bar[bi] if (tom_cym_slots_by_bar and bi < len(tom_cym_slots_by_bar)) else (),
            )
        )

    return GlobalSongEarReport(
        beat_grid=grid,
        home_key_root=home_root,
        home_key_mode=home_mode,
        bar_keys=bar_keys,
        chords=chords,
        bass_notes=bass_notes,
        lead_notes=lead_notes,
        bars=bars,
    )
