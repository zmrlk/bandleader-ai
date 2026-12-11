"""4-Stream Polyphonic Harmonic-Temporal Decomposition & Pitch-Flux/Viterbi Ear (`v8`, `voice_stream_ear`).

Replaces brittle single-bar-archetype `attack_windows` slicing and monophonic `Basic Pitch` bass chopping
with a physics-informed inverse solver running on Apple Silicon PyTorch MPS GPU (with deterministic CPU fallback):

  1. Cross-Stem Drum-Wiener & Surgical Vocal-Harmonic Bleed Cancellation:
     - Removes `drums.wav` broadband bleed and `vocals.wav` narrowband harmonic comb lines from
       `other + piano + guitar` while preserving shared accompaniment chord tones.
  2. Stream `V1_BASS` (`MIDI 28..53`, Dual-Stem `bass + lowpass_260Hz(other)` High-Resolution Comb Viterbi):
     - Eliminates Demucs low-brass stem dropouts (e.g. trombones/tubas routed to `other.wav`) and
       eliminates `Basic Pitch` `< 160 ms` machine-gun chopping on sustained bass notes with kick ripple.
  3. PyTorch MPS Dual-Timbre (`OPEN_HORN` + `PLUNGER_FORMANT`) Sparse Harmonic-Comb Solver (`Y ≈ W @ H`):
     - Models both decaying open brass/string harmonics and `1000-1700 Hz` plunger-muted trumpet formants
       (`2*f0` & `3*f0` up to `+8 dB` above `f0`), preventing `3*f0` overtone hallucinations while
       measuring `is_muted_plunger` directly from the physical `H_mute / (H_open + H_mute)` ratio.
  4. Independent Multi-Timescale Polyphonic Stream Extraction + Forward-Projection Residual Pass:
     - `V2_INNER_CHOIR` (`MIDI 46..78`, up to 4 simultaneous sustained/chordal voices tracked per pitch
       without chopping held horns when upper brass moves).
     - `V3_MOVING_LEAD` (`MIDI 60..86`, constant-RMS legato pitch-flux & melodic Viterbi tracker with
       physical plunger-formant and downward `fall` contour detection).
     - `V4_UPPER_WOODWIND` (`MIDI 71..93`, post-`V1..V3` + muted-formant residual tracked across
       auto-selected `{12, 16, 20}` bar subdivisions).

100% general signal physics — zero song-specific rules, zero GPL/NC/`librosa`/`soxr`/`pretty_midi`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

from bandleader.music_kernel.cryo_ear_refiner import AcousticRegime
from bandleader.music_kernel.ear_gate import GateNote, _local_window_rms_db, scale_pitch_classes

try:
    import torch
except Exception:  # pragma: no cover - optional fallback if torch absent
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LeadBrassEvent:
    start_s: float
    end_s: float
    midi: int
    velocity: int
    articulation: str
    is_muted_plunger: bool = False
    contour_drop_st: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_gate_note(self) -> GateNote:
        return GateNote(self.start_s, self.end_s, self.midi, self.velocity, self.articulation)


@dataclass(frozen=True)
class VoiceStreamDecomposition:
    bass_notes: tuple[GateNote, ...]
    choir_notes: tuple[GateNote, ...]
    lead_notes: tuple[LeadBrassEvent, ...]
    woodwind_notes: tuple[GateNote, ...]
    device_used: str
    forward_residual_db_gain: float


def _select_torch_device(prefer_mps: bool = True) -> str:
    if torch is None:
        return "numpy_cpu"
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _snap_to_bar_lattice(
    t_val: float,
    bar_windows_s: tuple[tuple[float, float], ...],
    bar_regimes: tuple[AcousticRegime, ...],
    *,
    allowed_divs: tuple[int, ...] = (12, 16),
    max_snap_s: float = 0.036,
) -> float:
    """Snap `t_val` to the nearest bar subdivision lattice point if inside a `GROOVE_PULSE` bar."""
    for b_i, (bs, be) in enumerate(bar_windows_s):
        if bs - 0.04 <= t_val <= be + 0.04:
            if b_i < len(bar_regimes) and bar_regimes[b_i] != AcousticRegime.GROOVE_PULSE:
                return round(max(0.0, t_val), 4)
            bdur = be - bs
            if bdur < 0.60:
                return round(max(0.0, t_val), 4)
            best_g = t_val
            best_d = max_snap_s + 1.0
            for div in allowed_divs:
                step = bdur / float(div)
                k = int(round((t_val - bs) / step))
                k = max(0, min(div, k))
                cand = bs + k * step
                d = abs(cand - t_val)
                if d < best_d:
                    best_d = d
                    best_g = cand
            if best_d <= max_snap_s:
                return round(max(0.0, best_g), 4)
            return round(max(0.0, t_val), 4)
    return round(max(0.0, t_val), 4)


def _extract_v1_bass_stream(
    bass_mono: np.ndarray,
    other_mono: np.ndarray,
    drums_mono: np.ndarray,
    sr: int,
    bar_windows_s: tuple[tuple[float, float], ...],
    bar_regimes: tuple[AcousticRegime, ...],
    key_by_bar: list[tuple[int, str]],
) -> list[GateNote]:
    """Decode `V1_BASS` (`MIDI 28..53`) from `bass + lowpass_260Hz(other)` via High-Res Harmonic-Comb Viterbi.

    Solves both Demucs low-brass dropouts (`bass.wav == 0` while `other.wav < 260 Hz` plays trombones/tubas)
    and `Basic Pitch` `<160 ms` machine-gun chopping on sustained notes with drum-kick amplitude ripple.
    """
    n_samples = min(len(bass_mono), len(other_mono))
    if n_samples < int(0.20 * sr):
        return []
    dur_s = n_samples / float(sr)

    sos_bs = butter(4, min(500.0, 0.44 * sr), btype="lowpass", fs=sr, output="sos")
    sos_ot = butter(4, min(560.0, 0.44 * sr), btype="lowpass", fs=sr, output="sos")
    sos_ot_gate = butter(4, min(310.0, 0.40 * sr), btype="lowpass", fs=sr, output="sos")
    ot_lp = sosfiltfilt(sos_ot, other_mono[:n_samples])
    ot_gate_lp = sosfiltfilt(sos_ot_gate, other_mono[:n_samples])
    bs_lp = sosfiltfilt(sos_bs, bass_mono[:n_samples])
    dr_lp = sosfiltfilt(sos_ot, drums_mono[:n_samples]) if len(drums_mono) >= n_samples else np.zeros(n_samples)

    # Downsample `bs_lp`, `ot_lp`, and `dr_lp` separately to ~3000 Hz so we can weight `other_low` adaptively per frame:
    #   - When dedicated `bass.wav` is strong (>= -30 dB), use ~96% pure `bass.wav` so 220-330 Hz inner chords in `other.wav`
    #     never wobble sustained bass pitches mid-note.
    #   - When `bass.wav` drops out (<= -34.5 dB, e.g. source separator routing low trombones/tubas into `other.wav`),
    #     seamlessly switch to 100% `ot_lp`.
    target_sr = 3000
    g = math.gcd(int(sr), target_sr)
    up = target_sr // g
    down = int(sr) // g
    if down > 1 and up <= 64:
        y_ot_low = resample_poly(ot_lp, up, down)
        y_bs_only = resample_poly(bs_lp, up, down)
        y_dr_low = resample_poly(dr_lp, up, down)
        sr_low = sr * up / float(down)
    else:
        dec = max(1, int(round(sr / 3000.0)))
        y_ot_low = resample_poly(ot_lp, 1, dec)
        y_bs_only = resample_poly(bs_lp, 1, dec)
        y_dr_low = resample_poly(dr_lp, 1, dec)
        sr_low = sr / float(dec)

    hop = max(12, int(round(0.012 * sr_low)))
    nperseg = min(len(y_bs_only), max(128, int(round(0.092 * sr_low))))
    nfft = max(4096, 1 << (nperseg - 1).bit_length())
    freqs, times, z_ot = stft(y_ot_low, fs=sr_low, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)
    _, _, z_bs = stft(y_bs_only, fs=sr_low, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)
    _, _, z_dr = stft(y_dr_low, fs=sr_low, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)

    p_ot = np.abs(z_ot) ** 2
    p_bs = np.abs(z_bs) ** 2
    p_dr = np.abs(z_dr) ** 2
    n_f = p_bs.shape[1]
    if n_f < 3:
        return []

    # Frame RMS dB of `bs_lp`, `ot_gate_lp`, and `dr_lp` for continuous adaptive cross-stem gating & window-invariant bleed removal
    frame_db = np.zeros(n_f, dtype=np.float64)
    bass_only_db = np.zeros(n_f, dtype=np.float64)
    ot_only_db = np.zeros(n_f, dtype=np.float64)
    dr_only_db = np.zeros(n_f, dtype=np.float64)
    w_ot_frame = np.zeros(n_f, dtype=np.float64)
    for fi, tv in enumerate(times):
        b_db = _local_window_rms_db(bs_lp, sr, float(tv), half_win_s=0.038)
        o_db = _local_window_rms_db(ot_gate_lp, sr, float(tv), half_win_s=0.038)
        d_db = _local_window_rms_db(dr_lp, sr, float(tv), half_win_s=0.038)
        bass_only_db[fi] = b_db
        ot_only_db[fi] = o_db
        dr_only_db[fi] = d_db
        # Ramp `w_ot` smoothly from 0.04 (when `b_db >= -30.0 dB`) to 1.00 (when `b_db <= -34.5 dB`)
        w_ot = float(np.clip((-30.0 - b_db) / 4.5, 0.04, 1.0))
        w_ot_frame[fi] = w_ot
        # Smooth power-domain blend (zero artificial step discontinuity at -32 dB!)
        p_blend = (1.0 - 0.88 * w_ot) * (10.0 ** (b_db / 10.0)) + w_ot * (10.0 ** ((o_db - 1.2) / 10.0))
        frame_db[fi] = 10.0 * math.log10(p_blend + 1e-18)

    # Window-invariant cross-stem low kick-bleed subtraction calibrated strictly on true low-register pitched tacet frames
    solo_kick = (dr_only_db >= -33.0) & (ot_only_db <= -44.0)
    if int(np.sum(solo_kick)) >= 4:
        alpha_k = np.clip(np.median(p_ot[:, solo_kick] / (p_dr[:, solo_kick] + 1e-16), axis=1), 0.0, 0.28)
    else:
        alpha_k = np.full(len(freqs), 0.03, dtype=np.float64)
    p_ot_clean = np.maximum(0.0, p_ot - 1.15 * alpha_k[:, None] * p_dr)

    p_eff = 1.65 * p_bs + (w_ot_frame[None, :] * p_ot_clean)

    # Calibrate time-domain dB envelope on `fused_low` and `bs_lp` at frame times
    df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    m_min, m_max = 30, 53  # Gb1 (46.25 Hz) .. F3 (174.6 Hz) — avoids <45 Hz concert-kick sub-boom (`E1=41Hz`)!
    n_p = m_max - m_min + 1

    # Prebuild harmonic comb weights [n_p, len(freqs)] and fundamental-only weights
    w_comb = np.zeros((n_p, len(freqs)), dtype=np.float64)
    w_f0 = np.zeros((n_p, len(freqs)), dtype=np.float64)
    w_low12 = np.zeros((n_p, len(freqs)), dtype=np.float64)
    harm_weights = ((1, 1.00), (2, 0.88), (3, 0.68), (4, 0.46), (5, 0.28))
    for idx_p in range(n_p):
        m_val = m_min + idx_p
        f0 = 440.0 * (2.0 ** ((m_val - 69.0) / 12.0))
        for h_k, hw in harm_weights:
            fh = f0 * h_k
            if fh >= 0.47 * sr_low:
                break
            sig_hz = max(df_hz * 0.95, 0.016 * fh)
            mask = np.abs(freqs - fh) <= 2.6 * sig_hz
            if np.any(mask):
                g_k = np.exp(-0.5 * ((freqs[mask] - fh) / sig_hz) ** 2)
                g_k /= float(np.max(g_k)) + 1e-15
                w_comb[idx_p, mask] = np.maximum(w_comb[idx_p, mask], hw * g_k)
                if h_k == 1:
                    w_f0[idx_p, mask] = g_k
                if h_k in (1, 2) and fh <= 325.0:
                    w_low12[idx_p, mask] = np.maximum(w_low12[idx_p, mask], hw * g_k)

    raw_comb = w_comb @ p_eff    # [n_p, n_f]
    raw_f0 = w_f0 @ p_eff        # [n_p, n_f]
    raw_low12 = w_low12 @ p_eff  # [n_p, n_f] — requires genuine <= 325 Hz (h1 or h2) support!

    # Subharmonic octave disambiguation: if `m - 12` has genuine fundamental energy `>= 0.16 * raw_f0[m]`,
    # suppress the `+12` octave harmonic alias `m` so `C2` never jumps up to `C3` mid-sustain!
    adj_comb = raw_comb.copy()
    no_low12 = raw_low12 < 0.16 * (raw_comb + 1e-18)
    adj_comb[no_low12] *= 0.15
    for idx_p in range(12, n_p):
        has_sub = raw_f0[idx_p - 12, :] >= 0.16 * (raw_f0[idx_p, :] + 1e-18)
        adj_comb[idx_p, has_sub] *= 0.42
    # Conversely, for very low sub-bass candidates `MIDI 28..32` (`41..52 Hz`, exact kick-drum sub-boom band!),
    # require genuine harmonic overtone comb support (`2*f0 + 3*f0`) so a 42 Hz kick thump never masquerades as `E1(28)`!
    w_h23 = np.zeros((n_p, len(freqs)), dtype=np.float64)
    for idx_p in range(n_p):
        f0 = 440.0 * (2.0 ** (((m_min + idx_p) - 69.0) / 12.0))
        for hk, hw in ((2, 1.0), (3, 0.85)):
            fh = f0 * hk
            if fh < 0.47 * sr_low:
                sig_hz = max(df_hz * 0.95, 0.016 * fh)
                mask = np.abs(freqs - fh) <= 2.4 * sig_hz
                if np.any(mask):
                    gk = np.exp(-0.5 * ((freqs[mask] - fh) / sig_hz) ** 2)
                    w_h23[idx_p, mask] = np.maximum(w_h23[idx_p, mask], hw * (gk / (float(np.max(gk)) + 1e-15)))
    raw_h23 = w_h23 @ p_eff

    for idx_p in range(0, n_p - 12):
        thresh_f0 = np.where(w_ot_frame >= 0.55, 0.008, 0.035)
        missing_f0 = raw_f0[idx_p, :] < thresh_f0 * (raw_f0[idx_p + 12, :] + 1e-18)
        adj_comb[idx_p, missing_f0] *= 0.35
        if (m_min + idx_p) <= 32:
            kick_sub_only = raw_h23[idx_p, :] < 0.32 * (raw_f0[idx_p, :] + 1e-18)
            adj_comb[idx_p, kick_sub_only] *= 0.12

    # `frame_db` and `bass_only_db` already computed above for adaptive cross-stem gating

    # Map each frame to local key scale for gentle (+0.08) diatonic tie-breaking without blocking chromatics!
    bar_idx_by_f = np.zeros(n_f, dtype=int)
    for b_i, (bs, be) in enumerate(bar_windows_s):
        mask_b = (times >= bs) & (times < be)
        bar_idx_by_f[mask_b] = b_i

    # Build Viterbi emission matrix `emit[n_states, n_f]` (`state 0 = REST`, `1..n_p = MIDI 28..53`)
    n_states = n_p + 1
    emit = np.full((n_states, n_f), -6.0, dtype=np.float64)
    for fi in range(n_f):
        fdb = frame_db[fi]
        col = adj_comb[:, fi]
        mx = float(np.max(col))
        med = float(np.median(col)) + 1e-18
        tonal_ratio = mx / med if mx > 1e-18 else 0.0
        # Allow plucked bass quarter-notes to ring naturally down to -38.8 dB when tonal comb is clear
        min_db = -38.8 if (bass_only_db[fi] >= -40.0 and tonal_ratio >= 3.2) else (-36.8 if bass_only_db[fi] >= -38.0 else -34.8)
        if fdb < min_db or mx <= 1e-16 or tonal_ratio < 2.3:
            emit[0, fi] = 1.5
            continue
        emit[0, fi] = -1.15 - 0.12 * max(0.0, fdb - min_db)
        norm_col = np.log(np.maximum(1e-4, col / mx))  # [-9.2 .. 0.0]
        b_i = int(bar_idx_by_f[fi])
        if b_i < len(key_by_bar):
            diat = scale_pitch_classes(key_by_bar[b_i][0], key_by_bar[b_i][1])
            for idx_p in range(n_p):
                if ((m_min + idx_p) % 12) in diat:
                    norm_col[idx_p] += 0.05
        emit[1:, fi] = 0.55 * norm_col

    # Precompute transition matrix `trans[prev, nxt]`
    trans = np.zeros((n_states, n_states), dtype=np.float64)
    trans[0, 0] = 0.0
    trans[0, 1:] = -0.55
    trans[1:, 0] = -0.60
    for i in range(1, n_states):
        for j in range(1, n_states):
            d = abs(i - j)
            pc_d = min((i - j) % 12, (j - i) % 12)
            if d == 0:
                trans[i, j] = 0.0
            elif d <= 2:
                trans[i, j] = -0.58  # Smooth chromatic / scale step (`Eb->D->Db->C`, `C->B->A->Bb`)
            elif pc_d in (1, 2):
                trans[i, j] = -0.74  # Cross-stem low-brass <-> sub-bass chromatic handoff (`D2 <-> Db3`)
            elif d <= 5:
                trans[i, j] = -0.92
            elif d == 7 or pc_d == 5:
                trans[i, j] = -0.88  # V -> I fifth/fourth
            elif d == 12:
                trans[i, j] = -1.65  # Strong anti-octave-flip hysteresis on sustained notes!
            else:
                trans[i, j] = -1.35

    dp = np.zeros((n_states, n_f), dtype=np.float64)
    ptr = np.zeros((n_states, n_f), dtype=int)
    dp[:, 0] = emit[:, 0]
    db_jump = np.maximum(0.0, np.diff(frame_db, prepend=frame_db[0]))
    act_mask_b = frame_db >= -36.5
    comb_scale = float(np.percentile(adj_comb[:, act_mask_b], 94)) if int(np.sum(act_mask_b)) >= 4 else float(np.max(adj_comb))
    comb_log = np.log1p(1e6 * adj_comb / (comb_scale + 1e-18))
    comb_flux = np.max(np.maximum(0.0, np.diff(comb_log, axis=1, prepend=comb_log[:, :1])), axis=0)
    eye_mask = np.eye(n_states, dtype=bool)
    for fi in range(1, n_f):
        if db_jump[fi] >= 4.0:
            eff_trans = np.where(eye_mask, trans, trans * 0.45)
        elif db_jump[fi] < 1.5 and comb_flux[fi] < 1.1 and bass_only_db[fi] >= -30.5:
            # Flat dedicated-bass sustain with zero pitch/amplitude onset -> strong anti-wobble pitch lock!
            eff_trans = np.where(eye_mask, trans, trans * 1.65)
        else:
            eff_trans = trans
        scores = dp[:, fi - 1][:, None] + eff_trans
        best_prev = np.argmax(scores, axis=0)
        dp[:, fi] = scores[best_prev, np.arange(n_states)] + emit[:, fi]
        ptr[:, fi] = best_prev

    path = np.zeros(n_f, dtype=int)
    path[-1] = int(np.argmax(dp[:, -1]))
    for fi in range(n_f - 1, 0, -1):
        path[fi - 1] = ptr[path[fi], fi]

    # Despike 1-2 frame (`<= 30 ms`) glitches
    if n_f >= 5:
        path = median_filter(path, size=3)

    # Extract contiguous runs AND split same-pitch runs ONLY on deep physical re-tongue valleys (`>= 6.5 dB` dip + `>= 6.0 dB` jump),
    # NEVER on <= 3.5 dB kick/6Hz amplitude ripple!
    dt_f = float(times[1] - times[0]) if n_f > 1 else 0.015
    raw_segments: list[tuple[int, int, int]] = []
    fi = 0
    while fi < n_f:
        st_code = int(path[fi])
        if st_code == 0:
            fi += 1
            continue
        fj = fi + 1
        while fj < n_f and int(path[fj]) == st_code:
            fj += 1
        # Check for genuine detached re-articulations inside `[fi, fj)` (e.g. `Eb2 Eb2` staccato riff hits!)
        p_idx = st_code - 1
        p_db = 10.0 * np.log10(adj_comb[p_idx, fi:fj] + 1e-18)
        sub_start = 0
        seg_len = fj - fi
        if seg_len >= 14:
            barlines_s = np.asarray([bs for bs, _ in bar_windows_s], dtype=np.float64) if bar_windows_s else np.zeros(0)
            k = 5
            while k < seg_len - 5:
                pre_pk = float(np.max(p_db[max(sub_start, k - 16) : k]))
                post_pk = float(np.max(p_db[k + 1 : min(seg_len, k + 12)]))
                cur_val = float(p_db[k])
                tk = float(times[fi + k])
                near_barline = bool(len(barlines_s) and float(np.min(np.abs(barlines_s - tk))) <= 0.08)
                req_dip = 4.6 if near_barline else 6.8
                req_jump = 4.6 if near_barline else 6.2
                if (pre_pk - cur_val) >= req_dip and (post_pk - cur_val) >= req_jump and (k - sub_start) * dt_f >= 0.11:
                    raw_segments.append((fi + sub_start, fi + k, m_min + p_idx))
                    sub_start = k + 1
                    k += 5
                    continue
                k += 1
        raw_segments.append((fi + sub_start, fj, m_min + p_idx))
        fi = fj

    # Stitch tiny (< 65 ms) micro-dropouts between identical pitch classes AND prune dying fall/reverb glissando tails!
    stitched: list[tuple[int, int, int]] = []
    for f_a, f_b, m_val in raw_segments:
        seg_dur = (f_b - f_a) * dt_f
        if seg_dur < 0.075:
            continue
        seg_med_db = float(np.percentile(frame_db[f_a:f_b], 75))
        # Reject short (< 0.24 s) dying glissando/reverb decay tails after a louder note (>= +5.5 dB louder)
        # when energy is decaying without a fresh +2.8 dB attack — EXCEPT genuine unidirectional chromatic/scalar walkdowns!
        is_raw_step_walk = (
            bool(stitched)
            and (raw_segments.index((f_a, f_b, m_val)) + 1 < len(raw_segments) if (f_a, f_b, m_val) in raw_segments else False)
        )
        if is_raw_step_walk:
            r_i = raw_segments.index((f_a, f_b, m_val))
            n_fa, _, n_mv = raw_segments[r_i + 1]
            p_mv = stitched[-1][2]
            is_raw_step_walk = (
                ((f_a - stitched[-1][1]) * dt_f <= 0.14)
                and ((n_fa - f_b) * dt_f <= 0.14)
                and (1 <= abs(m_val - p_mv) <= 2)
                and (1 <= abs(n_mv - m_val) <= 2)
                and ((m_val - p_mv) * (n_mv - m_val) > 0)
            )
        if stitched and seg_dur < 0.24 and not is_raw_step_walk:
            pa_prev, pb_prev, _ = stitched[-1]
            prev_db = float(np.percentile(frame_db[pa_prev:pb_prev], 82))
            if (f_a - pb_prev) * dt_f <= 0.38 and (prev_db - seg_med_db) >= 5.5:
                pre_att_db = float(np.mean(frame_db[max(0, f_a - 2) : f_a + 1]))
                att_pk_db = float(np.max(frame_db[f_a : min(f_b, f_a + 4)]))
                if (att_pk_db - pre_att_db) < 2.8:
                    continue

        if stitched:
            pa, pb, pm = stitched[-1]
            gap_s = (f_a - pb) * dt_f
            if (pm % 12) == (m_val % 12) and gap_s <= 0.045:
                gap_min_db = float(np.min(frame_db[max(0, pb - 1) : min(n_f, f_a + 1)]))
                hold_med_db = float(np.median(frame_db[pa:pb]))
                if (hold_med_db - gap_min_db) < 6.2:
                    stitched[-1] = (pa, f_b, min(pm, m_val))
                    continue
        stitched.append((f_a, f_b, m_val))

    # Consolidate contiguous (`gap <= 0.055 s`) `< 0.185 s` octave-harmonic flips (`|dm| == 12`) and left-hand finger-lift
    # fret-release squeaks (`|dm| >= 5` semitones without a fresh `>= +3.6 dB` pluck attack), while preserving 100% of
    # stepwise/tertian (`1..4` st) fast riffs & chromatic triplets (`Eb2->D2->Db2->C2`, `Eb2->F2->Gb2`)!
    deglitched: list[tuple[int, int, int]] = []
    for f_a, f_b, m_val in stitched:
        sdur = (f_b - f_a) * dt_f
        if deglitched:
            pa, pb, pm = deglitched[-1]
            pdur = (pb - pa) * dt_f
            gap_s = (f_a - pb) * dt_f
            dm = abs(m_val - pm)
            pc_dm = min((m_val - pm) % 12, (pm - m_val) % 12)
            if gap_s <= 0.055 and (dm == 12 or (dm >= 10 and sdur < 0.130) or (dm >= 5 and pc_dm >= 3 and min(sdur, pdur) < 0.185)):
                pre_att = float(np.mean(frame_db[max(0, f_a - 2) : f_a + 1]))
                pk_att = float(np.max(frame_db[f_a : min(f_b, f_a + 4)]))
                has_fresh_pluck = (pk_att - pre_att) >= 3.6
                if dm == 12 and not has_fresh_pluck:
                    keep_m = pm if pdur >= sdur else m_val
                    deglitched[-1] = (pa, f_b, keep_m)
                    continue
                if sdur < 0.185 and pdur >= sdur and not has_fresh_pluck:
                    # Finger-lift release squeak at end of sustained note: extend sustained pitch if energy still strong, else drop squeak
                    cur_db = float(np.percentile(frame_db[f_a:f_b], 75))
                    prv_db = float(np.percentile(frame_db[pa:pb], 75))
                    if prv_db - cur_db <= 4.0:
                        deglitched[-1] = (pa, f_b, pm)
                    continue
                if pdur < 0.185 and sdur > pdur:
                    # Brief fret-clank harmonic on initial pluck attack before string settles onto fundamental `m_val`!
                    deglitched[-1] = (pa, f_b, m_val)
                    continue
        deglitched.append((f_a, f_b, m_val))
    stitched = deglitched

    # Absorb isolated single `< 0.175 s` pluck-attack / fret-buzz transition smears glued near (`<= 0.095 s`) a sustained
    # `>= 0.34 s` bass note — NEVER absorbing genuine contiguous scalar passing notes (`Eb2 -> F2 -> Gb2` in fast riffs)!
    cleaned_segs: list[tuple[int, int, int]] = []
    idx_s = 0
    while idx_s < len(stitched):
        fa, fb, mv = stitched[idx_s]
        sdur = (fb - fa) * dt_f
        has_contig_prev = (idx_s > 0) and ((fa - stitched[idx_s - 1][1]) * dt_f <= 0.045)
        has_contig_next = (idx_s + 1 < len(stitched)) and ((stitched[idx_s + 1][0] - fb) * dt_f <= 0.045)
        has_near_prev = (idx_s > 0) and ((fa - stitched[idx_s - 1][1]) * dt_f <= 0.14)
        has_near_next = (idx_s + 1 < len(stitched)) and ((stitched[idx_s + 1][0] - fb) * dt_f <= 0.14)
        is_unidir_walk = (
            has_near_prev
            and has_near_next
            and (1 <= abs(mv - stitched[idx_s - 1][2]) <= 2)
            and (1 <= abs(stitched[idx_s + 1][2] - mv) <= 2)
            and ((mv - stitched[idx_s - 1][2]) * (stitched[idx_s + 1][2] - mv) > 0)
        )
        is_scalar_passing = is_unidir_walk or (
            has_contig_prev
            and has_contig_next
            and (1 <= abs(mv - stitched[idx_s - 1][2]) <= 3)
            and (1 <= abs(stitched[idx_s + 1][2] - mv) <= 3)
        )
        prev_is_short = has_contig_prev and ((stitched[idx_s - 1][1] - stitched[idx_s - 1][0]) * dt_f < 0.22)
        next_is_short = has_contig_next and ((stitched[idx_s + 1][1] - stitched[idx_s + 1][0]) * dt_f < 0.22)
        if sdur < 0.175 and (not is_scalar_passing) and (not prev_is_short) and (not next_is_short):
            if idx_s + 1 < len(stitched):
                nfa, nfb, nmv = stitched[idx_s + 1]
                if (nfb - nfa) * dt_f >= 0.34 and (nfa - fb) * dt_f <= 0.095:
                    cur_db = float(np.percentile(frame_db[fa:fb], 75))
                    nxt_db = float(np.percentile(frame_db[nfa:nfb], 75))
                    if nxt_db - cur_db >= 4.2:
                        idx_s += 1
                        continue
                    stitched[idx_s + 1] = (fa, nfb, nmv)
                    idx_s += 1
                    continue
            if cleaned_segs:
                pfa, pfb, pmv = cleaned_segs[-1]
                if (pfb - pfa) * dt_f >= 0.34 and (fa - pfb) * dt_f <= 0.095:
                    prev_db = float(np.percentile(frame_db[pfa:pfb], 75))
                    cur_db = float(np.percentile(frame_db[fa:fb], 75))
                    if prev_db - cur_db >= 4.2:
                        idx_s += 1
                        continue
                    cleaned_segs[-1] = (pfa, fb, pmv)
                    idx_s += 1
                    continue
        cleaned_segs.append((fa, fb, mv))
        idx_s += 1

    notes_out: list[GateNote] = []
    for idx_seg, (f_a, f_b, m_val) in enumerate(cleaned_segs):
        # Compensate centered 92ms STFT window transition lag (-22 ms) on legato note-to-note pitch changes
        is_legato_change = (f_a > 0) and (int(path[max(0, f_a - 1)]) != 0)
        lag_comp_s = 0.022 if is_legato_change else 0.006
        t_a_raw = max(0.0, float(times[f_a]) - lag_comp_s)
        t_b_raw = min(dur_s, float(times[min(n_f - 1, f_b - 1)]) + 0.5 * dt_f - (0.016 if (f_b < n_f and int(path[f_b]) != 0) else 0.0))
        if t_b_raw - t_a_raw < 0.080:
            continue
        t_a = _snap_to_bar_lattice(t_a_raw, bar_windows_s, bar_regimes, allowed_divs=(12, 8, 16), max_snap_s=0.042)
        t_b = _snap_to_bar_lattice(t_b_raw, bar_windows_s, bar_regimes, allowed_divs=(12, 8, 16), max_snap_s=0.042)
        if t_b - t_a < 0.095:
            t_b = round(min(dur_s, max(t_b_raw, t_a + 0.11)), 4)

        if notes_out and t_a < notes_out[-1].end_s - 0.006:
            prev = notes_out[-1]
            if (prev.midi % 12) == (m_val % 12) and (t_a_raw - prev.end_s) <= 0.03:
                notes_out[-1] = GateNote(prev.start_s, max(prev.end_s, t_b), prev.midi, prev.velocity, "sustained")
                continue
            trimmed_end = round(t_a - 0.006, 4)
            if trimmed_end - prev.start_s >= 0.085:
                notes_out[-1] = GateNote(prev.start_s, trimmed_end, prev.midi, prev.velocity, prev.articulation)
            else:
                notes_out.pop()

        seg_db = float(np.percentile(frame_db[f_a:f_b], 80))
        vel = int(round(max(62, min(118, 82 + (seg_db + 26.0) * 2.1))))
        ndur = t_b - t_a
        # Fast eighth-note / eighth-triplet riff hits (< 0.225 s) are ALWAYS staccato/spiccato (`B2` riff gate!),
        # whereas >= 0.225 s quarter-triplets, quarters, half-notes, and pedals are sustained!
        art = "staccato" if ndur < 0.225 else "sustained"
        notes_out.append(GateNote(round(t_a, 4), round(t_b, 4), int(m_val), vel, art))

    # Final Musical Walking-Line Legato & Isolated Kick-Bleed Filter:
    # 1) Drop isolated `< 0.155 s` single blips surrounded by `>= 0.16 s` silence on BOTH sides when quieter than local median
    #    (eliminates stray kick-drum thumps during half-note vocal verses while keeping 100% of contiguous triplet riffs!).
    # 2) In a genuine quarter-note walking line (`0.33 s <= next.start_s - cur.start_s <= 0.49 s`, `cur.dur >= 0.18 s`,
    #    stepwise/chordal move), extend `cur.end_s` smoothly to `next.start_s - 0.014 s` so plucked string decay tails
    #    don't choke arco contrabass / tuba halfway through each walking quarter beat!
    if notes_out:
        filtered_ns: list[GateNote] = []
        for idx_n, cur_n in enumerate(notes_out):
            loc_vels = [n.velocity for n in notes_out if abs(n.start_s - cur_n.start_s) <= 8.0]
            med_vel = float(np.median(loc_vels)) if loc_vels else float(cur_n.velocity)
            gap_prev = (cur_n.start_s - notes_out[idx_n - 1].end_s) if idx_n > 0 else 1.0
            gap_next = (notes_out[idx_n + 1].start_s - cur_n.end_s) if idx_n + 1 < len(notes_out) else 1.0
            nxt_start = notes_out[idx_n + 1].start_s if idx_n + 1 < len(notes_out) else (cur_n.end_s + 1.0)
            in_fast_riff = (
                (idx_n > 0 and notes_out[idx_n - 1].duration_s < 0.235 and gap_prev <= 0.085)
                or (idx_n + 1 < len(notes_out) and notes_out[idx_n + 1].duration_s < 0.235 and gap_next <= 0.085)
            )
            def _signed_pc_step(m_a: int, m_b: int) -> int:
                return ((m_b - m_a + 6) % 12) - 6

            step_prev = _signed_pc_step(notes_out[idx_n - 1].midi, cur_n.midi) if idx_n > 0 else 0
            step_next = _signed_pc_step(cur_n.midi, notes_out[idx_n + 1].midi) if idx_n + 1 < len(notes_out) else 0
            in_step_walk = (
                idx_n > 0
                and idx_n + 1 < len(notes_out)
                and gap_prev <= 0.155
                and gap_next <= 0.155
                and 1 <= abs(step_prev) <= 2
                and 1 <= abs(step_next) <= 2
                and (step_prev * step_next > 0)
            )
            prev_ioi = (cur_n.start_s - notes_out[idx_n - 1].start_s) if idx_n > 0 else 0.0
            if in_step_walk and cur_n.duration_s < 0.215 and prev_ioi >= 0.165 and (nxt_start - cur_n.start_s) >= 0.225:
                hold_e = round(min(nxt_start - 0.012, cur_n.start_s + 0.238), 4)
                cur_n = GateNote(cur_n.start_s, hold_e, cur_n.midi, cur_n.velocity, "sustained")
            elif cur_n.duration_s < 0.168 and (not in_fast_riff) and (not in_step_walk):
                if cur_n.velocity < med_vel - 1 or min(gap_prev, gap_next) < 0.055:
                    continue
                if (nxt_start - cur_n.start_s) >= 0.235:
                    hold_e = round(min(nxt_start - 0.014, cur_n.start_s + 0.245), 4)
                    cur_n = GateNote(cur_n.start_s, hold_e, cur_n.midi, cur_n.velocity, "sustained")
                else:
                    continue
            filtered_ns.append(cur_n)

        walk_ns: list[GateNote] = []
        for idx_n, cur_n in enumerate(filtered_ns):
            if walk_ns and walk_ns[-1].midi == cur_n.midi and (cur_n.start_s - walk_ns[-1].end_s) <= 0.085:
                mid_gap_t = 0.5 * (walk_ns[-1].end_s + cur_n.start_s)
                f_mid = int(np.clip(np.searchsorted(times, mid_gap_t), 0, n_f - 1))
                if frame_db[f_mid] >= -36.5:
                    prv_w = walk_ns[-1]
                    walk_ns[-1] = GateNote(prv_w.start_s, cur_n.end_s, prv_w.midi, max(prv_w.velocity, cur_n.velocity), "sustained")
                    cur_n = walk_ns[-1]
                    if idx_n + 1 < len(filtered_ns):
                        nxt_n = filtered_ns[idx_n + 1]
                        ioi = nxt_n.start_s - cur_n.start_s
                        if 0.34 <= ioi <= 0.49 and (nxt_n.start_s - cur_n.end_s) <= 0.24:
                            ext_end = round(min(nxt_n.start_s - 0.014, cur_n.start_s + 0.42), 4)
                            if ext_end > cur_n.end_s:
                                walk_ns[-1] = GateNote(cur_n.start_s, ext_end, cur_n.midi, cur_n.velocity, "sustained")
                    continue
            if idx_n + 1 < len(filtered_ns):
                nxt_n = filtered_ns[idx_n + 1]
                ioi = nxt_n.start_s - cur_n.start_s
                if 0.34 <= ioi <= 0.49 and cur_n.duration_s >= 0.18 and (nxt_n.start_s - cur_n.end_s) <= 0.24:
                    ext_end = round(min(nxt_n.start_s - 0.014, cur_n.start_s + 0.42), 4)
                    if ext_end > cur_n.end_s:
                        cur_n = GateNote(cur_n.start_s, ext_end, cur_n.midi, cur_n.velocity, "sustained")
            walk_ns.append(cur_n)
        notes_out = walk_ns

    return notes_out


def _solve_dual_timbre_harmonic_activations(
    s_log: np.ndarray,
    m_lo_grid: float,
    device_name: str,
    *,
    pow_to_td: float = 1.0,
    p_min: int = 44,
    p_max: int = 88,
    n_iters: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve `sqrt(s_log) ≈ W_open @ H_open_mag + W_mute @ H_mute_mag` (`[n_bins, n_frames]`) via KL-NMF + sparsity.

    Uses Apple Silicon PyTorch MPS GPU (`torch.device('mps')`) when available, with exact NumPy fallback.
    Returns calibrated power-scale `(H_open [P, T], H_mute [P, T], W_open [B, P], W_mute [B, P])` for `p in p_min..p_max`.
    """
    n_bins, n_f = s_log.shape
    n_p = p_max - p_min + 1
    m_grid = m_lo_grid + np.arange(n_bins, dtype=np.float64) / 3.0
    fc_grid = 440.0 * (2.0 ** ((m_grid - 69.0) / 12.0))

    w_open = np.zeros((n_bins, n_p), dtype=np.float32)
    w_mute = np.zeros((n_bins, n_p), dtype=np.float32)

    open_harms = ((1, 1.00), (2, 0.68), (3, 0.46), (4, 0.30), (5, 0.20), (6, 0.13), (7, 0.09), (8, 0.06))
    for idx_p in range(n_p):
        m_val = float(p_min + idx_p)
        f0 = 440.0 * (2.0 ** ((m_val - 69.0) / 12.0))
        # Open horn / trombone / string / woodwind decaying harmonic template
        for h_k, hw in open_harms:
            b_c = (m_val + 12.0 * math.log2(h_k) - m_lo_grid) * 3.0
            bi0 = max(0, int(math.floor(b_c - 2.2)))
            bi1 = min(n_bins, int(math.ceil(b_c + 2.2)) + 1)
            for bi in range(bi0, bi1):
                g_val = math.exp(-0.5 * ((bi - b_c) / 0.82) ** 2)
                w_open[bi, idx_p] = max(w_open[bi, idx_p], float(hw * g_val))

        # Plunger / Cup-Muted Trumpet Formant Template (`MIDI 58..85`):
        # Physically models suppressed f0 (`0.18`) + strong `900..1750 Hz` vocal-tract formant (`2*f0, 3*f0` +6..+8.5 dB!)
        if 58 <= int(m_val) <= 85:
            for h_k in range(1, 9):
                fh = f0 * h_k
                b_c = (m_val + 12.0 * math.log2(h_k) - m_lo_grid) * 3.0
                if b_c >= n_bins + 1:
                    break
                if h_k == 1:
                    hw_m = 0.18
                else:
                    # Log-frequency formant centered at 1220 Hz (bandwidth ~0.55 octaves)
                    oct_dist = math.log2(max(120.0, fh) / 1220.0)
                    formant = math.exp(-0.5 * (oct_dist / 0.58) ** 2)
                    hw_m = 0.14 * (h_k ** -0.85) + 0.96 * formant
                bi0 = max(0, int(math.floor(b_c - 2.2)))
                bi1 = min(n_bins, int(math.ceil(b_c + 2.2)) + 1)
                for bi in range(bi0, bi1):
                    g_val = math.exp(-0.5 * ((bi - b_c) / 0.85) ** 2)
                    w_mute[bi, idx_p] = max(w_mute[bi, idx_p], float(hw_m * g_val))

    # L1-normalize columns so activation magnitudes directly represent total spectral power of each note atom!
    w_open /= np.sum(w_open, axis=0, keepdims=True) + 1e-12
    mute_sums = np.sum(w_mute, axis=0, keepdims=True)
    valid_mute = (mute_sums > 1e-8).reshape(-1)
    w_mute[:, valid_mute] /= mute_sums[:, valid_mute]

    w_all = np.concatenate([w_open, w_mute], axis=1).astype(np.float32)  # [B, 2*P]
    # Pitch-increasing sparsity penalty: slightly penalizes higher overtone pitches (`+12/+19` st) so 1 fundamental atom
    # (open or muted) strictly wins over `f0 + 2*f0 + 3*f0` multi-atom splitting!
    p_idx_vec = np.arange(n_p, dtype=np.float32) / float(max(1, n_p - 1))
    l1_pen = np.concatenate([0.018 + 0.030 * p_idx_vec, 0.020 + 0.026 * p_idx_vec]).astype(np.float32)[:, None]
    # Zero out invalid mute columns outside [58..85]
    inv_mute_mask = np.concatenate([np.ones(n_p, dtype=np.float32), valid_mute.astype(np.float32)])[:, None]

    # Use compressed amplitude `sqrt(power)` (magnitude domain) for KL-NMF so loud fundamentals don't drown inner 3rds/7ths!
    # Normalize against a fixed physical -22.0 dBFS reference (via `pow_to_td`) so activations are 100% invariant to clip duration!
    y_mag = np.sqrt(np.maximum(0.0, s_log)).astype(np.float32)
    phys_scale = math.sqrt((10.0 ** (-22.0 / 10.0)) / max(1e-18, float(pow_to_td)))
    scale_y = float(max(phys_scale, 1e-7))
    y_norm = y_mag / scale_y

    if torch is not None and device_name in ("mps", "cpu"):
        dev = torch.device(device_name)
        yt = torch.from_numpy(y_norm).to(dev)
        wt = torch.from_numpy(w_all).to(dev)
        wt_t = wt.t().contiguous()
        w_col_sum = torch.sum(wt, dim=0, keepdim=True).t() + torch.from_numpy(l1_pen).to(dev)
        mask_t = torch.from_numpy(inv_mute_mask).to(dev)

        ht = torch.clamp(torch.matmul(wt_t, yt), min=1e-5) * mask_t
        eps = 1e-7
        for it in range(n_iters):
            recon = torch.matmul(wt, ht) + eps
            ratio = yt / recon
            num = torch.matmul(wt_t, ratio)
            ht = ht * (num / (w_col_sum + eps)) * mask_t
            if (it + 1) % 6 == 0 and n_f >= 5:
                ht_pad = torch.nn.functional.pad(ht.unsqueeze(0), (1, 1), mode="replicate").squeeze(0)
                ht = (0.14 * ht_pad[:, :-2] + 0.72 * ht_pad[:, 1:-1] + 0.14 * ht_pad[:, 2:]) * mask_t

        h_np = (ht.detach().cpu().numpy() * scale_y) ** 2  # convert back to calibrated power scale
    else:
        w_t = w_all.T
        w_col_sum_np = (np.sum(w_all, axis=0)[:, None] + l1_pen).astype(np.float32)
        h_cur = (np.maximum(1e-5, w_t @ y_norm) * inv_mute_mask).astype(np.float32)
        eps_np = np.float32(1e-7)
        for it in range(n_iters):
            recon = (w_all @ h_cur) + eps_np
            h_cur = h_cur * ((w_t @ (y_norm / recon)) / (w_col_sum_np + eps_np)) * inv_mute_mask
            if (it + 1) % 6 == 0 and n_f >= 5:
                h_pad = np.pad(h_cur, ((0, 0), (1, 1)), mode="edge")
                h_cur = (np.float32(0.14) * h_pad[:, :-2] + np.float32(0.72) * h_pad[:, 1:-1] + np.float32(0.14) * h_pad[:, 2:]) * inv_mute_mask
        h_np = (h_cur.astype(np.float64) * scale_y) ** 2

    h_open = h_np[:n_p, :].astype(np.float64)
    h_mute = h_np[n_p:, :].astype(np.float64)

    # Physical fundamental verification gate in consistent power units (`(w_mute[b0, p] * sqrt(h_mute))^2`):
    # zeroes out any `h_mute[p, t]` whose true `f0` bin in `s_log` lacks even 5% of expected muted-f0 power
    # (prevents high woodwinds at `2*f0` from masquerading as a muted trumpet an octave below while preserving +15 dB plunger mutes!)
    for idx_p in range(n_p):
        if not valid_mute[idx_p]:
            continue
        b0 = int(round((float(p_min + idx_p) - m_lo_grid) * 3.0))
        lo_b = max(0, b0 - 1)
        hi_b = min(n_bins, b0 + 2)
        w0_sq = max(1e-5, float(np.max(w_mute[lo_b:hi_b, idx_p])) ** 2)
        f0_pow = np.max(s_log[lo_b:hi_b, :], axis=0)
        no_f0 = f0_pow < (0.05 * w0_sq) * (h_mute[idx_p, :] + 1e-18)
        h_mute[idx_p, no_f0] = 0.0

    return h_open, h_mute, w_open.astype(np.float64), w_mute.astype(np.float64)


def decompose_polyphonic_voice_streams(
    stems_mono: dict[str, np.ndarray],
    sr: int,
    *,
    bar_windows_s: tuple[tuple[float, float], ...],
    bar_regimes: tuple[AcousticRegime, ...],
    key_by_bar: list[tuple[int, str]],
    chord_pcs_by_bar: list[set[int]] | None = None,
    vocal_active_by_bar: list[bool] | None = None,
    prefer_mps: bool = True,
) -> VoiceStreamDecomposition:
    """Decompose polyphonic accompaniment stems into 4 clean, multi-timescale orchestral voice streams (`V1..V4`)."""
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got sr={sr}")
    if "other" not in stems_mono:
        raise ValueError("stems_mono must contain 'other'")
    oth_raw = np.asarray(stems_mono["other"], dtype=np.float64)
    if oth_raw.ndim != 1 or not np.all(np.isfinite(oth_raw)):
        raise ValueError("Stem 'other' must be a 1-D finite float array (NaN/Inf rejected fail-closed)")
    bas_raw = np.asarray(stems_mono["bass"], dtype=np.float64) if "bass" in stems_mono else np.zeros_like(oth_raw)
    if bas_raw.ndim != 1 or not np.all(np.isfinite(bas_raw)):
        raise ValueError("Stem 'bass' must be a 1-D finite float array (NaN/Inf rejected fail-closed)")

    n_samples = min(len(oth_raw), len(bas_raw)) if "bass" in stems_mono else len(oth_raw)

    def _align_opt_stem(key_s: str) -> np.ndarray:
        if key_s not in stems_mono:
            return np.zeros(n_samples, dtype=np.float64)
        arr = np.asarray(stems_mono[key_s], dtype=np.float64)
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise ValueError(f"Stem '{key_s}' must be a 1-D finite float array (NaN/Inf rejected fail-closed)")
        if len(arr) >= n_samples:
            return arr[:n_samples]
        out_s = np.zeros(n_samples, dtype=np.float64)
        out_s[: len(arr)] = arr
        return out_s

    oth = oth_raw[:n_samples]
    bas = bas_raw[:n_samples]
    drm = _align_opt_stem("drums")
    voc = _align_opt_stem("vocals")
    pno = _align_opt_stem("piano")
    gtr = _align_opt_stem("guitar")

    dur_s = n_samples / float(sr)
    device_name = _select_torch_device(prefer_mps=prefer_mps if torch is not None else False)
    if not prefer_mps:
        device_name = "numpy_cpu"
    if n_samples < int(0.20 * sr):
        return VoiceStreamDecomposition((), (), (), (), device_name, 0.0)

    # -------------------------------------------------------------------------
    # STREAM V1: DUAL-STEM (`bass + lowpass_560Hz(other)`) MONOPHONIC VITERBI
    # -------------------------------------------------------------------------
    harm_mix = oth + pno + gtr
    bass_notes = _extract_v1_bass_stream(
        bas,
        harm_mix,
        drm,
        sr,
        bar_windows_s,
        bar_regimes,
        key_by_bar,
    )

    # -------------------------------------------------------------------------
    # FRONT-END FOR V2..V4: 12ms HOP, SHARP 68ms WINDOW + DRUM/VOCAL BLEED REMOVAL
    # -------------------------------------------------------------------------
    hop = max(64, int(round(0.012 * sr)))
    dt = hop / float(sr)
    nperseg = min(n_samples, max(1024, int(round(0.068 * sr))))
    nfft = max(4096, 1 << (nperseg - 1).bit_length())

    freqs, times, z_h = stft(harm_mix, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)
    _, _, z_d = stft(drm, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)
    _, _, z_v = stft(voc, fs=sr, nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft)

    p_h = np.abs(z_h) ** 2
    p_d = np.abs(z_d) ** 2
    p_v = np.abs(z_v) ** 2
    n_f = p_h.shape[1]

    # 1) Window-invariant Cross-stem Drum-Bleed Spectral Subtraction calibrated on true pitched-tacet frames
    h_td_db = np.array([_local_window_rms_db(harm_mix, sr, float(tv), half_win_s=0.040) for tv in times])
    d_td_db = np.array([_local_window_rms_db(drm, sr, float(tv), half_win_s=0.040) for tv in times])
    solo_drm = (d_td_db >= -33.0) & (h_td_db <= -44.0)
    if int(np.sum(solo_drm)) >= 5:
        alpha_d = np.clip(np.median(p_h[:, solo_drm] / (p_d[:, solo_drm] + 1e-16), axis=1), 0.0, 0.30)
    else:
        alpha_d = np.where(freqs < 2000.0, 0.02, 0.06)
    p_clean = np.maximum(0.0, p_h - 1.30 * alpha_d[:, None] * p_d)

    # 2) Project onto sharp 3-bin/semitone log-frequency grid `MIDI 36.0 .. 102.0` (199 bins)
    m_lo_grid = 36.0
    n_bins = 199
    m_grid = m_lo_grid + np.arange(n_bins, dtype=np.float64) / 3.0
    fc_grid = 440.0 * (2.0 ** ((m_grid - 69.0) / 12.0))

    w_log = np.zeros((n_bins, len(freqs)), dtype=np.float64)
    for b_i, fc in enumerate(fc_grid):
        if fc >= 0.46 * sr:
            continue
        sig = max(4.8, 0.0105 * fc)
        mask = np.abs(freqs - fc) <= 2.8 * sig
        if np.any(mask):
            g_k = np.exp(-0.5 * ((freqs[mask] - fc) / sig) ** 2)
            w_log[b_i, mask] = g_k / (float(np.sum(g_k)) + 1e-15)

    s_log = w_log @ p_clean  # [199, n_f]
    s_voc_log = w_log @ p_v  # [199, n_f]

    # 3) Surgical Cross-Stem Vocal Harmonic-Comb Subtraction in 3-bin/semitone Log-F Domain
    # (Immune to FFT zero-padding main-lobe width; strips narrow vocal harmonics + vibrato sidebands while sparing chords!)
    if float(np.max(s_voc_log)) > 1e-12:
        for fi in range(n_f):
            sv_col = s_voc_log[:, fi]
            sv_max = float(np.max(sv_col))
            if sv_max < 1e-11:
                continue
            loc_med = median_filter(sv_col, size=17) + 1e-18
            pk_mask = (sv_col >= 2.4 * loc_med) & (sv_col >= 0.006 * sv_max)
            if int(np.sum(pk_mask)) < 2:
                continue
            sh_col = s_log[:, fi]
            pk_wide = maximum_filter1d(pk_mask.astype(np.float64), size=7)
            non_voc_mask = pk_wide < 0.5
            non_voc_pow = float(np.sum(sh_col[non_voc_mask]))
            voc_pow = float(np.sum(sv_col))
            # Allow up to 0.42 power coupling (-3.8 dB) on vocal-dominated frames, capped at 0.24 during loud full-band tutti
            max_beta = 0.24 if non_voc_pow > 0.85 * voc_pow else 0.42
            ratios = sh_col[pk_mask] / (sv_col[pk_mask] + 1e-16)
            beta_v = float(np.clip(np.percentile(ratios, 55), 0.0, max_beta))
            if beta_v <= 1e-4:
                continue
            s_log[:, fi] = np.maximum(0.0, sh_col - 1.28 * beta_v * sv_col * pk_wide)

    # Calibrate power-to-dBFS factor from original `p_h` vs time-domain `harm_mix`
    td_rms2 = float(np.mean(harm_mix ** 2)) + 1e-18
    stft_rms2 = float(np.mean(np.sum(w_log @ p_h, axis=0))) + 1e-18
    pow_to_td = td_rms2 / stft_rms2
    frame_clean_db = 10.0 * np.log10(np.sum(s_log, axis=0) * pow_to_td + 1e-18)

    # Subtract non-octave odd overtones (`k = 3, 5, 6, 7`, especially the 3rd/6th harmonic `R + 7` = Perfect 5th!)
    # of both `bn.midi` AND its low-trombone octave `bn.midi + 12` so `3 * C3 = G4` and `3 * A2 = E4` NEVER poison
    # diminished-5th (`b5`: `Gb4` in `Cø7`, `Eb4/5` in `Aø7`, `F4` in `B°7`) chords, while keeping octaves (`k=2,4`) gentle!
    s_upper_in = s_log.copy()
    bass_harm_offs = tuple((k_h, int(round(36.0 * math.log2(k_h)))) for k_h in range(2, 8))
    for bn in bass_notes:
        f0 = max(0, int(np.searchsorted(times, bn.start_s - 0.015)))
        f1 = min(n_f, int(np.searchsorted(times, bn.end_s + 0.025)))
        for m_src, oct_scale in ((bn.midi, 1.0), (bn.midi + 12, 0.85)):
            if m_src > 55:
                continue
            b0 = int(round((float(m_src) - m_lo_grid) * 3.0))
            for fi in range(f0, f1):
                if 0 <= b0 < n_bins:
                    pf0 = float(np.max(s_log[max(0, b0 - 1) : min(n_bins, b0 + 2), fi]))
                else:
                    pf0 = float(np.max(s_log[:6, fi])) * 0.55
                for k_h, d_b in bass_harm_offs:
                    bh = b0 + d_b
                    if 0 <= bh < n_bins:
                        if k_h in (2, 4):
                            # Conservative on exact octaves so true upper-octave chord tones above bass roots survive!
                            cap_b = pf0 * oct_scale * (0.55 * (float(k_h) ** -1.75))
                        else:
                            # Strong cancellation of non-octave odd harmonics (k=3,5,6,7 -> P5 / M3 overtone bleed!)
                            cap_b = pf0 * oct_scale * (1.35 * (float(k_h) ** -1.05))
                        for off, wt_b in ((-1, 0.65), (0, 1.0), (1, 0.65)):
                            if 0 <= bh + off < n_bins:
                                s_upper_in[bh + off, fi] = max(0.0, s_upper_in[bh + off, fi] - wt_b * cap_b)

    # -------------------------------------------------------------------------
    # PYTORCH MPS DUAL-TIMBRE HARMONIC-COMB ACTIVATION SOLVER (`MIDI 44..88`)
    # -------------------------------------------------------------------------
    p_min, p_max = 44, 88
    h_open, h_mute, w_open, w_mute = _solve_dual_timbre_harmonic_activations(
        s_upper_in,
        m_lo_grid,
        device_name,
        pow_to_td=pow_to_td,
        p_min=p_min,
        p_max=p_max,
    )
    # Lateral ±1-semitone Hann-skirt side-lobe inhibition: if `p` is strictly weaker than `p-1` or `p+1` AND `s_upper_in`
    # does NOT have a local spectral peak near `f0(p)`, suppress the main-lobe shoulder leakage `p`!
    for idx_p in range(n_p := h_open.shape[0]):
        b0 = int(round((float(p_min + idx_p) - m_lo_grid) * 3.0))
        if 2 <= b0 < n_bins - 2:
            c_pow = np.max(s_upper_in[b0 - 1 : b0 + 2, :], axis=0)
            l_pow = s_upper_in[max(0, b0 - 3), :]
            r_pow = s_upper_in[min(n_bins - 1, b0 + 3), :]
            not_local_peak = (c_pow < l_pow * 1.05) | (c_pow < r_pow * 1.05)
            neighbor_dom = np.zeros(n_f, dtype=bool)
            if idx_p > 0:
                neighbor_dom |= (h_open[idx_p - 1, :] + h_mute[idx_p - 1, :]) > 1.25 * (h_open[idx_p, :] + h_mute[idx_p, :])
            if idx_p + 1 < n_p:
                neighbor_dom |= (h_open[idx_p + 1, :] + h_mute[idx_p + 1, :]) > 1.25 * (h_open[idx_p, :] + h_mute[idx_p, :])
            skirt_mask = not_local_peak & neighbor_dom
            h_open[idx_p, skirt_mask] = 0.0
            h_mute[idx_p, skirt_mask] = 0.0

    h_tot = h_open + h_mute  # [45, n_f]
    h_db = 10.0 * np.log10(h_tot * pow_to_td + 1e-18)
    frame_top_h_db = np.max(h_db, axis=0)

    # -------------------------------------------------------------------------
    # PER-PITCH MULTI-TIMESCALE RIDGE EXTRACTION (`V2_INNER_CHOIR` vs `V3_MOVING_LEAD`)
    # -------------------------------------------------------------------------
    # Extract every active pitch segment `(start_s, end_s, midi, mean_db, mute_share)` INDEPENDENTLY per row `p`!
    # Smooth with a 5-frame (~60 ms) filter so 20-35 ms brass ensemble beating notches never chop 0.80s/1.60s holds!
    raw_pitch_events: list[tuple[float, float, int, float, float, int, int]] = []
    for idx_p in range(n_p):
        m_val = p_min + idx_p
        row_med = median_filter(h_db[idx_p, :], size=3) if n_f >= 3 else h_db[idx_p, :]
        row_db = uniform_filter1d(row_med, size=5) if n_f >= 5 else row_med
        # Active when pitch power >= -39.5 dBFS AND within 15.0 dB of the frame's strongest active voice
        active = (row_db >= -39.5) & (row_db >= frame_top_h_db - 15.0) & (frame_clean_db >= -40.5)
        if not np.any(active):
            continue

        fi = 0
        while fi < n_f:
            if not active[fi]:
                fi += 1
                continue
            fj = fi + 1
            run_peak = float(row_db[fi])
            gap_cnt = 0
            while fj < n_f:
                val = float(row_db[fj])
                if active[fj] and val >= run_peak - 9.5:
                    run_peak = max(run_peak, val)
                    gap_cnt = 0
                    fj += 1
                elif gap_cnt < 6 and val >= -41.5 and frame_clean_db[fj] >= -38.5:
                    # Bridge <= 72 ms ensemble beating dips when overall accompaniment has NOT entered a rest!
                    gap_cnt += 1
                    fj += 1
                else:
                    break
            fj_eff = fj - gap_cnt
            if (fj_eff - fi) * dt >= 0.085:
                # Split internal re-tongued repeated quarters ONLY on deep >= 7.2 dB valley + >= 6.5 dB re-attack
                sub_s = fi
                if (fj_eff - fi) >= 18:
                    k = fi + 6
                    while k < fj_eff - 6:
                        pre_pk = float(np.max(row_db[max(sub_s, k - 8) : k - 1]))
                        post_pk = float(np.max(row_db[k + 2 : min(fj_eff, k + 9)]))
                        valley_min = float(np.mean(row_db[k - 1 : k + 2]))
                        if (pre_pk - valley_min) >= 7.2 and (post_pk - valley_min) >= 6.5 and (k - sub_s) * dt >= 0.16:
                            e_open = float(np.sum(h_open[idx_p, sub_s:k]))
                            e_mute = float(np.sum(h_mute[idx_p, sub_s:k]))
                            m_share = e_mute / (e_open + e_mute + 1e-18)
                            raw_pitch_events.append((
                                max(0.0, float(times[sub_s]) - 0.5 * dt),
                                min(dur_s, float(times[k - 1]) + 0.5 * dt),
                                m_val,
                                float(np.percentile(row_db[sub_s:k], 80)),
                                m_share,
                                sub_s,
                                k,
                            ))
                            sub_s = k + 1
                            k += 6
                            continue
                        k += 1
                if (fj_eff - sub_s) * dt >= 0.085:
                    e_open = float(np.sum(h_open[idx_p, sub_s:fj_eff]))
                    e_mute = float(np.sum(h_mute[idx_p, sub_s:fj_eff]))
                    m_share = e_mute / (e_open + e_mute + 1e-18)
                    raw_pitch_events.append((
                        max(0.0, float(times[sub_s]) - 0.5 * dt),
                        min(dur_s, float(times[fj_eff - 1]) + 0.5 * dt),
                        m_val,
                        float(np.percentile(row_db[sub_s:fj_eff], 80)),
                        m_share,
                        sub_s,
                        fj_eff,
                    ))
            fi = max(fi + 1, fj_eff)

    # Pre-stitch same-pitch `raw_pitch_events` separated by <= 155 ms unless overall `frame_clean_db` dropped into a rest!
    by_pitch_raw: dict[int, list[tuple[float, float, int, float, float, int, int]]] = {}
    for ev_r in sorted(raw_pitch_events, key=lambda x: (x[2], x[0])):
        by_pitch_raw.setdefault(ev_r[2], []).append(ev_r)
    merged_pitch_events: list[tuple[float, float, int, float, float, int, int]] = []
    for m_k, ev_list in by_pitch_raw.items():
        cur_ev = ev_list[0]
        for nxt_ev in ev_list[1:]:
            gap_t = nxt_ev[0] - cur_ev[1]
            same_bar_hold = any(bs_w - 0.05 <= cur_ev[0] and nxt_ev[1] <= be_w + 0.05 for bs_w, be_w in bar_windows_s)
            max_bridge_s = 0.34 if same_bar_hold else 0.155
            if gap_t <= max_bridge_s:
                g_f0 = max(0, cur_ev[6] - 1)
                g_f1 = min(n_f, nxt_ev[5] + 1)
                gap_clean_min = float(np.min(frame_clean_db[g_f0:g_f1])) if g_f1 > g_f0 else -60.0
                row_gap_min = float(np.min(h_db[m_k - p_min, g_f0:g_f1])) if g_f1 > g_f0 else -60.0
                ref_clean = max(cur_ev[3], nxt_ev[3])
                can_bridge = (gap_t <= 0.155 and gap_clean_min >= -36.5 and (ref_clean - gap_clean_min) < 8.2) or (
                    same_bar_hold and gap_clean_min >= -31.0 and row_gap_min >= -37.5
                )
                if can_bridge:
                    cur_ev = (
                        cur_ev[0],
                        nxt_ev[1],
                        m_k,
                        max(cur_ev[3], nxt_ev[3]),
                        0.5 * (cur_ev[4] + nxt_ev[4]),
                        cur_ev[5],
                        nxt_ev[6],
                    )
                    continue
            merged_pitch_events.append(cur_ev)
            cur_ev = nxt_ev
        merged_pitch_events.append(cur_ev)
    raw_pitch_events = merged_pitch_events

    # Separate into `V2_INNER_CHOIR` (sustained/chordal polyphony, up to 4 simultaneous voices)
    # and `V3_MOVING_LEAD` (melodic foreground calls, triplets, riffs, falls)!
    choir_cands: list[GateNote] = []
    # Sort sustained candidates (`dur >= 0.33 s` OR simultaneous >=2-voice vertical chord block `dur >= 0.17 s`) by strength
    raw_pitch_events.sort(key=lambda x: (-x[3], x[0]))

    accepted_choir_spans: list[tuple[float, float, int, float]] = []
    for s0, e0, m_val, db_val, m_share, f_a, f_b in raw_pitch_events:
        if not (46 <= m_val <= 78):
            continue
        raw_dur = e0 - s0
        # Count concurrent distinct pitch activations overlapping `[s0, e0]`
        concurrent = sum(
            1
            for os0, oe0, om, odb, _, _, _ in raw_pitch_events
            if om != m_val and min(e0, oe0) - max(s0, os0) >= 0.12 and odb >= db_val - 9.5
        )
        is_sustained_hold = raw_dur >= 0.34
        # Allow loud cuivré/formant-rich brass chord hits (`0.16..0.34 s`, e.g. quarter punches & Beat-1 stingers!)
        # without banning high `m_share` (`H_mute`), which is naturally high on bright `ff` brass chords!
        is_chord_hit = (raw_dur >= 0.16) and (concurrent >= 1)
        if not (is_sustained_hold or is_chord_hit):
            continue

        sa = _snap_to_bar_lattice(s0, bar_windows_s, bar_regimes, allowed_divs=(12, 16), max_snap_s=0.036)
        se = _snap_to_bar_lattice(e0, bar_windows_s, bar_regimes, allowed_divs=(12, 16), max_snap_s=0.036)
        if se - sa < 0.16:
            se = round(min(dur_s, max(e0, sa + 0.17)), 4)

        # Enforce max 4 simultaneous choir voices AND forbid simultaneous minor-2nd (`b2`) steric clashes inside `V2`!
        # Check overlap strictly on the core 70% interior of each note so adjacent beat-to-beat chord changes (`F4 -> E4`) never veto each other!
        core_a = sa + 0.16 * (se - sa)
        core_b = se - 0.16 * (se - sa)
        mid_t = 0.5 * (sa + se)
        overlapping = [
            (ca, cb, cm, cdb)
            for ca, cb, cm, cdb in accepted_choir_spans
            if min(core_b, cb - 0.16 * (cb - ca)) > max(core_a, ca + 0.16 * (cb - ca))
        ]
        active_at_mid = [cm for ca, cb, cm, _ in overlapping if ca <= mid_t < cb]
        if len(active_at_mid) >= 4:
            continue
        has_clash = False
        for ca, cb, cm, _ in overlapping:
            pc_dist = min((m_val - cm) % 12, (cm - m_val) % 12)
            if cm == m_val or pc_dist == 1:
                has_clash = True
                break
        if has_clash:
            continue

        vel_c = int(round(max(52, min(118, 76 + (db_val + 30.0) * 2.1))))
        art_c = "sustained" if (se - sa) >= 0.42 else ("tenuto_marcato" if (se - sa) >= 0.25 else "staccato")
        accepted_choir_spans.append((sa, se, m_val, db_val))
        choir_cands.append(GateNote(sa, se, m_val, vel_c, art_c))

    choir_cands.sort(key=lambda n: (n.start_s, n.midi))

    # -------------------------------------------------------------------------
    # STREAM V3: MOVING LEAD BRASS VITERBI (`MIDI 60..86`)
    # Subtract long stationary pedal horizons (`>= 0.90 s` in `V2`) from `h_tot` so a held `1.48 s` F4 Horn
    # never traps the monophonic lead tracker from tracking `D5->Eb5->F5` or `F5->E5`!
    # -------------------------------------------------------------------------
    h_lead = h_tot.copy()
    for ca, cb, cm, _ in accepted_choir_spans:
        if (cb - ca) >= 0.88 and p_min <= cm <= p_max:
            f0 = max(0, int(np.searchsorted(times, ca)))
            f1 = min(n_f, int(np.searchsorted(times, cb)))
            h_lead[cm - p_min, f0:f1] *= 0.08

    l_min, l_max = 65, 86  # True Lead Trumpet tessitura (`F4..D6`, never dropping into low-trombone riff register!)
    nl_p = l_max - l_min + 1
    hl_sub = h_lead[l_min - p_min : l_max - p_min + 1, :]  # [22, n_f]
    hl_mute_sub = h_mute[l_min - p_min : l_max - p_min + 1, :]
    hl_db = 10.0 * np.log10(hl_sub * pow_to_td + 1e-18)

    # Low-brass dominance ratio: when `other` energy is concentrated in low trombones/tubas (< 390 Hz) and upper brass
    # (>= 440 Hz) is >= 5.5 dB weaker (e.g. low unison riffs & trombone walkdowns), suppress phantom overtone leads!
    low_reg_bin = int(round((67.0 - m_lo_grid) * 3.0))
    low_reg_db = 10.0 * np.log10(np.sum(s_log[:low_reg_bin, :], axis=0) * pow_to_td + 1e-18)
    hi_reg_db = 10.0 * np.log10(np.sum(s_upper_in[low_reg_bin:, :], axis=0) * pow_to_td + 1e-18)

    # Per-pitch positive log-flux highlights constant-RMS legato transitions (`D5 -> Eb5 -> F5`, `Bb4 -> Cb5 -> D5`)!
    hl_flux = np.maximum(0.0, np.diff(hl_db, axis=1, prepend=hl_db[:, :1]))

    nl_states = nl_p + 1
    pitch_ramp = np.arange(nl_p, dtype=np.float64) / float(max(1, nl_p - 1))
    emit_l = np.full((nl_states, n_f), -5.0, dtype=np.float64)
    for fi in range(n_f):
        col_db = hl_db[:, fi]
        mx_db = float(np.max(col_db))
        b_i = next((bi for bi, (bs, be) in enumerate(bar_windows_s) if bs <= times[fi] < be), 0)
        voc_here = bool(vocal_active_by_bar[b_i]) if (vocal_active_by_bar and b_i < len(vocal_active_by_bar)) else False
        min_lead_db = -27.5 if voc_here else -35.8
        # Suppress fake trumpet leads during purely low-register unison riffs (`low_reg_db - hi_reg_db >= 5.2 dB` and `hi_reg_db < -26 dB`)
        is_low_riff_only = (low_reg_db[fi] - hi_reg_db[fi] >= 5.2) and (hi_reg_db[fi] < -26.0)
        if mx_db < min_lead_db or frame_clean_db[fi] < min_lead_db - 1.5 or is_low_riff_only:
            emit_l[0, fi] = 1.4
            continue
        emit_l[0, fi] = -1.0 - 0.12 * max(0.0, mx_db - min_lead_db)

        # Skyline Lead Scoring: any genuinely active chord voice within -9.5 dB of `mx_db` (`>= -35.5 dB`) gets high plateau
        # support, and `1.45 * pitch_ramp` selects the TRUE TOP TRUMPET VOICE (`Eb5/Gb5`), with an anti-octave-overtone veto!
        rel = np.where(
            (col_db >= mx_db - 9.5) & (col_db >= min_lead_db),
            (col_db - mx_db) / 7.5,          # flat plateau (-1.26 .. 0.0) so higher skyline tone wins!
            (col_db - mx_db) / 2.4 - 1.2,    # steep drop below -9.5 dB
        )
        oct_pen = np.zeros(nl_p, dtype=np.float64)
        for idx_l in range(nl_p):
            m_cand = l_min + idx_l
            sub_idx_l = idx_l - 12
            if m_cand >= 75 and sub_idx_l >= 0:
                # Only penalize a stationary 2nd-harmonic ghost of an active moving voice `m-12` (never an attacked octave lead!)
                if hl_db[sub_idx_l, fi] >= col_db[idx_l] + 5.5 and hl_flux[idx_l, fi] < 1.5:
                    oct_pen[idx_l] = -1.65
        flux_bonus = np.minimum(0.45, 0.08 * hl_flux[:, fi])
        emit_l[1:, fi] = rel + 1.45 * pitch_ramp + flux_bonus + oct_pen

    trans_l = np.zeros((nl_states, nl_states), dtype=np.float64)
    trans_l[0, 1:] = -0.50
    trans_l[1:, 0] = -0.55
    for i in range(1, nl_states):
        for j in range(1, nl_states):
            d = abs(i - j)
            if d == 0:
                trans_l[i, j] = 0.0
            elif d <= 3:
                trans_l[i, j] = -0.46  # Responsive to fast quarter-triplet legato calls (`D5->Eb5->F5`, `Bb4->Cb5->D5`)!
            elif d <= 7:
                trans_l[i, j] = -0.78
            else:
                trans_l[i, j] = -1.25

    dp_l = np.zeros((nl_states, n_f), dtype=np.float64)
    ptr_l = np.zeros((nl_states, n_f), dtype=int)
    dp_l[:, 0] = emit_l[:, 0]
    for fi in range(1, n_f):
        sc = dp_l[:, fi - 1][:, None] + trans_l
        bp = np.argmax(sc, axis=0)
        dp_l[:, fi] = sc[bp, np.arange(nl_states)] + emit_l[:, fi]
        ptr_l[:, fi] = bp

    path_l = np.zeros(n_f, dtype=int)
    path_l[-1] = int(np.argmax(dp_l[:, -1]))
    for fi in range(n_f - 1, 0, -1):
        path_l[fi - 1] = ptr_l[path_l[fi], fi]
    if n_f >= 5:
        path_l = median_filter(path_l, size=3)

    lead_out: list[LeadBrassEvent] = []
    fi = 0
    while fi < n_f:
        st_c = int(path_l[fi])
        if st_c == 0:
            fi += 1
            continue
        fj = fi + 1
        while fj < n_f and int(path_l[fj]) == st_c:
            fj += 1

        p_idx = st_c - 1
        m_val = l_min + p_idx
        row_db = hl_db[p_idx, fi:fj]

        # Split repeated-note punches on >= 5.5 dB dip + >= 5.2 dB re-attack
        subs: list[tuple[int, int]] = []
        s_loc = 0
        seg_n = fj - fi
        if seg_n >= 14:
            k = 5
            while k < seg_n - 5:
                pre_pk = float(np.max(row_db[max(s_loc, k - 7) : k]))
                post_pk = float(np.max(row_db[k + 1 : min(seg_n, k + 8)]))
                if (pre_pk - row_db[k]) >= 5.5 and (post_pk - row_db[k]) >= 5.2 and (k - s_loc) * dt >= 0.13:
                    subs.append((fi + s_loc, fi + k))
                    s_loc = k + 1
                    k += 5
                    continue
                k += 1
        subs.append((fi + s_loc, fj))

        for fa, fb in subs:
            if (fb - fa) * dt < 0.085:
                continue
            is_leg_l = (fa > 0) and (int(path_l[max(0, fa - 1)]) != 0)
            ta_raw = max(0.0, float(times[fa]) - (0.018 if is_leg_l else 0.006))
            tb_raw = min(dur_s, float(times[min(n_f - 1, fb - 1)]) + 0.5 * dt)
            ta = _snap_to_bar_lattice(ta_raw, bar_windows_s, bar_regimes, allowed_divs=(12, 16), max_snap_s=0.036)
            tb = _snap_to_bar_lattice(tb_raw, bar_windows_s, bar_regimes, allowed_divs=(12, 16), max_snap_s=0.036)
            if tb - ta < 0.095:
                tb = round(min(dur_s, max(tb_raw, ta + 0.11)), 4)

            if lead_out and ta < lead_out[-1].end_s - 0.005:
                prev_ev = lead_out[-1]
                trim_e = round(ta - 0.006, 4)
                if trim_e - prev_ev.start_s >= 0.085:
                    lead_out[-1] = LeadBrassEvent(
                        prev_ev.start_s,
                        trim_e,
                        prev_ev.midi,
                        prev_ev.velocity,
                        prev_ev.articulation,
                        prev_ev.is_muted_plunger,
                        prev_ev.contour_drop_st,
                    )
                else:
                    lead_out.pop()

            e_tot = float(np.sum(hl_sub[p_idx, fa:fb])) + 1e-18
            e_mut = float(np.sum(hl_mute_sub[p_idx, fa:fb]))
            is_muted = bool((e_mut / e_tot) >= 0.40)

            # Check downward big-band `fall` contour on `s_upper_in` in `[fa .. fb+6]`
            b_cent = int(round((float(m_val) - m_lo_grid) * 3.0))
            b_lo = max(0, b_cent - 15)
            b_hi = min(n_bins, b_cent + 4)
            fb_ext = min(n_f, fb + 4)
            drop_st = 0.0
            if fb_ext - fa >= 6 and b_hi - b_lo >= 6:
                sub_patch = s_upper_in[b_lo:b_hi, fa:fb_ext]
                ridge = np.argmax(sub_patch, axis=0) / 3.0
                drop_st = float(np.mean(ridge[-3:]) - np.max(ridge[: max(2, len(ridge) // 2)]))

            post_f = min(n_f - 1, fb + 3)
            seg_db = float(np.percentile(hl_db[p_idx, fa:fb], 82))
            followed_by_rest = (frame_clean_db[post_f] < seg_db - 6.0) or (int(path_l[min(n_f - 1, fb)]) == 0)
            ndur = tb - ta
            is_fall = bool(drop_st <= -1.6 and followed_by_rest and ndur >= 0.22)

            if is_fall:
                art_l = "fall"
            elif ndur >= 0.44:
                art_l = "sustained"
            elif ndur <= 0.23 and followed_by_rest:
                art_l = "staccato"
            else:
                art_l = "tenuto_marcato"

            vel_l = int(round(max(64, min(124, 82 + (seg_db + 28.0) * 2.2))))
            lead_out.append(
                LeadBrassEvent(
                    round(ta, 4),
                    round(tb, 4),
                    int(m_val),
                    vel_l,
                    art_l,
                    is_muted_plunger=is_muted,
                    contour_drop_st=round(drop_st, 3),
                )
            )
        fi = fj

    # -------------------------------------------------------------------------
    # STREAM V4: MULTI-TIMESCALE HPSS-ON-H POST-BRASS RESIDUAL (`MIDI 69..93`)
    # -------------------------------------------------------------------------
    # Apply a 17-frame (~204 ms) temporal median filter to `h_open` & `h_mute` BEFORE subtracting brass:
    #   - Sustained/quarter/triplet brass notes (`>= 0.22 s`, incl. wah modulation, plunger calls,
    #     half-bar swells, and whole-bar horn pedals) survive the median filter and get subtracted in exact power units!
    #   - Fast `80..145 ms` sixteenth/quintuplet/triplet woodwind & string runs vanish from the 204 ms median filter
    #     and do not self-cancel.
    med_frames = min(n_f, 17)
    h_open_sust = median_filter(h_open, size=(1, med_frames)) if med_frames >= 3 else h_open
    h_mute_sust = median_filter(h_mute, size=(1, med_frames)) if med_frames >= 3 else h_mute
    h_tot_sust = h_open_sust + h_mute_sust

    # Exact magnitude-squared reconstruction `((W_open @ sqrt(H_open)) + (W_mute @ sqrt(H_mute))) ** 2`
    # matching KL-NMF solver domain `sqrt(S) ≈ W @ H_mag` (prevents 5.3x Cauchy-Schwarz over-subtraction!)
    y_brass_sust_mag = (w_open @ np.sqrt(np.maximum(0.0, h_open_sust))) + (w_mute @ np.sqrt(np.maximum(0.0, h_mute_sust)))
    y_brass_sust = y_brass_sust_mag ** 2
    r_ww = np.maximum(0.0, s_upper_in - 1.85 * y_brass_sust)

    # Also subtract wide `k=2..10` flat-top overtones of BOTH sustained fundamentals AND moving `lead_out` brass notes
    # (never subtracting `k=1` unconditionally so simultaneous woodwind runs in tutti bars survive!).
    lead_fund_by_f: list[list[tuple[int, bool]]] = [[] for _ in range(n_f)]
    for ev_l in lead_out:
        f0_l = max(0, int(np.searchsorted(times, ev_l.start_s - 0.015)))
        f1_l = min(n_f, int(np.searchsorted(times, ev_l.end_s + 0.025)))
        for fi_l in range(f0_l, f1_l):
            lead_fund_by_f[fi_l].append((ev_l.midi, ev_l.is_muted_plunger))

    harm_offsets = tuple((k_h, int(round(36.0 * math.log2(k_h)))) for k_h in range(2, 11))
    upper_start_bin = int(round((69.0 - m_lo_grid) * 3.0))
    low_mid_rows = max(1, 78 - p_min)
    for fi in range(n_f):
        col_ht = h_tot_sust[:low_mid_rows, fi]
        mx_ht = float(np.max(col_ht)) if len(col_ht) else 0.0
        fund_list: list[tuple[int, bool]] = list(lead_fund_by_f[fi])
        if mx_ht > 1e-16:
            for r_idx in np.where(col_ht >= 0.05 * mx_ht)[0]:
                fund_list.append((p_min + int(r_idx), bool(h_mute_sust[r_idx, fi] >= 0.32 * (h_tot_sust[r_idx, fi] + 1e-18))))
        for m_fund, is_mut_here in fund_list:
            b0 = int(round((float(m_fund) - m_lo_grid) * 3.0))
            if not (0 <= b0 < n_bins):
                continue
            p_f0 = float(np.max(s_upper_in[max(0, b0 - 1) : min(n_bins, b0 + 2), fi]))
            for k_h, d_b in harm_offsets:
                bh = b0 + d_b
                if bh - 2 >= n_bins:
                    break
                mult = (9.2 if k_h in (2, 3, 4) else 3.6) if is_mut_here else (3.1 * (float(k_h) ** -1.00))
                cap_h = p_f0 * mult
                for off, wt_h in ((-2, 0.65), (-1, 1.0), (0, 1.0), (1, 1.0), (2, 0.65)):
                    bih = bh + off
                    if upper_start_bin <= bih < n_bins:
                        r_ww[bih, fi] = max(0.0, r_ww[bih, fi] - wt_h * cap_h)

    ww_min, ww_max = 69, 93
    n_ww = ww_max - ww_min + 1
    semi_res = np.zeros((n_ww, n_f), dtype=np.float64)
    for idx_w in range(n_ww):
        bc = int(round((float(ww_min + idx_w) - m_lo_grid) * 3.0))
        semi_res[idx_w, :] = np.sum(r_ww[max(0, bc - 1) : min(n_bins, bc + 2), :], axis=0)

    low_pow_curve = np.sum(s_upper_in[:upper_start_bin, :], axis=0) + 1e-18
    res_flux = np.sum(np.maximum(0.0, np.diff(np.log1p(1e5 * semi_res), axis=1, prepend=np.log1p(1e5 * semi_res[:, :1]))), axis=0)

    woodwind_out: list[GateNote] = []
    for b_i, (bs, be) in enumerate(bar_windows_s):
        bdur = be - bs
        if bdur < 0.75:
            continue
        if b_i < len(bar_regimes) and bar_regimes[b_i] != AcousticRegime.GROOVE_PULSE:
            continue
        voc_here = bool(vocal_active_by_bar[b_i]) if (vocal_active_by_bar and b_i < len(vocal_active_by_bar)) else False
        if voc_here:
            continue
        diat_pcs = scale_pitch_classes(key_by_bar[b_i][0], key_by_bar[b_i][1]) if b_i < len(key_by_bar) else {0, 2, 3, 5, 7, 8, 10}

        f_b0 = max(0, int(np.searchsorted(times, bs)))
        f_b1 = min(n_f, int(np.searchsorted(times, be)))
        if f_b1 - f_b0 < 8:
            continue
        best_div = 20
        best_align = -1.0
        for cand_div in (12, 16, 20):
            if bdur / float(cand_div) < 0.068:
                continue
            c_step = bdur / float(cand_div)
            hits = []
            for k_c in range(1, cand_div):
                tk = bs + k_c * c_step
                fk = int(np.clip(np.searchsorted(times, tk), f_b0, f_b1 - 1))
                hits.append(float(np.max(res_flux[max(f_b0, fk - 1) : min(f_b1, fk + 2)])))
            div_bonus = 1.18 if cand_div == 20 else (1.06 if cand_div == 16 else 1.0)
            sc_div = (float(np.mean(hits)) if hits else 0.0) * div_bonus
            if sc_div > best_align:
                best_align = sc_div
                best_div = cand_div

        cell_dur = bdur / float(best_div)
        bar_cells: list[tuple[float, float, int, int, list[int]]] = []
        prev_w: int | None = None

        for c_i in range(best_div):
            cs = bs + c_i * cell_dur
            ce = bs + (c_i + 1) * cell_dur
            fa = max(0, int(np.searchsorted(times, cs)))
            fb = max(fa + 1, min(n_f, int(np.searchsorted(times, ce)) + 1))

            col_w = np.mean(semi_res[:, fa:fb], axis=1)
            res_db = 10.0 * math.log10(float(np.sum(col_w)) * pow_to_td + 1e-18)
            low_db = 10.0 * math.log10(float(np.mean(low_pow_curve[fa:fb])) * pow_to_td + 1e-18)
            mx_w = float(np.max(col_w))
            crest_w = mx_w / (float(np.median(col_w)) + 1e-18)

            min_res_floor = -38.0 if low_db < -24.5 else -33.6
            min_rel_shadow = -15.0 if low_db < -24.5 else -10.3
            if res_db < min_res_floor or (res_db - low_db) < min_rel_shadow or crest_w < 5.7:
                prev_w = None
                continue

            sc_w = col_w / (mx_w + 1e-18)
            adj_w = sc_w.copy()
            for idx_w in range(n_ww):
                mw = ww_min + idx_w
                if idx_w + 12 < n_ww:
                    adj_w[idx_w] += 0.35 * sc_w[idx_w + 12]
                if idx_w - 12 >= 0 and sc_w[idx_w - 12] >= 0.26:
                    adj_w[idx_w] *= 0.24
                if (mw % 12) in diat_pcs:
                    adj_w[idx_w] *= 1.08
                if prev_w is not None:
                    st_d = abs(mw - prev_w)
                    if 1 <= st_d <= 3:
                        adj_w[idx_w] *= 1.25
                    elif st_d >= 6:
                        adj_w[idx_w] *= 0.62

            b_idx_w = int(np.argmax(adj_w))
            if adj_w[b_idx_w] < 0.26:
                prev_w = None
                continue
            mw_best = ww_min + b_idx_w
            # Extract at most 1 parallel 3rd/4th woodwind harmony partner (ZERO `b2` clashes, zero overtone 6th/octave clutter!)
            extra_ws: list[int] = []
            for d_harm_w in (3, 4):
                for sign_w in (-1, 1):
                    idx2 = b_idx_w + sign_w * d_harm_w
                    if 0 <= idx2 < n_ww and sc_w[idx2] >= 0.50:
                        cand_mw = ww_min + idx2
                        if all(abs(cand_mw - x) >= 3 and min((cand_mw - x) % 12, (x - cand_mw) % 12) != 1 for x in [mw_best, *extra_ws]):
                            extra_ws.append(cand_mw)
                            break
                if extra_ws:
                    break
            vel_w = int(round(max(50, min(106, 64 + (res_db + 33.0) * 2.2))))
            bar_cells.append((round(cs, 4), round(ce, 4), mw_best, vel_w, extra_ws))
            prev_w = mw_best

        if len(bar_cells) >= 3:
            step_moves = sum(
                1
                for k_c in range(1, len(bar_cells))
                if 1 <= abs(bar_cells[k_c][2] - bar_cells[k_c - 1][2]) <= 4
                and (bar_cells[k_c][0] - bar_cells[k_c - 1][1]) <= cell_dur + 0.025
            )
            if step_moves >= 2:
                for sa, sb, mw, vw, ex_list in bar_cells:
                    woodwind_out.append(GateNote(sa, sb, mw, vw, "slurred"))
                    for ew_m in ex_list:
                        woodwind_out.append(GateNote(sa, sb, ew_m, max(46, vw - 4), "slurred"))

    # Measure forward-projection log-spectral mass explanation gain in exact physical power units `(W @ sqrt(H)) ** 2`
    y_full_hat_mag = (w_open @ np.sqrt(np.maximum(0.0, h_open))) + (w_mute @ np.sqrt(np.maximum(0.0, h_mute)))
    y_full_hat = y_full_hat_mag ** 2
    total_in_pow = float(np.sum(s_upper_in)) + 1e-18
    post_res_pow = float(np.sum(np.maximum(0.0, s_upper_in - y_full_hat))) + 1e-18
    res_gain_db = round(10.0 * math.log10(total_in_pow / post_res_pow), 3)

    return VoiceStreamDecomposition(
        bass_notes=tuple(bass_notes),
        choir_notes=tuple(choir_cands),
        lead_notes=tuple(lead_out),
        woodwind_notes=tuple(woodwind_out),
        device_used=device_name,
        forward_residual_db_gain=res_gain_db,
    )
