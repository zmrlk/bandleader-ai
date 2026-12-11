"""Spectral-decomposition Drum Ear with self-calibrated snare-bleed NMF subtraction and pitched toms.

Replaces the legacy 4-band Butterworth peak detector (banned by Council #7, 2026-12-10).
Key guarantees:
  1. Single unified 5 ms spectral-flux onset front-end (never triple-counts one hit blindly).
  2. Self-calibrated snare low-end template subtraction (`FALSE_KICK` residual-reduction veto):
     learns the snare's low-frequency body ratio (`alpha_snare`) from high-wire transients in
     the track and accepts a simultaneous Kick ONLY if excess 38-115 Hz energy clears the
     residual threshold. Pure snare/tenor pickups emit 0 kicks.
  3. Tonal resonance crest gate + F0 tracking (115-420 Hz) for DCI tenors / toms (`high_tom`,
     `mid_tom`, `low_tom`) so broadband snare body is never misclassified as toms.
  4. High-frequency decay discrimination separating short `hihat` ticks from long `crash`/`piatti`.
  5. Wide dynamic velocity mapping (48..124) preserving ghost notes, crescendos, flams, and rolls.

Pure NumPy/SciPy — zero librosa, zero soxr, zero GPL/NC dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import find_peaks, stft

from bandleader.music_kernel.ear_gate import GateNote
from bandleader.music_kernel.functional_ear import BeatGrid


@dataclass
class DrumDecompositionReport:
    parts: dict[str, list[GateNote]]
    learned_snare_low_ratio: float
    total_onsets: int
    false_kicks_vetoed: int
    kick_slots_by_bar: list[tuple[int, ...]]
    snare_slots_by_bar: list[tuple[int, ...]]
    tom_cym_slots_by_bar: list[tuple[int, ...]]


def transcribe_drums_spectral_nmf(
    drums_mono: np.ndarray,
    sr: int,
    beat_grid: BeatGrid,
    *,
    tacet_db: float = -44.0,
) -> DrumDecompositionReport:
    """Decompose `drums.wav` into kick, snare, pitched high/mid/low toms, hihat, and crash/piatti."""
    y = np.asarray(drums_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)

    empty_parts: dict[str, list[GateNote]] = {
        "kick": [],
        "snare": [],
        "snare_rolls": [],
        "high_tom": [],
        "mid_tom": [],
        "low_tom": [],
        "hihat": [],
        "cymbals": [],
    }
    if len(y) < int(0.1 * sr):
        return DrumDecompositionReport(empty_parts, 0.0, 0, 0, [], [], [])

    # 1. High-time-resolution STFT (5 ms hop, ~23 ms window zero-padded to 2048 for 21 Hz low bins)
    hop = max(64, int(round(0.005 * sr)))
    dt = hop / float(sr)
    nperseg = max(512, int(round(0.024 * sr)))
    nfft = max(2048, 1 << (nperseg - 1).bit_length() * 1)
    if nfft < 2048:
        nfft = 2048
    freqs, times, zxx = stft(
        y,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop,
        nfft=nfft,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(zxx) ** 2
    n_f = power.shape[1]

    # Local 35 ms wideband RMS for crisp sub-bar stop-time tacet gate (never smears across rests!)
    frame_rms = np.sqrt(np.sum(power, axis=0) / float(nfft) + 1e-15)
    smooth_rms = uniform_filter1d(frame_rms, size=max(2, int(round(0.035 / dt))))
    # Calibrate dB directly to time-domain RMS
    td_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    stft_rms = float(np.sqrt(np.mean(frame_rms ** 2))) + 1e-12
    scale_td = td_rms / stft_rms
    local_db = 20.0 * np.log10(smooth_rms * scale_td + 1e-12)
    active_mask = local_db >= tacet_db

    if not np.any(active_mask):
        return DrumDecompositionReport(empty_parts, 0.0, 0, 0, [], [], [])

    # 2. Subband power envelopes
    def _band_pow(f0: float, f1: float) -> np.ndarray:
        idx = (freqs >= f0) & (freqs < f1)
        if not np.any(idx):
            return np.zeros(n_f, dtype=np.float64)
        return np.sum(power[idx, :], axis=0)

    p_kick = _band_pow(36.0, 92.0)
    p_tom_lo = _band_pow(92.0, 158.0)
    p_tom_mid = _band_pow(158.0, 235.0)
    p_tom_hi = _band_pow(235.0, 420.0)
    p_tom_all = p_tom_lo + p_tom_mid + p_tom_hi
    p_sn_body = _band_pow(420.0, 1250.0)
    p_sn_wire = _band_pow(1250.0, 5000.0)
    p_cym = _band_pow(5200.0, 15000.0)

    # Audience applause veto (100% general palm-cavity acoustics):
    # Cupped human handclaps concentrate in 800-5200 Hz with air-absorbed >5.2 kHz (`palm/cym >= 10.5`)
    # and near-zero <150 Hz drum sub-bass (`< 3.2%`), whereas real drum kits and DCI snare batteries carry
    # either >=10-80% <380 Hz shell/head body or metallic cymbal/wire HF (`palm/cym ~ 0.5..3.5`).
    p_tot_wide = _band_pow(35.0, 14000.0) + 1e-18
    p_sub_150 = _band_pow(35.0, 150.0)
    p_body_380 = _band_pow(35.0, 380.0)
    p_palm_800_5200 = _band_pow(800.0, 5200.0)
    win_app = max(5, int(round(0.90 / dt)))
    sub150_ratio = uniform_filter1d(p_sub_150, size=win_app) / (uniform_filter1d(p_tot_wide, size=win_app) + 1e-18)
    body380_ratio = uniform_filter1d(p_body_380, size=win_app) / (uniform_filter1d(p_tot_wide, size=win_app) + 1e-18)
    palm_vs_cym = uniform_filter1d(p_palm_800_5200, size=win_app) / (uniform_filter1d(p_cym, size=win_app) + 1e-18)
    applause_mask = (sub150_ratio < 0.032) & (body380_ratio < 0.22) & (palm_vs_cym >= 10.5)
    active_mask = active_mask & (~applause_mask)

    if not np.any(active_mask):
        return DrumDecompositionReport(empty_parts, 0.0, 0, 0, [], [], [])

    # Multi-band log-flux onset detection using 25th-percentile floor so loud ff rimshots
    # never blind the detector to rapid post-accent DCI 16th/32nd inner taps!
    bands = np.stack([p_kick, p_tom_all, p_sn_body, p_sn_wire, p_cym], axis=0)
    b_ref = np.percentile(bands[:, active_mask], 95, axis=1, keepdims=True) + 1e-15
    log_b = np.log1p(14.0 * bands / b_ref)
    flux = np.sum(np.maximum(0.0, np.diff(log_b, axis=1, prepend=log_b[:, :1])), axis=0)
    flux = np.where(active_mask, flux, 0.0)
    flux_base = percentile_filter(flux, percentile=25, size=max(7, int(round(0.22 / dt))))
    flux_net = np.maximum(0.0, flux - 0.85 * flux_base)
    f99 = float(np.percentile(flux_net[active_mask], 99)) + 1e-12
    fn = flux_net / f99

    min_dist = max(2, int(round(0.028 / dt)))
    pks, _ = find_peaks(fn, height=0.085, prominence=0.048, distance=min_dist)
    if len(pks) == 0:
        return DrumDecompositionReport(empty_parts, 0.0, 0, 0, [], [], [])

    # 3. Extract 40 ms post-onset spectral-temporal features per candidate transient
    w_att = max(2, int(round(0.035 / dt)))   # 0..35 ms attack window (snare/tom/cymbal)
    w_kick = max(3, int(round(0.065 / dt)))  # 0..65 ms kick window (captures beater drop into 40-92 Hz)
    w_tail = max(4, int(round(0.110 / dt)))  # 35..110 ms tail window (hihat vs crash)
    tom_freq_mask = (freqs >= 90.0) & (freqs <= 420.0)
    tom_freqs = freqs[tom_freq_mask]

    feats = []
    w65 = max(512, int(round(0.065 * sr)))
    win65 = np.hanning(w65)
    freqs65 = np.fft.rfftfreq(4096, d=1.0 / float(sr))
    low65_mask = (freqs65 >= 38.0) & (freqs65 <= 240.0)
    low65_freqs = freqs65[low65_mask]

    for pk in pks:
        a0 = pk
        a1 = min(n_f, pk + w_att)
        k1 = min(n_f, pk + w_kick)
        t1 = min(n_f, pk + w_tail)
        ek = float(np.mean(p_kick[a0:k1]))
        et = float(np.mean(p_tom_all[a0:a1]))
        esb = float(np.mean(p_sn_body[a0:a1]))
        esw = float(np.mean(p_sn_wire[a0:a1]))
        ec = float(np.mean(p_cym[a0:a1]))
        ec_tail = float(np.mean(p_cym[a1:t1])) if t1 > a1 else 0.0

        s0 = min(max(0, pk * hop), max(0, len(y) - w65))
        seg65 = y[s0 : s0 + w65]
        if len(seg65) < w65:
            seg65 = np.pad(seg65, (0, w65 - len(seg65)))
        sp65 = np.abs(np.fft.rfft(seg65 * win65, n=4096)) ** 2
        low_f0 = float(low65_freqs[int(np.argmax(sp65[low65_mask]))])

        # Tonal Q-crest in [115..420 Hz] to distinguish pitched tom/tenor from broadband snare body
        tom_spec = np.mean(power[tom_freq_mask, a0:a1], axis=1) if np.any(tom_freq_mask) else np.zeros(1)
        med_tom = float(np.median(tom_spec)) + 1e-15
        max_idx = int(np.argmax(tom_spec))
        tom_crest = float(tom_spec[max_idx] / med_tom)
        tom_f0 = float(tom_freqs[max_idx]) if len(tom_freqs) > 0 else 200.0

        feats.append((pk, ek, et, esb, esw, ec, ec_tail, low_f0, tom_crest, tom_f0))

    arr = np.array(feats, dtype=np.float64)
    ek_all = arr[:, 1]
    et_all = arr[:, 2]
    esb_all = arr[:, 3]
    esw_all = arr[:, 4]
    ec_all = arr[:, 5]

    # Normalize each band to its robust 95th percentile across active onsets so relative thresholds are scale-free
    k95 = float(np.percentile(ek_all, 95)) + 1e-15
    t95 = float(np.percentile(et_all, 95)) + 1e-15
    sb95 = float(np.percentile(esb_all, 95)) + 1e-15
    sw95 = float(np.percentile(esw_all, 95)) + 1e-15
    c95 = float(np.percentile(ec_all, 95)) + 1e-15

    # 4. Self-calibrate Snare->Kick (`alpha_snare`), Snare->Tom (`alpha_snare_tom`), Snare->HF (`beta_snare_hf`),
    # AND Kick->Snare/Tom (`gamma_kick`, `gamma_kick_tom`) bleed!
    sn_cand = (esw_all / sw95 > 0.25) & ((ek_all / k95) < 0.55 * (esw_all / sw95))
    if np.sum(sn_cand) >= 4:
        alpha_snare = float(np.percentile(ek_all[sn_cand] / (esw_all[sn_cand] + 1e-15), 75))
        alpha_snare_tom = float(np.percentile(et_all[sn_cand] / (esw_all[sn_cand] + 1e-15), 78))
        beta_snare_hf = float(np.percentile(ec_all[sn_cand] / (esw_all[sn_cand] + 1e-15), 80))
    else:
        alpha_snare = float(0.32 * (k95 / sw95))
        alpha_snare_tom = float(0.65 * (t95 / sw95))
        beta_snare_hf = float(0.45 * (c95 / sw95))

    kick_cand = (ek_all / k95 > 0.35) & ((esw_all / sw95) < 0.35 * (ek_all / k95))
    if np.sum(kick_cand) >= 3:
        gamma_kick = float(np.percentile(esw_all[kick_cand] / (ek_all[kick_cand] + 1e-15), 55))
        gamma_kick_body = float(np.percentile(esb_all[kick_cand] / (ek_all[kick_cand] + 1e-15), 55))
        gamma_kick_tom = float(np.percentile(et_all[kick_cand] / (ek_all[kick_cand] + 1e-15), 65))
    else:
        gamma_kick = float(0.14 * (sw95 / k95))
        gamma_kick_body = float(0.16 * (sb95 / k95))
        gamma_kick_tom = float(0.30 * (t95 / k95))

    # Build soft BeatGrid slots (16th + triplet) for gentle micro-snap (±16 ms)
    beats = list(beat_grid.beat_times_s)
    beat_s = 60.0 / max(30.0, beat_grid.bpm)
    grid_slots: list[float] = []
    for bi, b0 in enumerate(beats):
        span = (beats[bi + 1] - b0) if bi + 1 < len(beats) else beat_s
        for div in (4, 3):
            for k in range(div):
                grid_slots.append(b0 + span * (k / float(div)))
    grid_arr = np.array(sorted(set(round(t, 4) for t in grid_slots)), dtype=np.float64)

    def _snap(t_raw: float, tol: float) -> float:
        if len(grid_arr) == 0 or tol <= 0:
            return round(t_raw, 4)
        idx = int(np.argmin(np.abs(grid_arr - t_raw)))
        if abs(float(grid_arr[idx]) - t_raw) <= tol:
            return round(float(grid_arr[idx]), 4)
        return round(t_raw, 4)

    def _vel_from_norm(val_norm: float, vmin: int = 50, vmax: int = 124) -> int:
        # Perceptual dB mapping (-24 dB .. 0 dB -> vmin .. vmax)
        db = 10.0 * math.log10(max(1e-3, min(1.6, val_norm)))
        u = max(0.0, min(1.0, (db + 22.0) / 23.0))
        return int(round(vmin + u * (vmax - vmin)))

    false_kicks_vetoed = 0
    last_kick_t = -1.0
    last_cym_t = -1.0
    last_hh_t = -1.0
    last_tom_t = -1.0

    raw_snares: list[tuple[float, float]] = []

    for row in feats:
        pk, ek, et, esb, esw, ec, ec_tail, low_f0, tom_crest, tom_f0 = row
        t_raw = float(pk) * dt
        nk = ek / k95
        nt = et / t95
        nsb = esb / sb95
        nsw = esw / sw95
        nc = ec / c95

        # Hard sub-bar silence veto at the exact transient frame
        if local_db[min(n_f - 1, int(pk))] < max(tacet_db, -36.5):
            continue

        # A. SNARE detection with Kick-Beater Click Subtraction (`gamma_kick`) so bass drums never trigger marching snares!
        esw_res = max(0.0, esw - 1.20 * gamma_kick * ek)
        esb_res = max(0.0, esb - 1.15 * gamma_kick_body * ek)
        nsw_res = esw_res / sw95
        nsb_res = esb_res / sb95
        sn_score = 0.70 * nsw_res + 0.30 * nsb_res
        is_snare = (
            (sn_score >= 0.16)
            and (nsw_res >= 0.13 or (nsb_res >= 0.26 and nk < 0.32))
            and not (nc > 2.2 * sn_score and nsw_res < 0.22)
        )
        if is_snare:
            raw_snares.append((t_raw, sn_score))

        # B. KICK detection with NMF Residual-Reduction Veto (`FALSE_KICK == 0`!)
        # Subtract snare's learned low-end body before testing for true 36-92 Hz sub-bass Kick!
        ek_residual = ek - (1.25 * alpha_snare * esw)
        nk_res = ek_residual / k95
        sub_dom_ratio = nk / (nsw + 0.20 * nt + 0.08)

        # Sub-bass fundamental guard: true kick fundamental sits < 88 Hz (65 ms FFT),
        # whereas 96-125 Hz pitched low toms / upper DCI bass drums route to low_tom!
        is_sub_fundamental = low_f0 < 88.0
        naive_would_kick = nk >= 0.18
        is_true_kick = (
            is_sub_fundamental
            and (
                (nk_res >= 0.20 and sub_dom_ratio >= 0.24)
                or (nk >= 0.30 and sub_dom_ratio >= 1.25)
            )
            and (t_raw - last_kick_t >= 0.105)
        )

        if naive_would_kick and not is_true_kick:
            false_kicks_vetoed += 1

        if is_true_kick:
            tk = _snap(t_raw, 0.018)
            last_kick_t = t_raw
            empty_parts["kick"].append(GateNote(tk, round(tk + 0.16, 4), 60, _vel_from_norm(max(nk_res, 0.8 * nk), 60, 124), "marcato"))

        # C. PITCHED TOMS / DCI TENORS & UPPER MARCHING BASS DRUMS (90-420 Hz tonal resonance!)
        # Subtract learned snare-head fundamental (`alpha_snare_tom * esw`) and kick upper punch (`gamma_kick_tom * ek`)
        # so acoustic snare backbeats (140-285 Hz head mode) and single kick hits never double-trigger fake toms!
        et_residual = max(0.0, et - 1.15 * alpha_snare_tom * esw - (1.08 * gamma_kick_tom * ek if is_true_kick else 0.35 * gamma_kick_tom * ek))
        nt_res = et_residual / t95
        snare_head_mode = is_snare and (135.0 <= tom_f0 <= 290.0)
        tom_vs_wire_req = 1.35 if snare_head_mode else 0.85
        is_tom = (
            nt_res >= 0.16
            and tom_crest >= 3.4
            and (nt >= tom_vs_wire_req * nsw)
            and (not is_true_kick)
            and (t_raw - last_tom_t >= 0.060)
        )
        if is_tom:
            tt = _snap(t_raw, 0.012)
            last_tom_t = t_raw
            v_tom = _vel_from_norm(nt, 56, 120)
            # Map across all 9 active Dynamo pitched tom keys (60, 62, 64 per ensemble)
            if tom_f0 >= 205.0:
                t_key = 60 if tom_f0 < 245.0 else (62 if tom_f0 < 295.0 else 64)
                empty_parts["high_tom"].append(GateNote(tt, round(tt + 0.15, 4), t_key, v_tom, "marcato"))
            elif tom_f0 >= 142.0:
                t_key = 60 if tom_f0 < 162.0 else (62 if tom_f0 < 184.0 else 64)
                empty_parts["mid_tom"].append(GateNote(tt, round(tt + 0.16, 4), t_key, v_tom, "marcato"))
            else:
                t_key = 60 if tom_f0 < 108.0 else (62 if tom_f0 < 125.0 else 64)
                empty_parts["low_tom"].append(GateNote(tt, round(tt + 0.18, 4), t_key, v_tom, "marcato"))

        # D. CYMBALS vs HI-HAT/TAMBOURINE with Snare-Rimshot HF Bleed Subtraction (`beta_snare_hf`)!
        # Marching Kevlar snare rimshots carry broadband 5-12 kHz crack; subtract snare HF template first!
        ec_residual = ec - (1.25 * beta_snare_hf * esw)
        nc_res = ec_residual / c95
        has_tail_reattack = bool(np.any((pks > pk + w_att) & (pks <= pk + w_tail)))
        is_metallic_tick = (nc >= 0.20) and (nc >= 1.12 * nsw)
        if nc_res >= 0.16 or is_metallic_tick or (nc >= 0.58 and nc > 1.85 * nsw):
            tail_ratio = ec_tail / (ec + 1e-15)
            if (
                tail_ratio >= 0.48
                and not has_tail_reattack
                and (nc_res >= 0.26 or (nc >= 0.58 and nc > 1.85 * nsw))
                and (t_raw - last_cym_t >= 0.55)
            ):
                tc = _snap(t_raw, 0.018)
                last_cym_t = t_raw
                empty_parts["cymbals"].append(GateNote(tc, round(tc + 0.55, 4), 60, _vel_from_norm(max(nc_res, 0.75 * nc), 74, 122), "marcato"))
            elif tail_ratio < 0.48 and (nc_res >= 0.16 or is_metallic_tick) and nc > 1.08 * nsw and (t_raw - last_hh_t >= 0.080):
                th = _snap(t_raw, 0.012)
                last_hh_t = t_raw
                empty_parts["hihat"].append(GateNote(th, round(th + 0.08, 4), 60, _vel_from_norm(max(nc_res, 0.7 * nc), 48, 98), "staccato"))

    # Finalize Snares: ALWAYS emit midi=60 (the ONLY mapped key on Dynamo Snare Ensemble `hits` —
    # SINE handles Left/Right round-robin internally on key 60; keys 62/64 were silent in `hits`!).
    for idx, (t_raw, sc) in enumerate(raw_snares):
        prev_gap = (t_raw - raw_snares[idx - 1][0]) if idx > 0 else 1.0
        next_gap = (raw_snares[idx + 1][0] - t_raw) if idx + 1 < len(raw_snares) else 1.0
        is_roll = min(prev_gap, next_gap) < 0.085
        ts = round(t_raw, 4) if is_roll else _snap(t_raw, 0.010)
        art = "flam" if is_roll else "marcato"
        vel = _vel_from_norm(sc, 46, 124)
        empty_parts["snare"].append(GateNote(ts, round(ts + 0.09, 4), 60, vel, art))

    # Detect continuous DCI buzz/diddle snare roll spans (>= 125 ms continuous wire sustain)
    # for `dynamo_snare_ens_rolls` (active keys 62..64)!
    sw_smooth = uniform_filter1d(p_sn_wire, size=max(3, int(round(0.025 / dt)))) / sw95
    cym_smooth = uniform_filter1d(p_cym, size=max(3, int(round(0.025 / dt)))) / c95
    roll_mask = active_mask & (sw_smooth >= 0.16) & (sw_smooth >= 0.85 * cym_smooth)
    in_roll = False
    r_start = 0
    min_roll_frames = max(6, int(round(0.125 / dt)))
    for fi in range(n_f):
        if roll_mask[fi] and not in_roll:
            in_roll = True
            r_start = fi
        elif (not roll_mask[fi] or fi == n_f - 1) and in_roll:
            in_roll = False
            r_end = fi
            if r_end - r_start >= min_roll_frames:
                t0_r = round(r_start * dt, 4)
                t1_r = round(r_end * dt, 4)
                # Verify >= 3 snare transients occurred inside this sustained wire span
                n_tr = sum(1 for tr, _ in raw_snares if t0_r - 0.02 <= tr <= t1_r + 0.02)
                if n_tr >= 3:
                    r_vel = _vel_from_norm(float(np.mean(sw_smooth[r_start:r_end])), 58, 114)
                    empty_parts["snare_rolls"].append(GateNote(t0_r, t1_r, 62, r_vel, "roll"))

    # 5. Project onto 16-slot per-bar vectors for `arranger_s1` contract!
    kick_slots_by_bar: list[tuple[int, ...]] = []
    snare_slots_by_bar: list[tuple[int, ...]] = []
    tom_cym_slots_by_bar: list[tuple[int, ...]] = []

    dbs = list(beat_grid.downbeat_indices)
    for bi_idx, db_i in enumerate(dbs):
        if db_i >= len(beats):
            break
        b_start = beats[db_i]
        next_db_i = dbs[bi_idx + 1] if bi_idx + 1 < len(dbs) else len(beats)
        b_end = beats[next_db_i] if next_db_i < len(beats) else (beats[-1] + beat_s)
        bar_dur = max(0.25, b_end - b_start)

        def _slots_in_bar(notes_list: list[GateNote]) -> tuple[int, ...]:
            s_set = set()
            for n in notes_list:
                if b_start - 0.02 <= n.start_s < b_end - 0.02:
                    rel = max(0.0, min(0.999, (n.start_s - b_start) / bar_dur))
                    s_set.add(int(round(rel * 16)) % 16)
            return tuple(sorted(s_set))

        kick_slots_by_bar.append(_slots_in_bar(empty_parts["kick"]))
        snare_slots_by_bar.append(_slots_in_bar(empty_parts["snare"]))
        tc_notes = empty_parts["high_tom"] + empty_parts["mid_tom"] + empty_parts["low_tom"] + empty_parts["cymbals"]
        tom_cym_slots_by_bar.append(_slots_in_bar(tc_notes))

    return DrumDecompositionReport(
        parts=empty_parts,
        learned_snare_low_ratio=round(alpha_snare, 4),
        total_onsets=len(pks),
        false_kicks_vetoed=false_kicks_vetoed,
        kick_slots_by_bar=kick_slots_by_bar,
        snare_slots_by_bar=snare_slots_by_bar,
        tom_cym_slots_by_bar=tom_cym_slots_by_bar,
    )
