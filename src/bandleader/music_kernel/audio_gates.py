"""Calibrated Anti-Delusion Audio Gates (fail-closed, 48 kHz / 44.1 kHz WAV).

Blocks any rendered audio from reaching the user if it exhibits:
  1. G1_TRUE_PEAK: 4x oversampled true peak > -1.4 dBTP or digital clipping
  2. G2_DIGITAL_CLICK: abrupt single-sample/micro-step discontinuity (loop clicks/pops),
     calibrated so real loud snare transients & sforzando brass PASS while sample clicks FAIL
  3. G3_MISSING_STAB: expected active brass/ensemble hit window stays silent (< -38 dBFS)
  4. G4_SCORE_FORMAL: companion ScoreIR fails `music_kernel.checker.check_score()`
  5. G5_RHYTHM_COHERENCE: rhythmic dead-pad check (G5A_DEAD_PULSE via spectral flux),
     shared hit/anticipation lock check (G5B_MISSED_SHARED_HIT within +-45 ms),
     and hard-cut drop check (G5C_HARD_CUT).

Zero forbidden imports (`soxr`, `pedalboard`, `fluidsynth`, `basic_pitch`, `librosa`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly

from bandleader.music_kernel.checker import check_score
from bandleader.music_kernel.schema import ScoreIR


@dataclass(frozen=True)
class GateFinding:
    gate_id: str
    time_s: float
    value: float
    threshold: float
    detail: str


@dataclass(frozen=True)
class AudioGateReport:
    passed: bool
    sample_rate: int
    duration_s: float
    true_peak_dbtp: float
    max_click_z: float
    findings: list[GateFinding]


def measure_true_peak_4x(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    up = resample_poly(arr, 4, 1, axis=0)
    pk = float(np.max(np.abs(up)))
    return -120.0 if pk <= 1e-9 else float(20.0 * math.log10(pk))


def detect_digital_clicks(
    audio: np.ndarray,
    sr: int,
    z_thresh: float = 45.0,
    min_step: float = 0.12,
) -> tuple[float, list[GateFinding]]:
    """Detect unnatural 1-sample / loop-splice discontinuities via outer/inner ring 3rd difference.

    Empirically calibrated against real loud acoustic transients vs digital clicks:
      - Real Virtuosity rimshot snare accent: z ~ 14.2 (PASSES with >3x margin)
      - Real Virtuosity kick: z ~ 0.0 (PASSES)
      - Digital loop splice / step click (+0.45): z ~ 900.0 (FAILS decisively)
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    mono = np.mean(arr, axis=1)
    if len(mono) < 256:
        return 0.0, []

    d1 = np.abs(np.diff(mono))
    d3 = np.abs(np.diff(mono, n=3))
    d1_near = np.maximum(d1[:-2], np.maximum(d1[1:-1], d1[2:]))

    # Ring background: 16 ms outer window minus 1 ms inner window (prevents click from inflating its own baseline).
    w_out = max(64, int(round(0.016 * sr)))
    w_in = max(8, int(round(0.001 * sr)))
    p_out = w_out // 2
    p_in = w_in // 2

    s_out = np.pad(d3, (p_out, p_out), mode="reflect")
    c_out = np.concatenate([[0.0], np.cumsum(s_out)])
    sum_out = c_out[w_out : w_out + len(d3)] - c_out[: len(d3)]

    s_in = np.pad(d3, (p_in, p_in), mode="reflect")
    c_in = np.concatenate([[0.0], np.cumsum(s_in)])
    sum_in = c_in[w_in : w_in + len(d3)] - c_in[: len(d3)]

    bg = np.maximum(0.0, (sum_out - sum_in) / float(max(1, w_out - w_in)))
    z = d3 / np.maximum(bg, 1.0e-3)
    max_z = float(np.max(np.where(d1_near >= min_step, z, 0.0)))

    findings: list[GateFinding] = []
    bad_idx = np.flatnonzero((z >= z_thresh) & (d1_near >= min_step))
    last_t = -1.0
    for idx in bad_idx:
        t_s = float(idx) / float(sr)
        if t_s - last_t < 0.05:
            continue
        last_t = t_s
        findings.append(
            GateFinding(
                gate_id="G2_DIGITAL_CLICK",
                time_s=round(t_s, 4),
                value=round(float(z[idx]), 2),
                threshold=z_thresh,
                detail=f"Digital click/loop splice at {t_s:.4f}s (d3_z={z[idx]:.1f}, step={d1_near[idx]:.3f})",
            )
        )
        if len(findings) >= 12:
            break
    return round(max_z, 2), findings


def compute_spectral_flux(
    audio: np.ndarray,
    sr: int,
    hop_s: float = 0.010,
    nfft: int = 1024,
) -> tuple[np.ndarray, float]:
    """Compute half-wave rectified log-magnitude spectral flux at 10 ms resolution."""
    arr = np.asarray(audio, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    hop = max(64, int(round(sr * hop_s)))
    if len(mono) < nfft + hop:
        return np.zeros(0, dtype=np.float64), hop / float(sr)
    win = np.hanning(nfft)
    n_frames = (len(mono) - nfft) // hop + 1
    flux = np.zeros(n_frames, dtype=np.float64)
    prev_mag: np.ndarray | None = None
    for f in range(n_frames):
        seg = mono[f * hop : f * hop + nfft] * win
        mag = np.log1p(np.abs(np.fft.rfft(seg)) * 20.0)
        if prev_mag is not None:
            flux[f] = float(np.mean(np.maximum(0.0, mag - prev_mag)))
        prev_mag = mag
    return flux, hop / float(sr)


def evaluate_rhythm_coherence(
    pcm: np.ndarray,
    sr: int,
    pulsing_windows: list[tuple[float, float, float]] | None = None,
    legato_windows: list[tuple[float, float, float]] | None = None,
    swell_windows: list[tuple[float, float, float]] | None = None,
    shared_hit_times_s: list[float] | None = None,
    hard_cut_times_s: list[float] | None = None,
    stems_by_name: dict[str, Path] | None = None,
    hit_tolerance_s: float = 0.045,
) -> list[GateFinding]:
    """Gate 5: Texture-conditioned rhythm & expression coherence (anti-Goodhart, fail-closed).

    - G5A_DEAD_PULSE (ostinato/groove windows only): requires >= min_rate_hz spectral onsets.
    - G5D_SEWING_MACHINE (legato/chorale windows only): rejects choppy > max_rate_hz attacks
      (catches v2 ballad spiccato at 2.47 Hz while passing original accompaniment at 0.82 Hz).
    - G5E_NO_SWELL (crescendo windows): requires >= min_swell_db rise from window start to peak
      (catches flat static pads without rewarding mechanical attacks).
    - G5B_MISSED_SHARED_HIT: verifies per-stem hit/anticipation lock within +-45 ms.
    - G5C_HARD_CUT: verifies >= 8 dB release drop on pitched hard cuts.
    """
    findings: list[GateFinding] = []
    arr = np.asarray(pcm, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    flux, hop_s = compute_spectral_flux(mono, sr, hop_s=0.010, nfft=1024)
    if flux.size == 0:
        return findings

    # G5A: Anti-dead-pad check in rhythmic/pulsing windows (t0, t1, min_onset_rate_hz)
    if pulsing_windows:
        for t0, t1, min_rate_hz in pulsing_windows:
            f0 = max(0, int(round(t0 / hop_s)))
            f1 = min(len(flux), int(round(t1 / hop_s)))
            dur = max(0.1, t1 - t0)
            sub = flux[f0:f1]
            if sub.size < 10:
                continue
            med = float(np.median(sub)) + 1e-9
            peaks, _ = find_peaks(sub, height=max(0.08, med * 2.2), distance=max(1, int(round(0.12 / hop_s))))
            rate = len(peaks) / dur
            if rate < min_rate_hz:
                findings.append(
                    GateFinding(
                        gate_id="G5A_DEAD_PULSE",
                        time_s=round(t0, 3),
                        value=round(rate, 3),
                        threshold=min_rate_hz,
                        detail=(
                            f"Pulsing window [{t0:.2f}, {t1:.2f}]s has {len(peaks)} spectral onsets "
                            f"({rate:.2f} Hz < {min_rate_hz:.2f} Hz — static/dead pad)"
                        ),
                    )
                )

    # G5D: Anti-sewing-machine check for legato/chorale windows (t0, t1, max_onset_rate_hz)
    if legato_windows:
        for t0, t1, max_rate_hz in legato_windows:
            f0 = max(0, int(round(t0 / hop_s)))
            f1 = min(len(flux), int(round(t1 / hop_s)))
            dur = max(0.1, t1 - t0)
            sub = flux[f0:f1]
            if sub.size < 10:
                continue
            med = float(np.median(sub)) + 1e-9
            peaks, _ = find_peaks(sub, height=max(0.08, med * 2.2), distance=max(1, int(round(0.12 / hop_s))))
            rate = len(peaks) / dur
            if rate > max_rate_hz:
                findings.append(
                    GateFinding(
                        gate_id="G5D_SEWING_MACHINE",
                        time_s=round(t0, 3),
                        value=round(rate, 3),
                        threshold=max_rate_hz,
                        detail=(
                            f"Legato window [{t0:.2f}, {t1:.2f}]s has {len(peaks)} choppy onsets "
                            f"({rate:.2f} Hz > {max_rate_hz:.2f} Hz — mechanical sewing-machine texture)"
                        ),
                    )
                )

    # G5E: Dynamic swell check for expressive crescendo windows (t_start, t_peak, min_swell_db)
    if swell_windows:
        for t_start, t_peak, min_swell_db in swell_windows:
            w = max(1, int(round(0.45 * sr)))
            s0 = max(0, int(round(t_start * sr)))
            s1 = min(len(mono), s0 + w)
            p0 = max(0, int(round((t_peak - 0.25) * sr)))
            p1 = min(len(mono), p0 + w)
            if s1 <= s0 or p1 <= p0:
                continue
            r_start = float(np.sqrt(np.mean(mono[s0:s1] ** 2)))
            r_peak = float(np.sqrt(np.mean(mono[p0:p1] ** 2)))
            db_start = -120.0 if r_start <= 1e-9 else 20.0 * math.log10(r_start)
            db_peak = -120.0 if r_peak <= 1e-9 else 20.0 * math.log10(r_peak)
            swell_db = db_peak - db_start
            if swell_db < min_swell_db:
                findings.append(
                    GateFinding(
                        gate_id="G5E_NO_SWELL",
                        time_s=round(t_start, 3),
                        value=round(swell_db, 2),
                        threshold=min_swell_db,
                        detail=(
                            f"Dynamic swell [{t_start:.2f}->{t_peak:.2f}]s too flat "
                            f"({db_start:.1f} -> {db_peak:.1f} dB, gain={swell_db:+.1f} dB < {min_swell_db:.1f} dB)"
                        ),
                    )
                )

    # G5B: Shared hit & anticipation lock check within +-hit_tolerance_s
    if shared_hit_times_s:
        global_med = float(np.median(flux[flux > 0.005])) if np.any(flux > 0.005) else 0.05
        for t_hit in shared_hit_times_s:
            f0 = max(0, int(round((t_hit - hit_tolerance_s) / hop_s)))
            f1 = min(len(flux), int(round((t_hit + hit_tolerance_s) / hop_s)) + 1)
            local_flux = float(np.max(flux[f0:f1])) if f1 > f0 else 0.0
            # Also measure short-window RMS attack jump across t_hit
            a0 = max(0, int(round((t_hit - 0.02) * sr)))
            a1 = min(len(mono), int(round((t_hit + 0.10) * sr)))
            b0 = max(0, int(round((t_hit - 0.14) * sr)))
            b1 = max(b0 + 1, int(round((t_hit - 0.025) * sr)))
            rms_a = float(np.sqrt(np.mean(mono[a0:a1] ** 2))) if a1 > a0 else 0.0
            rms_b = float(np.sqrt(np.mean(mono[b0:b1] ** 2))) if b1 > b0 else 0.0
            db_a = -120.0 if rms_a <= 1e-9 else 20.0 * math.log10(rms_a)
            db_b = -120.0 if rms_b <= 1e-9 else 20.0 * math.log10(rms_b)
            jump_db = db_a - db_b

            flux_thresh = max(0.18, global_med * 1.9)
            has_attack = (db_a > -34.0) and (local_flux >= flux_thresh or jump_db >= 2.5)
            if not has_attack:
                findings.append(
                    GateFinding(
                        gate_id="G5B_MISSED_SHARED_HIT",
                        time_s=round(t_hit, 3),
                        value=round(jump_db, 2),
                        threshold=2.5,
                        detail=(
                            f"Missed/smeared shared hit at {t_hit:.3f}s "
                            f"(rms={db_a:.1f} dB, jump={jump_db:+.1f} dB, flux={local_flux:.3f} < {flux_thresh:.3f})"
                        ),
                    )
                )

    # G5B (per-stem inter-section lock): prevents a lone drum hit from masking brass/bass missing an anticipation!
    if shared_hit_times_s and stems_by_name:
        for stem_name, stem_path in stems_by_name.items():
            s_pcm, s_sr = sf.read(str(stem_path), dtype="float64", always_2d=True)
            s_mono = np.mean(s_pcm, axis=1)
            s_flux, s_hop = compute_spectral_flux(s_mono, int(s_sr), hop_s=0.010, nfft=1024)
            s_med = float(np.median(s_flux[s_flux > 0.005])) if np.any(s_flux > 0.005) else 0.04
            for t_hit in shared_hit_times_s:
                f0 = max(0, int(round((t_hit - hit_tolerance_s) / s_hop)))
                f1 = min(len(s_flux), int(round((t_hit + hit_tolerance_s) / s_hop)) + 1)
                lf = float(np.max(s_flux[f0:f1])) if f1 > f0 else 0.0
                a0 = max(0, int(round((t_hit - 0.02) * s_sr)))
                a1 = min(len(s_mono), int(round((t_hit + 0.10) * s_sr)))
                b0 = max(0, int(round((t_hit - 0.14) * s_sr)))
                b1 = max(b0 + 1, int(round((t_hit - 0.025) * s_sr)))
                ra = float(np.sqrt(np.mean(s_mono[a0:a1] ** 2))) if a1 > a0 else 0.0
                rb = float(np.sqrt(np.mean(s_mono[b0:b1] ** 2))) if b1 > b0 else 0.0
                dba = -120.0 if ra <= 1e-9 else 20.0 * math.log10(ra)
                dbb = -120.0 if rb <= 1e-9 else 20.0 * math.log10(rb)
                jdb = dba - dbb
                f_th = max(0.16, s_med * 1.9)
                if not ((dba > -36.0) and (lf >= f_th or jdb >= 2.5)):
                    findings.append(
                        GateFinding(
                            gate_id="G5B_MISSED_SHARED_HIT",
                            time_s=round(t_hit, 3),
                            value=round(jdb, 2),
                            threshold=2.5,
                            detail=(
                                f"Stem '{stem_name}' missed shared hit at {t_hit:.3f}s "
                                f"(rms={dba:.1f} dB, jump={jdb:+.1f} dB, flux={lf:.3f} < {f_th:.3f})"
                            ),
                        )
                    )

    # G5C: Hard-cut envelope drop check (e.g. pitched brass/strings cutting before drum slam)
    if hard_cut_times_s:
        for t_cut in hard_cut_times_s:
            pre0 = max(0, int(round((t_cut - 0.25) * sr)))
            pre1 = max(pre0 + 1, int(round(t_cut * sr)))
            post0 = min(len(mono), int(round((t_cut + 0.12) * sr)))
            post1 = min(len(mono), int(round((t_cut + 0.32) * sr)))
            if post1 <= post0:
                continue
            r_pre = float(np.sqrt(np.mean(mono[pre0:pre1] ** 2)))
            r_post = float(np.sqrt(np.mean(mono[post0:post1] ** 2)))
            db_pre = -120.0 if r_pre <= 1e-9 else 20.0 * math.log10(r_pre)
            db_post = -120.0 if r_post <= 1e-9 else 20.0 * math.log10(r_post)
            drop_db = db_pre - db_post
            if drop_db < 8.0:
                findings.append(
                    GateFinding(
                        gate_id="G5C_HARD_CUT",
                        time_s=round(t_cut, 3),
                        value=round(drop_db, 2),
                        threshold=8.0,
                        detail=(
                            f"Hard cut at {t_cut:.3f}s failed to release cleanly "
                            f"(pre={db_pre:.1f} dB -> post={db_post:.1f} dB, drop={drop_db:.1f} dB < 8.0 dB)"
                        ),
                    )
                )
    return findings


def evaluate_audio_gates(
    wav_or_pcm: Path | np.ndarray,
    sr: int | None = None,
    expected_stab_windows_s: list[tuple[float, float]] | None = None,
    score_ir: ScoreIR | None = None,
    max_true_peak_dbtp: float = -1.4,
    stab_min_rms_db: float = -36.0,
    pulsing_windows: list[tuple[float, float, float]] | None = None,
    legato_windows: list[tuple[float, float, float]] | None = None,
    swell_windows: list[tuple[float, float, float]] | None = None,
    shared_hit_times_s: list[float] | None = None,
    hard_cut_times_s: list[float] | None = None,
    stems_by_name: dict[str, Path] | None = None,
) -> AudioGateReport:
    """Run all calibrated anti-delusion gates (fail-closed)."""
    if isinstance(wav_or_pcm, Path):
        pcm, file_sr = sf.read(str(wav_or_pcm), dtype="float32", always_2d=True)
        sr_val = int(file_sr)
    else:
        pcm = np.asarray(wav_or_pcm, dtype=np.float32)
        if pcm.ndim == 1:
            pcm = pcm[:, None]
        if sr is None:
            raise ValueError("sr is required when passing raw PCM array.")
        sr_val = int(sr)

    dur_s = len(pcm) / float(sr_val)
    findings: list[GateFinding] = []

    # Gate 1: True-peak & clipping guard.
    tp = measure_true_peak_4x(pcm)
    if tp > max_true_peak_dbtp:
        findings.append(
            GateFinding(
                gate_id="G1_TRUE_PEAK",
                time_s=0.0,
                value=round(tp, 3),
                threshold=max_true_peak_dbtp,
                detail=f"True peak {tp:.2f} dBTP exceeds ceiling {max_true_peak_dbtp:.2f} dBTP",
            )
        )

    # Gate 2: Digital click / loop-splice detector.
    max_z, click_findings = detect_digital_clicks(pcm, sr_val)
    findings.extend(click_findings)

    # Gate 3: Expected active stab windows must actually speak (catches dropped first notes / SINE DFD silence!).
    if expected_stab_windows_s:
        for t0, t1 in expected_stab_windows_s:
            i0 = max(0, int(round(t0 * sr_val)))
            i1 = min(len(pcm), int(round(t1 * sr_val)))
            seg = pcm[i0:i1]
            r = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)))) if seg.size else 0.0
            db = -120.0 if r <= 1e-9 else float(20.0 * math.log10(r))
            if db < stab_min_rms_db:
                findings.append(
                    GateFinding(
                        gate_id="G3_MISSING_STAB",
                        time_s=round(t0, 3),
                        value=round(db, 2),
                        threshold=stab_min_rms_db,
                        detail=f"Expected hit window [{t0:.2f}, {t1:.2f}]s silent ({db:.1f} dBFS < {stab_min_rms_db:.1f} dBFS)",
                    )
                )

    # Gate 4: Formal Music Kernel score check (catches vocal clashes, LIL mud, range & transpose violations!).
    if score_ir is not None:
        cres = check_score(score_ir)
        if not cres.passed:
            for w in cres.witnesses[:12]:
                findings.append(
                    GateFinding(
                        gate_id=f"G4_KERNEL_{w.rule_id}",
                        time_s=round(w.time_s, 3),
                        value=float(len(cres.witnesses)),
                        threshold=0.0,
                        detail=w.detail,
                    )
                )

    # Gate 5: Texture-conditioned rhythm & expression coherence.
    if pulsing_windows or legato_windows or swell_windows or shared_hit_times_s or hard_cut_times_s:
        findings.extend(
            evaluate_rhythm_coherence(
                pcm,
                sr_val,
                pulsing_windows=pulsing_windows,
                legato_windows=legato_windows,
                swell_windows=swell_windows,
                shared_hit_times_s=shared_hit_times_s,
                hard_cut_times_s=hard_cut_times_s,
                stems_by_name=stems_by_name,
            )
        )

    return AudioGateReport(
        passed=(len(findings) == 0),
        sample_rate=sr_val,
        duration_s=round(dur_s, 3),
        true_peak_dbtp=round(tp, 3),
        max_click_z=max_z,
        findings=findings,
    )
