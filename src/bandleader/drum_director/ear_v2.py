"""AI Ear v2: Blind drumless Perceptual Music Representation (PMR).

Extracts bar-by-bar dramaturgy, beat/downbeat clock, discretized symbolic
levels for System-1 decision models (Basal MLX <450-token contract), ensemble/
bass 16th-note accents, vocal breath windows, stop/drop cues, and automatic
section boundaries strictly from drumless backing audio.

License & runtime hygiene:
  - Uses ONLY pure-MIT BeatThis activations + BSD NumPy/SciPy + soundfile.
  - NEVER imports `soxr`, `pedalboard`, `fluidsynth`, `basic_pitch`, or `librosa`.
"""

from __future__ import annotations

import glob
import hashlib
import inspect
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

FORBIDDEN_MODULES: tuple[str, ...] = (
    "soxr",
    "pedalboard",
    "fluidsynth",
    "basic_pitch",
)

DRUMLESS_STEM_NAMES: tuple[str, ...] = (
    "vocals.wav",
    "bass.wav",
    "piano.wav",
    "guitar.wav",
    "other.wav",
)


@dataclass(frozen=True)
class BarDramaturgy:
    bar_index: int
    section_id: int
    start_s: float
    end_s: float
    bpm: float
    beats_per_bar: int
    phrase_pos_4: int
    phrase_pos_8: int
    beat_times_s: list[float]
    pulse_clarity: float
    downbeat_confidence: float
    backing_rms_db: float
    energy_delta_db: float
    delta4_backing_db: float
    energy_tier: str
    energy_trend_4bar: str
    vocal_rms_db: float
    delta4_vocal_db: float
    vocal_level: str
    vocal_active_ratio: float
    vocal_active: bool
    vocal_bleed_suspect: bool
    vocal_breath_slots: list[int]
    bass_rms_db: float
    delta4_bass_db: float
    bass_level: str
    bass_onset_slots: list[int]
    ensemble_rms_db: float
    delta4_ensemble_db: float
    ensemble_level: str
    spectral_centroid_hz: float
    ensemble_hit_slots: list[dict[str, float | int]]
    brass_hit_strength: float
    subdivision_syncopation: float
    silence_window_beats: float
    stop_candidate: bool
    stop_strength: float
    novelty_score: float
    is_drop_or_stop: bool
    is_impact_entry: bool


@dataclass(frozen=True)
class SectionSummary:
    section_id: int
    start_bar: int
    end_bar: int
    start_s: float
    end_s: float
    bar_count: int
    median_bpm: float
    mean_backing_db: float
    mean_pulse_clarity: float
    mean_vocal_active_ratio: float
    mean_bass_db: float
    mean_ensemble_db: float
    mean_centroid_hz: float
    mean_syncopation: float
    character_tags: list[str]


@dataclass(frozen=True)
class DramaturgyMap:
    schema_version: str
    track_name: str
    source_path: str
    source_sha256: str
    sample_rate: int
    duration_s: float
    drums_excluded: bool
    median_bpm: float
    beats_per_bar: int
    beat_times_s: list[float]
    downbeat_times_s: list[float]
    sections: list[SectionSummary]
    bars: list[BarDramaturgy]
    forbidden_imports_loaded: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path


def check_forbidden_imports() -> list[str]:
    """Return any forbidden audio/ML module currently loaded in sys.modules."""
    return [mod for mod in FORBIDDEN_MODULES if mod in sys.modules]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_not_drum_stem(path: Path) -> None:
    """Fail closed if a caller passes a drum stem in strict blind mode."""
    name = path.name.lower()
    if "drum" in name and "no_drum" not in name and "drumless" not in name:
        raise ValueError(
            f"Strict blind mode forbids reading drum stem '{path.name}'. "
            "Pass a drumless backing mix instead."
        )


def build_drumless_mix(stem_dir: Path, out_wav: Path) -> tuple[Path, dict[str, Path]]:
    """Sum non-drum Demucs stems into a lossless 24-bit stereo drumless backing WAV."""
    if not stem_dir.is_dir():
        raise FileNotFoundError(f"Stem directory not found: {stem_dir}")

    available: dict[str, Path] = {}
    mix: np.ndarray | None = None
    target_sr: int | None = None

    for fname in DRUMLESS_STEM_NAMES:
        p = stem_dir / fname
        if not p.is_file():
            continue
        _assert_not_drum_stem(p)
        data, sr = sf.read(str(p), dtype="float64", always_2d=True)
        if target_sr is None:
            target_sr = int(sr)
            mix = np.zeros_like(data, dtype=np.float64)
        else:
            if int(sr) != target_sr:
                raise ValueError(f"Sample rate mismatch in {p}: {sr} != {target_sr}")
            if data.shape != mix.shape:
                min_len = min(data.shape[0], mix.shape[0])
                mix = mix[:min_len]
                data = data[:min_len]
        mix += data
        available[fname.removesuffix(".wav")] = p

    if mix is None or target_sr is None or not available:
        raise FileNotFoundError(
            f"No drumless stems ({', '.join(DRUMLESS_STEM_NAMES)}) found in {stem_dir}"
        )

    peak = float(np.max(np.abs(mix)))
    # Prevent digital clipping when summing separated stems without changing relative balance.
    if peak > 0.98:
        mix = mix * (0.98 / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix.astype(np.float32), target_sr, subtype="PCM_24")
    return out_wav, available


def _rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    if rms <= 1e-9:
        return -90.0
    return float(max(-90.0, 20.0 * math.log10(rms)))


def _energy_tier(db: float) -> str:
    if db < -48.0:
        return "silent"
    if db < -34.0:
        return "pp"
    if db < -26.0:
        return "p"
    if db < -20.0:
        return "mp"
    if db < -15.0:
        return "mf"
    if db < -11.0:
        return "f"
    return "ff"


def _symbolic_level(db: float, absent_db: float = -50.0) -> str:
    if db <= absent_db:
        return "absent"
    if db < -30.0:
        return "low"
    if db < -21.0:
        return "mid"
    if db < -14.0:
        return "high"
    return "peak"


def _trend_label(delta4_db: float) -> str:
    if delta4_db >= 2.5:
        return "rising"
    if delta4_db <= -2.5:
        return "dropped"
    return "steady"


def _parabolic_refine(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    return float(idx) + float(np.clip(delta, -0.5, 0.5))


def _estimate_base_ibi_pure(
    beat_prob: np.ndarray,
    downbeat_prob: np.ndarray,
    fps: float = 50.0,
    min_bpm: float = 65.0,
    max_bpm: float = 160.0,
) -> float:
    """Estimate octave-safe inter-beat interval (seconds) using pure SciPy autocorrelation."""
    n = len(beat_prob)
    if n < int(4 * fps):
        raise ValueError("Audio too short for beat estimation (< 4 seconds).")

    sig = np.asarray(beat_prob, dtype=np.float64) + 0.35 * np.asarray(downbeat_prob, dtype=np.float64)
    sig = sig - float(np.mean(sig))
    if float(np.std(sig)) < 1e-6:
        return 60.0 / 100.0

    # FFT autocorrelation avoids O(N^2) cost on multi-minute tracks.
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(sig, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    if ac[0] > 0:
        ac = ac / ac[0]

    min_lag = max(1, int(round(fps * 60.0 / max_bpm)))
    max_lag = min(n - 1, int(round(fps * 60.0 / min_bpm)))

    # Comb-score lags with 2x and 4x bar harmonics to prefer true beat over sub-harmonics.
    best_lag = min_lag
    best_score = -1e9
    for lag in range(min_lag, max_lag + 1):
        bpm = 60.0 * fps / lag
        prior = math.exp(-0.5 * ((bpm - 108.0) / 36.0) ** 2)
        h2 = ac[2 * lag] if 2 * lag < n else 0.0
        h4 = ac[4 * lag] if 4 * lag < n else 0.0
        score = float(ac[lag] + 0.55 * h2 + 0.35 * h4) * (0.75 + 0.25 * prior)
        if score > best_score:
            best_score = score
            best_lag = lag

    pks, _ = find_peaks(beat_prob, height=0.45, distance=max(1, int(0.28 * fps)))
    if len(pks) >= 10:
        ibis = np.diff(pks) / fps
        valid = ibis[(ibis >= 60.0 / max_bpm) & (ibis <= 60.0 / min_bpm)]
        if len(valid) >= 8:
            med_ibi = float(np.median(valid))
            ac_ibi = best_lag / fps
            ratio = med_ibi / ac_ibi
            if 0.85 <= ratio <= 1.15:
                return med_ibi
            if 0.45 <= ratio <= 0.55 or 1.85 <= ratio <= 2.15:
                return med_ibi
    return best_lag / fps


def _dp_track_beats_pure(
    beat_prob: np.ndarray,
    downbeat_prob: np.ndarray,
    base_ibi_s: float,
    fps: float = 50.0,
    tightness: float = 110.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Ellis-style dynamic programming beat tracker + Beat-1 downbeat alignment."""
    n = len(beat_prob)
    period = max(4.0, base_ibi_s * fps)
    obs = np.log(np.clip(beat_prob, 1e-4, 1.0)) + 0.35 * np.clip(downbeat_prob, 0.0, 1.0)
    # Shift observation non-negative so DP rewards continuous beat chains over skips.
    obs = obs - float(np.min(obs)) + 0.1

    score = np.copy(obs)
    back = np.full(n, -1, dtype=np.int32)
    win_lo = max(2, int(round(0.55 * period)))
    win_hi = min(n - 1, int(round(1.65 * period)))

    lags = np.arange(win_lo, win_hi + 1, dtype=np.float64)
    penalties = tightness * np.square(np.log(lags / period))

    for t in range(win_lo, n):
        hi = min(t, win_hi)
        count = hi - win_lo + 1
        prev_idx = t - np.arange(win_lo, hi + 1)
        cand = score[prev_idx] - penalties[:count]
        best_rel = int(np.argmax(cand))
        score[t] = obs[t] + float(cand[best_rel])
        back[t] = int(prev_idx[best_rel])

    tail_start = max(0, n - int(round(2.0 * period)))
    cur = int(tail_start + int(np.argmax(score[tail_start:])))
    frames: list[int] = []
    while cur >= 0:
        frames.append(cur)
        cur = int(back[cur])
    frames.reverse()

    beat_times = np.array(
        [_parabolic_refine(beat_prob, f) / fps for f in frames],
        dtype=np.float64,
    )

    if len(beat_times) < 4:
        return beat_times, beat_times[:1]

    phase_scores = np.zeros(4, dtype=np.float64)
    for idx, bt in enumerate(beat_times):
        f = int(round(bt * fps))
        lo = max(0, f - 2)
        hi = min(n, f + 3)
        phase_scores[idx % 4] += float(np.max(downbeat_prob[lo:hi]))
    best_phase = int(np.argmax(phase_scores))

    first_bt = float(beat_times[0])
    prepend: list[float] = []
    t_back = first_bt - base_ibi_s
    while t_back >= 0.0:
        prepend.append(t_back)
        t_back -= base_ibi_s
    if prepend:
        prepend.reverse()
        shift = len(prepend)
        beat_times = np.concatenate([np.array(prepend, dtype=np.float64), beat_times])
        best_phase = (best_phase + shift) % 4

    downbeats = beat_times[best_phase::4]
    return beat_times, downbeats


def _compute_band_envelope(
    mono: np.ndarray,
    sr: int,
    low_hz: float,
    high_hz: float,
    hop: int = 512,
) -> tuple[np.ndarray, float]:
    """Compute half-wave rectified spectral flux in a target frequency band."""
    nyq = 0.5 * sr
    lo = max(20.0, low_hz)
    hi = min(nyq - 100.0, high_hz)
    sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, mono)
    _, _, zxx = stft(filtered, fs=sr, nperseg=1024, noverlap=1024 - hop)
    mag = np.log1p(10.0 * np.abs(zxx))
    diff = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
    flux = np.mean(diff, axis=0)
    return flux.astype(np.float64), sr / float(hop)


def _compute_spectral_centroid(mono: np.ndarray, sr: int, hop: int = 512) -> tuple[np.ndarray, float]:
    freqs, _, zxx = stft(mono, fs=sr, nperseg=2048, noverlap=2048 - hop)
    mag = np.abs(zxx)
    denom = np.sum(mag, axis=0) + 1e-9
    centroid = np.sum(freqs[:, None] * mag, axis=0) / denom
    return centroid.astype(np.float64), sr / float(hop)


def _is_vocal_bleed_bar(seg_vox: np.ndarray, sr: int) -> bool:
    """Flag Demucs vocal stem bars dominated by broadband/percussive bleed rather than pitched singing."""
    if seg_vox.size < 2048 or _rms_db(seg_vox) < -42.0:
        return False
    freqs, _, zxx = stft(seg_vox, fs=sr, nperseg=1024, noverlap=512)
    power = np.square(np.abs(zxx)) + 1e-12
    # High spectral flatness in 1.5-6 kHz combined with low vocal-fundamental energy signals snare/brass bleed.
    band_hi = (freqs >= 1500.0) & (freqs <= 6000.0)
    band_fund = (freqs >= 140.0) & (freqs <= 900.0)
    hi_p = power[band_hi]
    flatness = float(np.median(np.exp(np.mean(np.log(hi_p), axis=0)) / np.mean(hi_p, axis=0)))
    fund_ratio = float(np.sum(power[band_fund]) / (np.sum(power) + 1e-12))
    return flatness > 0.22 and fund_ratio < 0.35


def _silence_window_beats(seg_back: np.ndarray, sr: int, bar_dur: float, beats_per_bar: int = 4) -> float:
    """Measure longest low-energy drop/breath inside a bar, expressed in beats."""
    if seg_back.size < 512 or bar_dur <= 0.25:
        return 0.0
    win = max(256, int(round(0.05 * sr)))
    hop = max(128, win // 2)
    bar_db = _rms_db(seg_back)
    # Detect both absolute silence (<-32 dB) and sharp relative dips (>=14 dB below bar mean).
    thresh_db = max(-34.0, min(-26.0, bar_db - 12.0))
    run = 0
    best_run = 0
    for pos in range(0, max(1, len(seg_back) - win + 1), hop):
        db = _rms_db(seg_back[pos : pos + win])
        if db <= thresh_db:
            run += 1
            if run > best_run:
                best_run = run
        else:
            run = 0
    if best_run == 0:
        return 0.0
    quiet_s = (best_run * hop) / float(sr)
    beat_s = bar_dur / float(beats_per_bar)
    return round(float(min(beats_per_bar, quiet_s / max(beat_s, 0.1))), 3)


def _slots_from_flux(
    flux: np.ndarray,
    fps: float,
    bar_start: float,
    bar_end: float,
    global_p80: float,
    min_ratio: float = 1.25,
    max_slots: int = 8,
) -> list[dict[str, float | int]]:
    """Quantize salient transient peaks inside one bar to 16th-note slots 0..15."""
    bar_dur = bar_end - bar_start
    if bar_dur <= 0.25:
        return []
    f0 = max(0, int(round(bar_start * fps)))
    f1 = min(len(flux), int(round(bar_end * fps)))
    if f1 - f0 < 4:
        return []
    seg = flux[f0:f1]
    local_med = float(np.median(seg))
    thresh = max(global_p80 * 0.85, local_med * min_ratio + 1e-4)
    pks, _ = find_peaks(seg, height=thresh, distance=max(1, int(round((bar_dur / 16.0) * 0.6 * fps))))
    slot_map: dict[int, float] = {}
    norm_ref = max(global_p80 * 2.2, 1e-5)
    for pk in pks:
        t_rel = (pk / fps) / bar_dur
        slot = int(np.clip(round(t_rel * 16.0), 0, 15))
        strength = float(np.clip(seg[pk] / norm_ref, 0.0, 1.0))
        if slot not in slot_map or strength > slot_map[slot]:
            slot_map[slot] = strength
    ranked = sorted(slot_map.items(), key=lambda kv: (-kv[1], kv[0]))[:max_slots]
    ranked.sort(key=lambda kv: kv[0])
    return [{"slot": int(s), "strength": round(float(v), 3)} for s, v in ranked]


def _detect_sections(bars: list[BarDramaturgy], kernel_bars: int = 6) -> list[tuple[int, int]]:
    """Segment bars into coherent musical sections using phrase-scale multi-feature novelty."""
    n = len(bars)
    if n == 0:
        return []
    if n <= 6:
        return [(0, n - 1)]

    feats = np.array(
        [
            [
                b.backing_rms_db / 10.0,
                max(b.bass_rms_db, -45.0) / 10.0,
                max(b.ensemble_rms_db, -48.0) / 10.0,
                b.vocal_active_ratio * 2.2,
                min(b.spectral_centroid_hz, 3600.0) / 1000.0,
                b.brass_hit_strength * 1.8,
            ]
            for b in bars
        ],
        dtype=np.float64,
    )

    novelty = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        k_left = min(kernel_bars, i)
        k_right = min(kernel_bars, n - i)
        mu_l = np.mean(feats[i - k_left : i], axis=0)
        mu_r = np.mean(feats[i : i + k_right], axis=0)
        novelty[i] = float(np.linalg.norm(mu_r - mu_l))

    med_nov = float(np.median(novelty[1:])) if n > 1 else 0.0
    mad_nov = float(np.median(np.abs(novelty[1:] - med_nov))) * 1.4826 if n > 1 else 0.0
    height_thresh = max(1.35, min(1.52, med_nov + 0.35 * mad_nov))
    prom_thresh = max(0.55, 0.45 * mad_nov)

    peaks, _ = find_peaks(novelty, height=height_thresh, prominence=prom_thresh, distance=6)
    cuts: set[int] = set(int(p) for p in peaks)

    # Anchor exact hard bass entry/exit edges (tacet <-> active) and post-stop re-entries.
    for i in range(4, n - 2):
        prev_b = bars[i - 1]
        cur_b = bars[i]
        bass_entered = prev_b.bass_level == "absent" and cur_b.bass_level != "absent"
        bass_exited = (
            prev_b.bass_level != "absent"
            and cur_b.bass_level == "absent"
            and cur_b.backing_rms_db < -24.0
            and (i + 1 < n and bars[i + 1].bass_level == "absent")
        )
        post_stop_reentry = (
            prev_b.stop_candidate
            and prev_b.silence_window_beats >= 1.5
            and cur_b.bass_level in ("mid", "high", "peak")
            and cur_b.ensemble_rms_db - prev_b.ensemble_rms_db >= 12.0
        )
        if bass_entered or bass_exited or post_stop_reentry:
            cuts.add(i)

    ordered = sorted(cuts)
    merged: list[int] = []
    for c in ordered:
        if c < 4 or c > n - 3:
            continue
        if not merged or (c - merged[-1]) >= 4:
            merged.append(c)
        else:
            prev = merged[-1]
            # Prefer exact bass entry/exit or post-stop cut over nearby smoothed peak.
            cur_hard = (
                (bars[c - 1].bass_level == "absent") != (bars[c].bass_level == "absent")
                or (bars[c - 1].stop_candidate and bars[c - 1].silence_window_beats >= 1.5)
            )
            if cur_hard or novelty[c] > novelty[prev]:
                merged[-1] = c

    starts = [0, *merged]
    ranges: list[tuple[int, int]] = []
    for idx, s in enumerate(starts):
        e = (starts[idx + 1] - 1) if idx + 1 < len(starts) else (n - 1)
        ranges.append((s, e))
    return ranges


def _tag_section(bars: list[BarDramaturgy]) -> list[str]:
    tags: list[str] = []
    mean_db = float(np.mean([b.backing_rms_db for b in bars]))
    mean_pulse = float(np.mean([b.pulse_clarity for b in bars]))
    mean_vox = float(np.mean([b.vocal_active_ratio for b in bars]))
    mean_bass = float(np.mean([b.bass_rms_db for b in bars]))
    mean_sync = float(np.mean([b.subdivision_syncopation for b in bars]))
    mean_cent = float(np.mean([b.spectral_centroid_hz for b in bars]))

    if mean_db < -28.0:
        tags.append("quiet_or_outro")
    elif mean_db > -15.5:
        tags.append("high_energy")
    else:
        tags.append("mid_energy")

    if mean_bass <= -50.0:
        tags.append("no_bass_tacet_cue")
    elif mean_bass > -24.0:
        tags.append("heavy_low_end")

    if mean_pulse < 0.28:
        tags.append("free_or_chorale")
    elif mean_pulse > 0.55:
        tags.append("strong_pulse")

    if mean_vox >= 0.45:
        tags.append("vocal_led")
    elif mean_vox < 0.15:
        tags.append("instrumental")

    if mean_sync > 0.44:
        tags.append("syncopated_16th")
    if mean_cent > 1400.0:
        tags.append("bright_brass_or_upper_register")
    return tags


def _load_mono(path: Path, expected_sr: int, expected_len: int) -> np.ndarray:
    _assert_not_drum_stem(path)
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if int(sr) != expected_sr:
        raise ValueError(f"Stem {path} sample rate {sr} != backing {expected_sr}")
    mono = y.mean(axis=1).astype(np.float64)
    if len(mono) < expected_len:
        mono = np.pad(mono, (0, expected_len - len(mono)))
    return mono[:expected_len]


def _delta4(hist: list[float], cur: float) -> float:
    if not hist:
        return 0.0
    prev_mean = float(np.mean(hist[-4:]))
    return round(cur - prev_mean, 2)


_BEAT_THIS_CACHE: tuple[Any, Any] | None = None


def _extract_beat_this_pure(audio_mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Run pure-MIT BeatThis activations without importing librosa, beat_this.inference, or soxr."""
    global _BEAT_THIS_CACHE
    import torch
    from beat_this.model.beat_tracker import BeatThis
    from beat_this.preprocessing import LogMelSpect

    if _BEAT_THIS_CACHE is None:
        home = Path.home()
        candidates = [
            *glob.glob(str(home / ".cache/torch/hub/checkpoints/*final0*")),
            *glob.glob(str(home / ".cache/**/*final0*.ckpt"), recursive=True),
        ]
        ckpt_path = next((Path(c) for c in candidates if Path(c).is_file()), None)
        if ckpt_path is None:
            raise FileNotFoundError(
                "Missing local beat_this final0 checkpoint under ~/.cache/torch/hub/checkpoints/."
            )
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ckpt["hyper_parameters"]
        sig = set(inspect.signature(BeatThis.__init__).parameters.keys()) - {"self"}
        model = BeatThis(**{k: v for k, v in hp.items() if k in sig})
        sd = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
        model.load_state_dict(sd, strict=True)
        model.eval()
        spect_fn = LogMelSpect(sample_rate=22050, device="cpu")
        _BEAT_THIS_CACHE = (model, spect_fn)

    model, spect_fn = _BEAT_THIS_CACHE
    mono = np.asarray(audio_mono, dtype=np.float32)
    if sr != 22050:
        g = math.gcd(int(sr), 22050)
        mono = resample_poly(mono, 22050 // g, int(sr) // g).astype(np.float32)

    chunk_frames = 1500
    border_frames = 6
    with torch.no_grad():
        spect = spect_fn(torch.from_numpy(mono))
        total_t = int(spect.shape[0])
        if total_t <= chunk_frames:
            out = model(spect.unsqueeze(0))
            bp = torch.sigmoid(out["beat"][0]).cpu().numpy().astype(np.float32)
            dp = torch.sigmoid(out["downbeat"][0]).cpu().numpy().astype(np.float32)
            return bp, dp

        bp_out = np.zeros(total_t, dtype=np.float32)
        dp_out = np.zeros(total_t, dtype=np.float32)
        step = chunk_frames - 2 * border_frames
        pos = 0
        while pos < total_t:
            end = min(total_t, pos + chunk_frames)
            out = model(spect[pos:end].unsqueeze(0))
            b_seg = torch.sigmoid(out["beat"][0]).cpu().numpy()
            d_seg = torch.sigmoid(out["downbeat"][0]).cpu().numpy()
            left_trim = 0 if pos == 0 else border_frames
            right_trim = 0 if end == total_t else border_frames
            dst_s = pos + left_trim
            dst_e = end - right_trim
            if dst_e > dst_s:
                bp_out[dst_s:dst_e] = b_seg[left_trim : len(b_seg) - right_trim]
                dp_out[dst_s:dst_e] = d_seg[left_trim : len(d_seg) - right_trim]
            if end == total_t:
                break
            pos += step
        return bp_out, dp_out


def analyze_drumless_backing(
    backing_wav: Path,
    track_name: str,
    stem_paths: dict[str, Path] | None = None,
    strict_blind: bool = True,
    neural_beat_fn: Any | None = None,
) -> DramaturgyMap:
    """Analyze drumless backing audio into a bar-by-bar DramaturgyMap (PMR)."""
    if strict_blind:
        _assert_not_drum_stem(backing_wav)
        if stem_paths:
            for key, p in stem_paths.items():
                if "drum" in key.lower():
                    raise ValueError(f"Strict blind mode forbids stem key '{key}'.")
                _assert_not_drum_stem(p)

    if not backing_wav.is_file():
        raise FileNotFoundError(f"Backing audio not found: {backing_wav}")

    y_stereo, sr = sf.read(str(backing_wav), dtype="float32", always_2d=True)
    mono = y_stereo.mean(axis=1).astype(np.float64)
    dur_s = len(mono) / float(sr)
    if dur_s < 4.0:
        raise ValueError(f"Backing audio too short ({dur_s:.2f}s < 4.0s): {backing_wav}")
    if _rms_db(mono) < -75.0:
        raise ValueError(f"Backing audio is effectively silent ({_rms_db(mono):.1f} dBFS): {backing_wav}")

    vocals_mono: np.ndarray | None = None
    bass_mono: np.ndarray | None = None
    ensemble_mono: np.ndarray | None = None
    if stem_paths:
        if "vocals" in stem_paths and stem_paths["vocals"].is_file():
            vocals_mono = _load_mono(stem_paths["vocals"], int(sr), len(mono))
        if "bass" in stem_paths and stem_paths["bass"].is_file():
            bass_mono = _load_mono(stem_paths["bass"], int(sr), len(mono))
        if "other" in stem_paths and stem_paths["other"].is_file():
            ensemble_mono = _load_mono(stem_paths["other"], int(sr), len(mono))

    if neural_beat_fn is None:
        neural_beat_fn = _extract_beat_this_pure

    beat_prob, downbeat_prob = neural_beat_fn(mono.astype(np.float32), int(sr))
    fps_beat = 50.0
    base_ibi_s = _estimate_base_ibi_pure(beat_prob, downbeat_prob, fps=fps_beat)
    beat_times, downbeat_times = _dp_track_beats_pure(
        beat_prob, downbeat_prob, base_ibi_s=base_ibi_s, fps=fps_beat
    )
    if len(downbeat_times) < 2:
        raise ValueError("Failed to track at least 2 downbeats from backing audio.")

    bass_sig = bass_mono if bass_mono is not None else mono
    ens_sig = ensemble_mono if ensemble_mono is not None else mono
    bass_flux, flux_fps = _compute_band_envelope(bass_sig, int(sr), 35.0, 180.0)
    ens_flux, _ = _compute_band_envelope(ens_sig, int(sr), 280.0, 5000.0)
    full_flux, _ = _compute_band_envelope(mono, int(sr), 80.0, 6000.0)
    centroid_arr, cent_fps = _compute_spectral_centroid(ens_sig, int(sr))

    bass_p80 = float(np.percentile(bass_flux, 80))
    ens_p80 = float(np.percentile(ens_flux, 80))

    raw_bars: list[BarDramaturgy] = []
    hist_back: list[float] = []
    hist_bass: list[float] = []
    hist_vox: list[float] = []
    hist_ens: list[float] = []

    for bar_idx in range(len(downbeat_times)):
        t0 = float(downbeat_times[bar_idx])
        if bar_idx + 1 < len(downbeat_times):
            t1 = float(downbeat_times[bar_idx + 1])
        else:
            t1 = min(dur_s, t0 + 4.0 * base_ibi_s)
        if t1 - t0 < 0.35:
            continue

        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(mono), int(round(t1 * sr)))
        seg_back = mono[s0:s1]
        back_db = _rms_db(seg_back)
        delta_db = 0.0 if not hist_back else (back_db - hist_back[-1])
        d4_back = _delta4(hist_back, back_db)

        in_bar = beat_times[(beat_times >= t0 - 0.03) & (beat_times < t1 - 0.03)]
        if len(in_bar) < 2:
            in_bar = np.linspace(t0, t1, 4, endpoint=False)
        bar_bpm = 60.0 * 4.0 / max(t1 - t0, 0.25)

        bf0 = max(0, int(round(t0 * fps_beat)))
        bf1 = min(len(beat_prob), int(round(t1 * fps_beat)))
        if bf1 > bf0:
            pulse_clarity = float(np.percentile(beat_prob[bf0:bf1], 90))
            db_lo = max(0, bf0 - 2)
            db_hi = min(len(downbeat_prob), bf0 + 3)
            db_conf = float(np.max(downbeat_prob[db_lo:db_hi]))
        else:
            pulse_clarity = 0.0
            db_conf = 0.0

        vox_db = -90.0
        vox_active_ratio = 0.0
        vox_bleed = False
        breath_slots: list[int] = list(range(16))
        if vocals_mono is not None:
            seg_vox = vocals_mono[s0:s1]
            vox_db = _rms_db(seg_vox)
            vox_bleed = _is_vocal_bleed_bar(seg_vox, int(sr))
            breath_slots = []
            active_slots = 0
            slot_len = max(1, (s1 - s0) // 16)
            for k in range(16):
                a = s0 + k * slot_len
                b_end = min(s1, a + slot_len)
                if _rms_db(vocals_mono[a:b_end]) > -30.0:
                    active_slots += 1
                else:
                    breath_slots.append(k)
            vox_active_ratio = active_slots / 16.0
        vox_active = bool(vox_active_ratio >= 0.30 and not vox_bleed)

        bass_db = _rms_db(bass_sig[s0:s1])
        ens_db = _rms_db(ens_sig[s0:s1])
        d4_bass = _delta4(hist_bass, bass_db)
        d4_vox = _delta4(hist_vox, vox_db)
        d4_ens = _delta4(hist_ens, ens_db)

        bass_hits = _slots_from_flux(bass_flux, flux_fps, t0, t1, bass_p80, max_slots=6)
        ens_hits = _slots_from_flux(ens_flux, flux_fps, t0, t1, ens_p80, max_slots=6)
        brass_hit_strength = max((float(h["strength"]) for h in ens_hits), default=0.0)

        cf0 = max(0, int(round(t0 * cent_fps)))
        cf1 = min(len(centroid_arr), int(round(t1 * cent_fps)))
        cent_hz = float(np.median(centroid_arr[cf0:cf1])) if cf1 > cf0 else 0.0

        ff0 = max(0, int(round(t0 * flux_fps)))
        ff1 = min(len(full_flux), int(round(t1 * flux_fps)))
        seg_ff = full_flux[ff0:ff1]
        sync_ratio = 0.0
        if len(seg_ff) >= 16:
            grid = np.array_split(seg_ff, 16)
            slot_e = np.array([float(np.mean(g)) for g in grid], dtype=np.float64)
            tot_e = float(np.sum(slot_e))
            if tot_e > 1e-8:
                sync_ratio = float(np.sum(slot_e[1::2])) / tot_e

        sil_beats = _silence_window_beats(seg_back, int(sr), t1 - t0, beats_per_bar=4)
        is_drop = delta_db <= -5.5
        is_impact = delta_db >= 5.5
        stop_strength = float(
            np.clip(
                max(
                    sil_beats / 1.5,
                    max(0.0, (-delta_db - 4.0) / 10.0),
                ),
                0.0,
                1.0,
            )
        )
        stop_candidate = bool(sil_beats >= 0.45 or is_drop)

        idx_out = len(raw_bars)
        raw_bars.append(
            BarDramaturgy(
                bar_index=idx_out,
                section_id=0,
                start_s=round(t0, 4),
                end_s=round(t1, 4),
                bpm=round(bar_bpm, 2),
                beats_per_bar=4,
                phrase_pos_4=(idx_out % 4) + 1,
                phrase_pos_8=(idx_out % 8) + 1,
                beat_times_s=[round(float(x), 4) for x in in_bar[:4]],
                pulse_clarity=round(pulse_clarity, 3),
                downbeat_confidence=round(db_conf, 3),
                backing_rms_db=round(back_db, 2),
                energy_delta_db=round(delta_db, 2),
                delta4_backing_db=d4_back,
                energy_tier=_energy_tier(back_db),
                energy_trend_4bar=_trend_label(d4_back),
                vocal_rms_db=round(vox_db, 2),
                delta4_vocal_db=d4_vox,
                vocal_level=_symbolic_level(vox_db, absent_db=-48.0),
                vocal_active_ratio=round(vox_active_ratio, 3),
                vocal_active=vox_active,
                vocal_bleed_suspect=vox_bleed,
                vocal_breath_slots=breath_slots,
                bass_rms_db=round(bass_db, 2),
                delta4_bass_db=d4_bass,
                bass_level=_symbolic_level(bass_db, absent_db=-52.0),
                bass_onset_slots=[int(h["slot"]) for h in bass_hits],
                ensemble_rms_db=round(ens_db, 2),
                delta4_ensemble_db=d4_ens,
                ensemble_level=_symbolic_level(ens_db, absent_db=-48.0),
                spectral_centroid_hz=round(cent_hz, 1),
                ensemble_hit_slots=ens_hits,
                brass_hit_strength=round(brass_hit_strength, 3),
                subdivision_syncopation=round(sync_ratio, 3),
                silence_window_beats=sil_beats,
                stop_candidate=stop_candidate,
                stop_strength=round(stop_strength, 3),
                novelty_score=0.0,
                is_drop_or_stop=is_drop,
                is_impact_entry=is_impact,
            )
        )

        hist_back.append(back_db)
        hist_bass.append(bass_db)
        hist_vox.append(vox_db)
        hist_ens.append(ens_db)

    sec_ranges = _detect_sections(raw_bars, kernel_bars=6)
    feats = np.array(
        [
            [
                b.backing_rms_db / 12.0,
                max(b.bass_rms_db, -60.0) / 14.0,
                b.ensemble_rms_db / 12.0,
                b.vocal_active_ratio * 2.5,
                b.pulse_clarity * 3.0,
                min(b.spectral_centroid_hz, 3500.0) / 1200.0,
            ]
            for b in raw_bars
        ],
        dtype=np.float64,
    )
    bar_to_sec: dict[int, int] = {}
    for sec_id, (s_bar, e_bar) in enumerate(sec_ranges):
        for bi in range(s_bar, e_bar + 1):
            bar_to_sec[bi] = sec_id

    final_bars: list[BarDramaturgy] = []
    for i, b in enumerate(raw_bars):
        k_l = min(4, i)
        k_r = min(4, len(raw_bars) - i)
        nov = 0.0
        if k_l > 0 and k_r > 0:
            nov = float(np.linalg.norm(np.mean(feats[i : i + k_r], axis=0) - np.mean(feats[i - k_l : i], axis=0)))
        final_bars.append(
            BarDramaturgy(
                **{
                    **asdict(b),
                    "section_id": bar_to_sec.get(i, 0),
                    "novelty_score": round(nov, 3),
                }
            )
        )

    sections: list[SectionSummary] = []
    for sec_id, (s_bar, e_bar) in enumerate(sec_ranges):
        sb = final_bars[s_bar : e_bar + 1]
        sections.append(
            SectionSummary(
                section_id=sec_id,
                start_bar=s_bar,
                end_bar=e_bar,
                start_s=sb[0].start_s,
                end_s=sb[-1].end_s,
                bar_count=len(sb),
                median_bpm=round(float(np.median([x.bpm for x in sb])), 2),
                mean_backing_db=round(float(np.mean([x.backing_rms_db for x in sb])), 2),
                mean_pulse_clarity=round(float(np.mean([x.pulse_clarity for x in sb])), 3),
                mean_vocal_active_ratio=round(float(np.mean([x.vocal_active_ratio for x in sb])), 3),
                mean_bass_db=round(float(np.mean([x.bass_rms_db for x in sb])), 2),
                mean_ensemble_db=round(float(np.mean([x.ensemble_rms_db for x in sb])), 2),
                mean_centroid_hz=round(float(np.mean([x.spectral_centroid_hz for x in sb])), 1),
                mean_syncopation=round(float(np.mean([x.subdivision_syncopation for x in sb])), 3),
                character_tags=_tag_section(sb),
            )
        )

    forbidden_loaded = check_forbidden_imports()
    if forbidden_loaded:
        raise RuntimeError(f"Forbidden modules loaded during Ear v2: {forbidden_loaded}")

    med_bpm = float(np.median([b.bpm for b in final_bars])) if final_bars else (60.0 / base_ibi_s)
    return DramaturgyMap(
        schema_version="ear_v2.2",
        track_name=track_name,
        source_path=str(backing_wav),
        source_sha256=_sha256_file(backing_wav),
        sample_rate=int(sr),
        duration_s=round(dur_s, 3),
        drums_excluded=True,
        median_bpm=round(med_bpm, 2),
        beats_per_bar=4,
        beat_times_s=[round(float(x), 4) for x in beat_times],
        downbeat_times_s=[round(float(x), 4) for x in downbeat_times],
        sections=sections,
        bars=final_bars,
        forbidden_imports_loaded=forbidden_loaded,
    )
