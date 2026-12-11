"""Multi-Kit CC0 SFZ Percussion Renderer (Pure Python + NumPy/SciPy + soundfile).

Renders `DrumHit` streams using real multi-velocity, round-robin CC0 samples
already on disk (`karoryfer.big-rusty-drums`, `karoryfer.frankensnare`,
`VSCO-2-CE/Percussion`) through a shared CC0 stereo convolution room bus
(`soundfonts/ir/jazz_club_cc0_ir.wav`) with 4x oversampled true-peak control.

License hygiene:
  - 100% CC0 1.0 samples & IR + BSD SciPy/NumPy + soundfile.
  - ZERO `soxr`, `pedalboard`, `fluidsynth`, `basic_pitch`, `librosa`.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from bandleader.drum_director.ear_v2 import check_forbidden_imports
from bandleader.drum_director.rudiment_engine import DrumHit

REPO_ROOT = Path(__file__).resolve().parents[3]
SFZ_ROOT = REPO_ROOT / "soundfonts" / "sfz"
DEFAULT_IR_PATH = REPO_ROOT / "soundfonts" / "ir" / "jazz_club_cc0_ir.wav"

_DYN_RANK: dict[str, int] = {"ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8}


@dataclass(frozen=True)
class VoiceSpec:
    folder: Path
    glob_pattern: str
    pan: float = 0.0
    gain: float = 1.0
    pitch_ratio: float = 1.0
    hpf_hz: float = 0.0
    max_dur_s: float = 0.0


def _default_voice_specs(sfz_root: Path = SFZ_ROOT) -> dict[str, VoiceSpec]:
    virt = sfz_root / "virtuosity_drums" / "Samples"
    rusty = sfz_root / "karoryfer.big-rusty-drums" / "Samples"
    franken = sfz_root / "karoryfer.frankensnare" / "Samples"
    vsco = sfz_root / "VSCO-2-CE" / "Percussion"

    return {
        # Tight, punchy studio kit from Virtuosity Drums (close mics + crisp overheads).
        "kick": VoiceSpec(virt / "kickmic" / "kick", "kickmic_kick_snoff_vl*_rr*.flac", pan=0.0, gain=1.28, max_dur_s=0.45),
        "snare_center": VoiceSpec(virt / "snaremic" / "snare", "snaremic_snare_center_vl*.flac", pan=-0.03, gain=1.18, hpf_hz=90.0, max_dur_s=0.35),
        "snare_ghost": VoiceSpec(virt / "snaremic" / "snare", "snaremic_snare_offcenter_vl*.flac", pan=-0.03, gain=0.68, hpf_hz=120.0, max_dur_s=0.22),
        "snare_rim": VoiceSpec(virt / "snaremic" / "snare", "snaremic_snare_rimshot_vl*.flac", pan=-0.03, gain=1.28, hpf_hz=110.0, max_dur_s=0.38),
        "snare_sidestick": VoiceSpec(virt / "snaremic" / "snare", "snaremic_snare_crossstick_vl*.flac", pan=-0.04, gain=0.95, hpf_hz=180.0, max_dur_s=0.20),
        "hh_tc": VoiceSpec(virt / "oh" / "hh", "oh_hh_closed_vl*_rr*.flac", pan=-0.26, gain=0.60, hpf_hz=500.0, max_dur_s=0.18),
        "hh_cl": VoiceSpec(virt / "oh" / "hh", "oh_hh_34_vl*_rr*.flac", pan=-0.26, gain=0.64, hpf_hz=450.0, max_dur_s=0.24),
        "hh_open": VoiceSpec(virt / "oh" / "hh", "oh_hh_open_vl*_rr*.flac", pan=-0.26, gain=0.68, hpf_hz=350.0, max_dur_s=1.05),
        "hh_chik": VoiceSpec(virt / "oh" / "hh", "oh_hh_pedal_vl*_rr*.flac", pan=-0.26, gain=0.62, hpf_hz=500.0, max_dur_s=0.16),
        "crash": VoiceSpec(virt / "oh" / "crash", "oh_crash_crash_vl*_rr*.flac", pan=0.32, gain=0.82, hpf_hz=260.0),
        "ride": VoiceSpec(virt / "oh" / "ride", "oh_ride_ride_vl*_rr*.flac", pan=0.24, gain=0.62, hpf_hz=350.0),
        "tom_1": VoiceSpec(virt / "oh" / "htom", "oh_htom_center_vl*.flac", pan=-0.35, gain=1.05, pitch_ratio=1.12, max_dur_s=0.45),
        "tom_2": VoiceSpec(virt / "oh" / "htom", "oh_htom_center_vl*.flac", pan=-0.10, gain=1.05, pitch_ratio=0.96, max_dur_s=0.50),
        "tom_3": VoiceSpec(virt / "oh" / "ltom", "oh_ltom_center_vl*.flac", pan=0.16, gain=1.08, pitch_ratio=1.04, max_dur_s=0.55),
        "tom_4": VoiceSpec(virt / "oh" / "ltom", "oh_ltom_center_vl*.flac", pan=0.38, gain=1.12, pitch_ratio=0.88, max_dur_s=0.62),
        # High-tension DCI battery voices (tight Kevlar crack, pitched quads L->R, 5 tonal basses).
        "marching_snare": VoiceSpec(
            franken / "10_basic" / "top", "*.flac", pan=0.0, gain=1.20, pitch_ratio=1.24, hpf_hz=185.0, max_dur_s=0.24
        ),
        "marching_rim": VoiceSpec(
            franken / "14a_rimshot" / "top", "*.flac", pan=0.0, gain=1.34, pitch_ratio=1.20, hpf_hz=195.0, max_dur_s=0.30
        ),
        "marching_roll": VoiceSpec(
            vsco, "Snare2-rollSN_v*_rr*.wav", pan=0.0, gain=1.08, pitch_ratio=1.16, hpf_hz=170.0, max_dur_s=1.25
        ),
        "quad_1": VoiceSpec(virt / "oh" / "htom", "oh_htom_center_vl*.flac", pan=-0.55, gain=1.12, pitch_ratio=1.34, hpf_hz=130.0, max_dur_s=0.34),
        "quad_2": VoiceSpec(virt / "oh" / "htom", "oh_htom_center_vl*.flac", pan=-0.20, gain=1.12, pitch_ratio=1.16, hpf_hz=110.0, max_dur_s=0.38),
        "quad_3": VoiceSpec(virt / "oh" / "ltom", "oh_ltom_center_vl*.flac", pan=0.20, gain=1.14, pitch_ratio=1.08, hpf_hz=90.0, max_dur_s=0.42),
        "quad_4": VoiceSpec(rusty / "tom_22" / "center" / "cl", "*.flac", pan=0.55, gain=1.12, pitch_ratio=0.98, hpf_hz=75.0, max_dur_s=0.48),
        "mbass_1": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=-0.45, gain=1.08, pitch_ratio=1.65, max_dur_s=0.32),
        "mbass_2": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=-0.22, gain=1.12, pitch_ratio=1.38, max_dur_s=0.38),
        "mbass_3": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=0.00, gain=1.16, pitch_ratio=1.16, max_dur_s=0.45),
        "mbass_4": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=0.22, gain=1.20, pitch_ratio=0.96, max_dur_s=0.58),
        "mbass_5": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=0.45, gain=1.28, pitch_ratio=0.78, max_dur_s=0.75),
        # Orchestral / Stadium percussion.
        "concert_bd": VoiceSpec(vsco, "BDrumNewhit_v*_rr*_Sum.wav", pan=0.0, gain=1.26),
        "piatti": VoiceSpec(vsco, "cymbal-crash1_*_rr*.wav", pan=0.18, gain=0.84, hpf_hz=250.0),
        "sus_cymb_short": VoiceSpec(vsco, "susCymb1-cresc-Short_v1.wav", pan=-0.18, gain=0.80, hpf_hz=220.0),
        "sus_cymb_med": VoiceSpec(vsco, "susCymb1-cresc-Median_v1.wav", pan=-0.18, gain=0.84, hpf_hz=220.0),
        "bell_tree": VoiceSpec(vsco, "BellTree_Stroke*_v1_Sum.wav", pan=0.12, gain=0.78, hpf_hz=500.0),
    }


def _parse_vel_rr(path: Path) -> tuple[int, int]:
    name = path.stem.lower()
    m = re.search(r"vl(\d+)_rr(\d+)", name)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"vl(\d+)", name)
    if m:
        return int(m.group(1)), 1
    m = re.search(r"_v(\d+)_rr(\d+)", name)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"_v(\d+)", name)
    if m:
        return int(m.group(1)), 1
    m = re.search(r"_(ppp|pp|mp|mf|fff|ff|p|f)_rr(\d+)", name)
    if m:
        return _DYN_RANK[m.group(1)], int(m.group(2))
    m = re.search(r"stroke(\d+)", name)
    if m:
        return 1, int(m.group(1))
    return 1, 1


def _resample_to_sr(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    g = math.gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def _pitch_shift_resample(audio: np.ndarray, ratio: float) -> np.ndarray:
    """Clean polyphase pitch shift (ratio > 1 = higher pitch, tighter transient)."""
    if abs(ratio - 1.0) < 1e-3:
        return audio
    up = 100
    down = max(25, int(round(100.0 * ratio)))
    g = math.gcd(up, down)
    return resample_poly(audio, up // g, down // g, axis=0).astype(np.float32)


class MultiKitPercussionRenderer:
    """Pure-Python CC0 multi-velocity + round-robin percussion renderer."""

    def __init__(
        self,
        sr: int = 44100,
        sfz_root: Path = SFZ_ROOT,
        ir_path: Path = DEFAULT_IR_PATH,
    ) -> None:
        self.sr = int(sr)
        self.sfz_root = sfz_root
        self.ir_path = ir_path
        self.specs = _default_voice_specs(sfz_root)
        # Voice -> sorted list of (vel_rank, list[Path])
        self._index: dict[str, list[tuple[int, list[Path]]]] = {}
        self._sample_cache: dict[tuple[str, Path], np.ndarray] = {}
        self._rr_cursor: dict[tuple[str, int], int] = {}
        self._ir_stereo: np.ndarray | None = None

    def verify_voices_available(self, voices: set[str] | None = None) -> dict[str, int]:
        """Fail closed if any required CC0 sample folder or file pool is missing."""
        targets = sorted(voices) if voices is not None else sorted(self.specs.keys())
        counts: dict[str, int] = {}
        for v in targets:
            if v not in self.specs:
                raise ValueError(f"Unknown percussion voice: '{v}'")
            layers = self._load_voice_index(v)
            total = sum(len(paths) for _, paths in layers)
            if total == 0:
                raise FileNotFoundError(
                    f"No samples found for voice '{v}' under {self.specs[v].folder} ({self.specs[v].glob_pattern})"
                )
            counts[v] = total
        return counts

    def _load_voice_index(self, voice: str) -> list[tuple[int, list[Path]]]:
        if voice in self._index:
            return self._index[voice]
        spec = self.specs[voice]
        if not spec.folder.is_dir():
            raise FileNotFoundError(f"Missing sample directory for '{voice}': {spec.folder}")
        files = sorted(spec.folder.glob(spec.glob_pattern))
        if not files:
            raise FileNotFoundError(
                f"No files matching '{spec.glob_pattern}' for '{voice}' in {spec.folder}"
            )
        grouped: dict[int, list[tuple[int, Path]]] = {}
        for f in files:
            vr, rr = _parse_vel_rr(f)
            grouped.setdefault(vr, []).append((rr, f))
        layers = [
            (vr, [p for _, p in sorted(items, key=lambda x: x[0])])
            for vr, items in sorted(grouped.items(), key=lambda x: x[0])
        ]
        self._index[voice] = layers
        return layers

    def _get_audio(self, voice: str, path: Path) -> np.ndarray:
        key = (voice, path)
        if key in self._sample_cache:
            return self._sample_cache[key]
        spec = self.specs[voice]
        data, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
        if int(sr_in) != self.sr:
            data = _resample_to_sr(data, int(sr_in), self.sr)
        if abs(spec.pitch_ratio - 1.0) >= 1e-3:
            data = _pitch_shift_resample(data, spec.pitch_ratio)
        if spec.hpf_hz > 0.0:
            sos = butter(2, spec.hpf_hz / (0.5 * self.sr), btype="highpass", output="sos")
            data = sosfilt(sos, data, axis=0).astype(np.float32)
        if spec.max_dur_s > 0.0:
            max_n = int(round(spec.max_dur_s * self.sr))
            if data.shape[0] > max_n:
                data = data[:max_n].copy()
                fade = min(int(0.035 * self.sr), max_n // 3)
                if fade > 1:
                    ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
                    data[-fade:] *= ramp
        # Normalize to mono-centered or stereo 2-channel array before panning.
        if data.shape[1] == 1:
            mono = data[:, 0]
            angle = (spec.pan + 1.0) * 0.25 * math.pi
            stereo = np.stack([mono * math.cos(angle), mono * math.sin(angle)], axis=-1).astype(np.float32)
        else:
            stereo = data[:, :2].copy()
            if abs(spec.pan) > 1e-3:
                l_gain = math.cos((spec.pan + 1.0) * 0.25 * math.pi) * math.sqrt(2.0)
                r_gain = math.sin((spec.pan + 1.0) * 0.25 * math.pi) * math.sqrt(2.0)
                stereo[:, 0] *= l_gain
                stereo[:, 1] *= r_gain
        self._sample_cache[key] = stereo
        return stereo

    def _pick_sample(self, voice: str, velocity: float) -> np.ndarray:
        layers = self._load_voice_index(voice)
        # Map velocity [0.08..1.0] smoothly across available velocity layers.
        v_norm = max(0.0, min(1.0, (velocity - 0.08) / 0.92))
        layer_idx = min(len(layers) - 1, int(round(v_norm * (len(layers) - 1))))
        vel_rank, paths = layers[layer_idx]
        cur = self._rr_cursor.get((voice, vel_rank), 0)
        chosen = paths[cur % len(paths)]
        self._rr_cursor[(voice, vel_rank)] = cur + 1
        return self._get_audio(voice, chosen)

    def _apply_room_bus(self, dry: np.ndarray, wet_mix: float = 0.20) -> np.ndarray:
        if wet_mix <= 0.0 or not self.ir_path.is_file():
            return dry
        if self._ir_stereo is None:
            ir, ir_sr = sf.read(str(self.ir_path), dtype="float32", always_2d=True)
            if int(ir_sr) != self.sr:
                ir = _resample_to_sr(ir, int(ir_sr), self.sr)
            if ir.shape[1] == 1:
                ir = np.repeat(ir, 2, axis=1)
            # Energy-normalize IR so wet mix stays level-consistent.
            ir_norm = float(np.sqrt(np.mean(np.sum(np.square(ir[:, :2], dtype=np.float64), axis=0))))
            if ir_norm > 1e-6:
                ir = (ir[:, :2] / ir_norm) * 0.45
            self._ir_stereo = ir.astype(np.float32)

        n = dry.shape[0]
        wet_l = fftconvolve(dry[:, 0], self._ir_stereo[:, 0], mode="full")[:n]
        wet_r = fftconvolve(dry[:, 1], self._ir_stereo[:, 1], mode="full")[:n]
        wet = np.stack([wet_l, wet_r], axis=-1).astype(np.float32)
        return (dry + wet_mix * wet).astype(np.float32)

    def render_hits(
        self,
        hits: list[DrumHit],
        duration_s: float,
        room_wet: float = 0.20,
        target_dbtp: float = -1.6,
    ) -> np.ndarray:
        """Render DrumHit stream into stereo float32 PCM (exact length duration_s)."""
        n_samples = int(round(duration_s * self.sr))
        if n_samples <= 0:
            raise ValueError(f"Invalid render duration: {duration_s}")
        out = np.zeros((n_samples, 2), dtype=np.float64)
        if not hits:
            return out.astype(np.float32)

        ordered = sorted(hits, key=lambda h: h.time_s)
        # Precompute next hi-hat choke timestamp for any open hi-hat strike.
        hh_close_times = [h.time_s for h in ordered if h.voice in ("hh_tc", "hh_cl", "hh_chik")]
        close_idx = 0

        for h in ordered:
            if h.voice not in self.specs:
                raise ValueError(f"Unknown drum voice '{h.voice}' in DrumHit.")
            spec = self.specs[h.voice]
            clip = self._pick_sample(h.voice, h.velocity)
            start = int(round(h.time_s * self.sr))
            if start >= n_samples:
                continue

            # Choke ringing open hi-hat cleanly when a closed/foot-chick strike arrives.
            if h.voice == "hh_open" and hh_close_times:
                while close_idx < len(hh_close_times) and hh_close_times[close_idx] <= h.time_s + 0.005:
                    close_idx += 1
                if close_idx < len(hh_close_times):
                    dt_close = hh_close_times[close_idx] - h.time_s
                    max_len = int(round((dt_close + 0.015) * self.sr))
                    if 0 < max_len < clip.shape[0]:
                        clip = clip[:max_len].copy()
                        fade = min(int(0.015 * self.sr), max_len)
                        if fade > 1:
                            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]

            gain = spec.gain * (0.25 + 0.85 * (h.velocity ** 1.35))
            end = min(n_samples, start + clip.shape[0])
            seg_len = end - start
            if seg_len > 0:
                out[start:end] += clip[:seg_len].astype(np.float64) * gain

        rendered = self._apply_room_bus(out.astype(np.float32), wet_mix=room_wet)
        rendered = _apply_drum_bus_punch(rendered, sr=self.sr)
        rendered = limit_true_peak(rendered, target_dbtp=target_dbtp)

        forbidden = check_forbidden_imports()
        if forbidden:
            raise RuntimeError(f"Forbidden modules loaded during SFZ percussion render: {forbidden}")
        return rendered


def _apply_drum_bus_punch(audio: np.ndarray, sr: int) -> np.ndarray:
    """Pure-NumPy drum bus glue compression + parallel saturation so verses punch cleanly.

    Tames extreme stacked climax transients locally instead of forcing a global -12 dB
    peak attenuation across quiet verse pockets.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0 or float(np.max(np.abs(arr))) <= 1e-6:
        return arr.astype(np.float32)

    # Frame-level RMS envelope (5 ms hop) with fast attack / musical release.
    hop = max(64, int(round(0.005 * sr)))
    n = arr.shape[0]
    n_frames = (n + hop - 1) // hop
    pad = n_frames * hop - n
    mono_sq = np.mean(np.square(arr), axis=1)
    if pad > 0:
        mono_sq = np.pad(mono_sq, (0, pad))
    frame_rms = np.sqrt(np.mean(mono_sq.reshape(n_frames, hop), axis=1) + 1e-12)

    # Smooth envelope: ~10 ms attack, ~85 ms release.
    alpha_atk = math.exp(-hop / (0.010 * sr))
    alpha_rel = math.exp(-hop / (0.085 * sr))
    env = np.empty_like(frame_rms)
    cur = frame_rms[0]
    for i, x in enumerate(frame_rms):
        a = alpha_atk if x > cur else alpha_rel
        cur = a * cur + (1.0 - a) * x
        env[i] = cur

    # Normalize pre-comp working level around active 90th-percentile RMS so compression behaves consistently.
    active = env[env > 1e-4]
    ref_rms = float(np.percentile(active, 90)) if active.size > 0 else 0.1
    pre_gain = 0.22 / max(ref_rms, 1e-4)
    arr_work = arr * pre_gain
    env_work = env * pre_gain

    # 3.2:1 bus compression above -14 dBFS (~0.20 linear).
    thresh = 0.20
    ratio = 3.2
    gain_frames = np.ones_like(env_work)
    over = env_work > thresh
    gain_frames[over] = (thresh * ((env_work[over] / thresh) ** (1.0 / ratio))) / env_work[over]
    gain_sample = np.repeat(gain_frames, hop)[:n, None]
    comp = arr_work * gain_sample

    # Parallel saturation (30% warm drive) for snare crack and bass-drum weight.
    sat = np.tanh(comp * 2.1) / 1.65
    blended = 0.70 * comp + 0.30 * sat
    # Subtle studio smile EQ: sub-kick punch (<110 Hz) + snare/cymbal snap (>2.8 kHz).
    sos_low = butter(2, 110.0 / (0.5 * sr), btype="lowpass", output="sos")
    sos_hi = butter(2, 2800.0 / (0.5 * sr), btype="highpass", output="sos")
    blended = blended + 0.22 * sosfilt(sos_low, blended, axis=0) + 0.16 * sosfilt(sos_hi, blended, axis=0)
    return blended.astype(np.float32)


def measure_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure true peak (dBTP) using 4x polyphase oversampling (pure BSD SciPy)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -90.0
    up = resample_poly(arr, oversample, 1, axis=0)
    peak = float(np.max(np.abs(up)))
    if peak <= 1e-9:
        return -90.0
    return float(20.0 * math.log10(peak))


def limit_true_peak(audio: np.ndarray, target_dbtp: float = -1.6) -> np.ndarray:
    """Apply smooth soft-clip + exact 4x true-peak ceiling without pumping."""
    arr = np.asarray(audio, dtype=np.float64)
    # Soft saturation only above 0.85 linear to tame extreme stacked transients naturally.
    peak = float(np.max(np.abs(arr)))
    if peak > 0.85:
        arr = np.tanh(arr / 1.15) * 1.15
    cur_dbtp = measure_true_peak_dbtp(arr, oversample=4)
    if cur_dbtp > target_dbtp:
        scale = 10.0 ** ((target_dbtp - cur_dbtp) / 20.0)
        arr = arr * scale
    return arr.astype(np.float32)


def mix_drums_with_backing(
    backing_wav: Path,
    drums_audio: np.ndarray,
    sr: int,
    drums_gain_db: float = 0.0,
    target_dbtp: float = -1.5,
    auto_balance_rel_db: float | None = -1.5,
) -> np.ndarray:
    """Combine drumless backing WAV with synthesized drums at exact sample alignment.

    When `auto_balance_rel_db` is set (default -1.5 dB), active drum loudness (p85 of
    1-second RMS windows) is matched relative to active backing loudness before applying
    `drums_gain_db` trim, ensuring drums cut cleanly through full brass walls.
    """
    back, back_sr = sf.read(str(backing_wav), dtype="float32", always_2d=True)
    if int(back_sr) != sr:
        raise ValueError(f"Backing sample rate {back_sr} != drums {sr}")
    if back.shape[1] == 1:
        back = np.repeat(back, 2, axis=1)
    n = min(back.shape[0], drums_audio.shape[0])
    back_seg = back[:n, :2].astype(np.float64)
    drums_seg = drums_audio[:n, :2].astype(np.float64)

    auto_gain = 1.0
    if auto_balance_rel_db is not None and n >= sr:
        win = sr
        nw = n // win
        b_rms = np.sqrt(np.mean(np.square(back_seg[: nw * win].reshape(nw, win, 2)), axis=(1, 2)))
        d_rms = np.sqrt(np.mean(np.square(drums_seg[: nw * win].reshape(nw, win, 2)), axis=(1, 2)))
        b_act = b_rms[b_rms > 1e-3]
        d_act = d_rms[d_rms > 1e-3]
        if b_act.size > 0 and d_act.size > 0:
            b_ref = float(np.percentile(b_act, 85))
            d_ref = float(np.percentile(d_act, 85))
            target_d_rms = b_ref * (10.0 ** (auto_balance_rel_db / 20.0))
            auto_gain = float(np.clip(target_d_rms / max(d_ref, 1e-6), 0.35, 3.2))

    gain = auto_gain * (10.0 ** (drums_gain_db / 20.0))
    mixed = back_seg + drums_seg * gain
    return limit_true_peak(mixed, target_dbtp=target_dbtp)


def write_wav_24bit(path: Path, audio: np.ndarray, sr: int) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sr, subtype="PCM_24")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return path, h.hexdigest()
