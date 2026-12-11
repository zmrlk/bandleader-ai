"""CC0 and CC-BY-4.0 orchestral, saxophone, and Big Band SFZ renderers.

Loads acoustic multi-samples from `soundfonts/sfz/` relative to the repository root:
  - MTG Solo Saxophones (CC-BY-4.0, attribution in NOTICE): alto, tenor, baritone (`p`/`m`/`f`, rr1)
    plus recorded breath samples (`noise_*.txt`) for expressive phrasing.
  - VSCO-2-CE (CC0-1.0 Public Domain): violin, viola, cello, trumpet (sus/stac/harmon),
    tenor trombone (sus/stac/vib), and F horn (sus/stac).
    Empirically verified Yamaha C3=60 octave convention (`midi = (oct + 2) * 12 + semitone`).
  - Shared CC0 room bus (`soundfonts/ir/jazz_club_cc0_ir.wav`) via `scipy.signal.fftconvolve`.

Reuses `sfz_engine._to_stereo_44k` and FFT resampling (`scipy.signal.resample`) for pitch
shifting to avoid linear-interpolation aliasing and LGPL `soxr` imports.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample, sosfilt

from bandleader.sfz_engine import _to_stereo_44k

SFZ_ROOT = Path(__file__).resolve().parents[2] / "soundfonts" / "sfz"
IR_ROOT = Path(__file__).resolve().parents[2] / "soundfonts" / "ir"
DEFAULT_ROOM_IR = IR_ROOT / "jazz_club_cc0_ir.wav"
MAX_TRANSPOSE_SEMITONES = 7.0

_NOTE_TO_SEMI = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
    "A#": 10, "Bb": 10, "B": 11,
}

_VSCO_VEL_RE = re.compile(r"_v(\d+)", re.IGNORECASE)
_VSCO_RR_RE = re.compile(r"_rr(\d+)", re.IGNORECASE)


def _pitch_shift_fft(stereo: np.ndarray, semitones: float) -> np.ndarray:
    """Band-limited FFT pitch shift via scipy.signal.resample (avoids linear-interp aliasing)."""
    if abs(semitones) < 1e-3 or stereo.shape[1] < 16:
        return stereo
    ratio = 2.0 ** (semitones / 12.0)
    n_out = max(16, int(round(stereo.shape[1] / ratio)))
    return resample(stereo, n_out, axis=1).astype(np.float32, copy=False)


def _trim_leading_silence(stereo: np.ndarray, sr: int, thresh_rel: float = 0.012, max_trim_s: float = 0.14) -> np.ndarray:
    peak = float(np.max(np.abs(stereo)))
    if peak < 1e-6:
        return stereo
    env = np.max(np.abs(stereo), axis=0)
    above = np.flatnonzero(env >= peak * thresh_rel)
    if len(above) == 0:
        return stereo
    cut = min(int(above[0]), int(max_trim_s * sr))
    cut = max(0, cut - int(0.004 * sr))
    return stereo[:, cut:]


def _loop_extend_sustain(stereo: np.ndarray, target_samples: int, sr: int) -> np.ndarray:
    """Extend a sustained sample using equal-power crossfade looping over its steady middle."""
    n = stereo.shape[1]
    if target_samples <= n:
        return stereo[:, :target_samples]

    l0 = int(n * 0.28)
    l1 = int(n * 0.72)
    xf = min(int(0.14 * sr), max(256, (l1 - l0) // 4))
    if l1 - l0 <= 2 * xf + 64:
        raise ValueError(f"Sample too short ({n} frames) for clean sustain crossfade looping.")

    body = stereo[:, l0:l1]
    step = body.shape[1] - xf
    out = np.zeros((2, target_samples), dtype=np.float32)
    first_end = min(l1, target_samples)
    out[:, :first_end] = stereo[:, :first_end]

    fade_in = np.sin(np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32))
    fade_out = np.cos(np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32))

    pos = l1 - xf
    while pos < target_samples:
        rem = target_samples - pos
        chunk = body[:, : min(body.shape[1], rem)]
        cl = chunk.shape[1]
        xf_len = min(xf, cl)
        out[:, pos : pos + xf_len] = out[:, pos : pos + xf_len] * fade_out[:xf_len] + chunk[:, :xf_len] * fade_in[:xf_len]
        if cl > xf_len:
            out[:, pos + xf_len : pos + cl] = chunk[:, xf_len:cl]
        pos += step
    return out


def _apply_pan_and_envelope(
    stereo: np.ndarray,
    hold_samples: int,
    sr: int,
    attack_s: float,
    release_s: float,
    pan: float,
    gain: float,
) -> np.ndarray:
    """Apply smooth attack/release shaping and constant-power stereo panning."""
    rel_n = max(64, int(release_s * sr))
    tot = min(stereo.shape[1], hold_samples + rel_n)
    seg = stereo[:, :tot].copy()

    att_n = min(int(attack_s * sr), max(1, tot // 3))
    if att_n > 4:
        seg[:, :att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float32)

    if tot > hold_samples:
        r_len = tot - hold_samples
        seg[:, hold_samples:tot] *= np.cos(np.linspace(0.0, 0.5 * np.pi, r_len, dtype=np.float32))
    elif tot > 128:
        tail = min(rel_n, tot // 3)
        seg[:, tot - tail : tot] *= np.cos(np.linspace(0.0, 0.5 * np.pi, tail, dtype=np.float32))

    angle = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * 0.25 * math.pi
    seg[0] *= math.cos(angle) * math.sqrt(2.0) * gain
    seg[1] *= math.sin(angle) * math.sqrt(2.0) * gain
    return seg


@dataclass(frozen=True)
class _MTGRegion:
    key: int
    sample_path: Path
    volume_db: float
    tune_cents: float


def _cubic_resample_phase(stereo: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Evaluate stereo audio along a fractional sample index trajectory using Catmull-Rom cubic interpolation."""
    n = stereo.shape[1]
    idx = np.clip(phase, 0.0, float(n - 1))
    i1 = np.floor(idx).astype(np.int64)
    t = (idx - i1).astype(np.float32)
    i0 = np.clip(i1 - 1, 0, n - 1)
    i2 = np.clip(i1 + 1, 0, n - 1)
    i3 = np.clip(i1 + 2, 0, n - 1)
    t2 = t * t
    t3 = t2 * t
    out = np.empty((2, len(phase)), dtype=np.float32)
    for ch in range(2):
        y0 = stereo[ch, i0]
        y1 = stereo[ch, i1]
        y2 = stereo[ch, i2]
        y3 = stereo[ch, i3]
        out[ch] = 0.5 * (
            (2.0 * y1)
            + (-y0 + y2) * t
            + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
            + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
        )
    return out


def _apply_sax_expression(
    stereo: np.ndarray,
    sr: int,
    scoop_cents: float = 0.0,
    scoop_s: float = 0.06,
    vibrato_cents: float = 0.0,
    vib_delay_s: float = 0.22,
    vib_hz: float = 5.1,
) -> np.ndarray:
    """Apply smooth jazz attack scoop and delayed downward-biased saxophone vibrato."""
    n = stereo.shape[1]
    if n < 256 or (abs(scoop_cents) < 0.5 and abs(vibrato_cents) < 0.5):
        return stereo
    t = np.arange(n, dtype=np.float64) / float(sr)
    cents = np.zeros(n, dtype=np.float64)
    if abs(scoop_cents) >= 0.5 and scoop_s > 0.005:
        cents += scoop_cents * np.exp(-t / (scoop_s * 0.42))
    amp_mod = np.ones(n, dtype=np.float32)
    if abs(vibrato_cents) >= 0.5 and n > int((vib_delay_s + 0.12) * sr):
        ramp = np.clip((t - vib_delay_s) / 0.22, 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * vib_hz * np.maximum(0.0, t - vib_delay_s)))
        cents -= vibrato_cents * ramp * lfo
        amp_mod = (1.0 - 0.09 * ramp * lfo).astype(np.float32)
    ratio = 2.0 ** (cents / 1200.0)
    phase = np.cumsum(ratio)
    phase -= phase[0]
    if phase[-1] >= n - 2:
        phase = phase * ((n - 2.0) / max(phase[-1], 1.0))
    return _cubic_resample_phase(stereo, phase) * amp_mod[None, :]


def _apply_dynamic_timbre(
    stereo: np.ndarray,
    sr: int,
    velocity: int,
    min_hz: float = 2500.0,
    max_hz: float = 8200.0,
    warm_drive: float = 0.0,
) -> np.ndarray:
    """Couple spectral brightness and subtle reed/brass saturation to note velocity."""
    if stereo.shape[1] < 32 or float(np.max(np.abs(stereo))) < 1e-6:
        return stereo
    v = max(0.0, min(1.0, (velocity - 1) / 126.0))
    fc = min(0.45 * sr, min_hz + (v ** 1.15) * (max_hz - min_hz))
    sos = butter(2, fc / (0.5 * sr), btype="lowpass", output="sos")
    out = sosfilt(sos, stereo, axis=1).astype(np.float32)
    if warm_drive > 0.0 and v > 0.55:
        drive = 1.0 + warm_drive * ((v - 0.55) / 0.45)
        peak = float(np.max(np.abs(out)))
        if peak > 1e-6:
            norm = out / peak
            out = (np.tanh(norm * drive) / math.tanh(drive) * peak).astype(np.float32)
    return out


class MTGSaxophone:
    """CC-BY-4.0 MTG Solo Saxophone renderer (alto, tenor, baritone) with calibration and expression."""

    _PREFIX = {"alto": "alt", "tenor": "ten", "baritone": "bar"}

    def __init__(self, variant: str = "tenor", sr: int = 44100) -> None:
        if variant not in self._PREFIX:
            raise ValueError(f"Unsupported MTG sax variant '{variant}'. Supported: {sorted(self._PREFIX)}")
        self.variant = variant
        self.sr = sr
        self.base_dir = SFZ_ROOT / "MTG.SoloSax" / "MTG Solo Saxophones"
        self.samples_dir = self.base_dir / "Samples"
        self.data_dir = self.base_dir / "Data"
        self._layers: dict[str, dict[int, _MTGRegion]] = {}
        self._breath_paths: list[Path] = []
        self._raw_cache: dict[Path, np.ndarray] = {}
        self._shifted_cache: dict[tuple[Path, int], np.ndarray] = {}
        self.rejected_out_of_range = 0
        self._load_mappings()

    def _load_mappings(self) -> None:
        pref = self._PREFIX[self.variant]
        for lay in ("p", "m", "f"):
            txt = self.data_dir / f"{pref}_{lay}_rr1.txt"
            if not txt.exists():
                continue
            mapping: dict[int, _MTGRegion] = {}
            for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "<region>" not in line or "sample=" not in line:
                    continue
                km = re.search(r"\bkey=(\d+)", line)
                sm = re.search(r"\bsample=([^\s]+)", line)
                if not km or not sm:
                    continue
                key = int(km.group(1))
                fname = sm.group(1).replace("$EXT", "flac")
                vm = re.search(r"\bvolume=([+-]?[\d.]+)", line)
                tm = re.search(r"\btune=([+-]?[\d.]+)", line)
                sp = self.samples_dir / fname
                if sp.exists():
                    mapping[key] = _MTGRegion(
                        key=key,
                        sample_path=sp,
                        volume_db=float(vm.group(1)) if vm else 0.0,
                        tune_cents=float(tm.group(1)) if tm else 0.0,
                    )
            if mapping:
                self._layers[lay] = mapping
        noise_txt = self.data_dir / f"noise_{pref}.txt"
        if noise_txt.exists():
            in_breath = False
            for line in noise_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "group_label=" in line:
                    in_breath = "group_label=breath" in line
                if in_breath and "<region>" in line and "sample=" in line:
                    sm = re.search(r"\bsample=([^\s]+)", line)
                    if sm:
                        bp = self.samples_dir / sm.group(1).replace("$EXT", "flac")
                        if bp.exists():
                            self._breath_paths.append(bp)
        if not self._layers:
            raise FileNotFoundError(f"Missing MTG.SoloSax ({self.variant}) samples in {self.base_dir}")

    def _get_shifted(self, path: Path, semitone_shift: float) -> np.ndarray:
        key = (path, int(round(semitone_shift * 100.0)))
        if key not in self._shifted_cache:
            if path not in self._raw_cache:
                y, sr_in = sf.read(str(path), dtype="float32")
                st = _to_stereo_44k(y, sr_in, self.sr)
                self._raw_cache[path] = _trim_leading_silence(st, self.sr, thresh_rel=0.015, max_trim_s=0.12)
            self._shifted_cache[key] = _pitch_shift_fft(self._raw_cache[path], semitone_shift)
        return self._shifted_cache[key]

    def _get_breath(self, idx: int) -> np.ndarray | None:
        if not self._breath_paths:
            return None
        path = self._breath_paths[idx % len(self._breath_paths)]
        if path not in self._raw_cache:
            y, sr_in = sf.read(str(path), dtype="float32")
            self._raw_cache[path] = _to_stereo_44k(y, sr_in, self.sr)
        return self._raw_cache[path]

    def _pick_region(self, midi_pitch: int, velocity: int) -> tuple[_MTGRegion, float] | None:
        if "f" in self._layers and velocity >= 92:
            lay = self._layers["f"]
        elif "m" in self._layers and velocity >= 64:
            lay = self._layers["m"]
        else:
            lay = self._layers.get("p") or next(iter(self._layers.values()))
        nearest_k = min(lay.keys(), key=lambda k: abs(k - midi_pitch))
        if abs(midi_pitch - nearest_k) > MAX_TRANSPOSE_SEMITONES:
            return None
        reg = lay[nearest_k]
        semitone_shift = (midi_pitch - reg.key) + (reg.tune_cents / 100.0)
        return reg, semitone_shift

    def render_instrument(
        self,
        inst: pretty_midi.Instrument,
        duration_s: float,
        *,
        expressive: bool = False,
        pan: float = 0.08,
        detune_cents: float = 0.0,
        seed: int = 0,
    ) -> np.ndarray:
        n_tot = max(1, int(round(duration_s * self.sr)))
        out = np.zeros((2, n_tot), dtype=np.float32)
        self.rejected_out_of_range = 0
        notes = sorted(inst.notes, key=lambda n: n.start)
        rng = np.random.default_rng(seed)

        prev_end = -10.0
        for i, note in enumerate(notes):
            if note.start < 0.0 or note.start >= duration_s or note.end <= note.start:
                continue
            picked = self._pick_region(int(note.pitch), int(note.velocity))
            if picked is None:
                self.rejected_out_of_range += 1
                continue
            reg, shift = picked
            shifted = self._get_shifted(reg.sample_path, shift + detune_cents / 100.0)

            dur_n = max(0.06, min(note.end - note.start, duration_s - note.start))
            gap_prev = note.start - prev_end
            is_legato = (i + 1 < len(notes)) and (notes[i + 1].start - note.end < 0.05)
            attack_s = 0.015 if dur_n < 0.25 else (0.026 if expressive else 0.036)
            release_s = 0.075 if is_legato else 0.135
            hold_samples = int(round(dur_n * self.sr))
            need = hold_samples + int(round(release_s * self.sr))

            extended = _loop_extend_sustain(shifted, need, self.sr)
            if expressive:
                scoop = -26.0 if (gap_prev > 0.25 and dur_n >= 0.28) else (-14.0 if note.velocity >= 96 and dur_n >= 0.35 else 0.0)
                vib = float(rng.uniform(13.0, 20.0)) if dur_n >= 0.45 else 0.0
                vib_hz = float(rng.uniform(4.8, 5.5))
                extended = _apply_sax_expression(
                    extended, self.sr, scoop_cents=scoop, scoop_s=0.055, vibrato_cents=vib, vib_delay_s=0.19, vib_hz=vib_hz
                )
                extended = _apply_dynamic_timbre(
                    extended, self.sr, int(note.velocity), min_hz=2600.0, max_hz=7900.0, warm_drive=1.25
                )

            vel_gain = 0.28 + 0.72 * ((max(1, min(127, note.velocity)) / 127.0) ** 1.25)
            cal_gain = vel_gain * (10.0 ** (reg.volume_db / 20.0)) * 0.72
            voiced = _apply_pan_and_envelope(extended, hold_samples, self.sr, attack_s, release_s, pan=pan, gain=cal_gain)

            s0 = int(round(note.start * self.sr))
            s1 = min(n_tot, s0 + voiced.shape[1])
            if s1 > s0:
                out[:, s0:s1] += voiced[:, : s1 - s0]

            if expressive and gap_prev > 0.32 and dur_n >= 0.22:
                breath = self._get_breath(i)
                if breath is not None:
                    b_len = min(breath.shape[1], int(0.18 * self.sr))
                    b_seg = _apply_pan_and_envelope(
                        breath[:, :b_len], max(32, b_len - int(0.04 * self.sr)), self.sr, 0.02, 0.04, pan=pan, gain=0.055 * vel_gain
                    )
                    b0 = max(0, s0 - int(0.075 * self.sr))
                    b1 = min(n_tot, b0 + b_seg.shape[1])
                    if b1 > b0:
                        out[:, b0:b1] += b_seg[:, : b1 - b0]
            prev_end = note.end

        if not expressive and np.max(np.abs(out)) > 1e-6:
            sos_lp = butter(2, 5800.0 / (0.5 * self.sr), btype="lowpass", output="sos")
            out = (0.72 * out + 0.28 * sosfilt(sos_lp, out, axis=1)).astype(np.float32)
        return out


@dataclass(frozen=True)
class _VSCOSample:
    midi_pitch: int
    vel_layer: int
    rr: int
    path: Path


class VSCOInstrument:
    """CC0-1.0 VSCO-2-CE multi-velocity orchestral and brass section renderer."""

    SECTION_PATHS: dict[str, tuple[str, float, float, float]] = {
        "violin": ("Strings/Violin Section/susVib", 0.110, 0.260, -0.35),
        "viola": ("Strings/Viola Section/susvib", 0.120, 0.280, -0.10),
        "cello": ("Strings/Cello Section/susvib", 0.110, 0.280, 0.30),
        "trumpet": ("Brass/Trumpet/susvib", 0.040, 0.140, 0.22),
        "trumpet_stac": ("Brass/Trumpet/stac", 0.008, 0.095, 0.22),
        "trumpet_harmon": ("Brass/Trumpet/harmonM-sus", 0.025, 0.140, 0.18),
        "trombone": ("Brass/Tenor Trombone/sus", 0.045, 0.160, 0.35),
        "trombone_stac": ("Brass/Tenor Trombone/stac", 0.010, 0.110, 0.35),
        "trombone_vib": ("Brass/Tenor Trombone/vib", 0.040, 0.160, 0.35),
        "horn_sus": ("Brass/F Horn/sus", 0.055, 0.180, -0.22),
        "horn_stac": ("Brass/F Horn/stac", 0.012, 0.120, -0.22),
        "tuba": ("Brass/Tuba/sus", 0.045, 0.170, 0.0),
        "tuba_stac": ("Brass/Tuba/stac", 0.012, 0.110, 0.0),
    }

    def __init__(self, section: str, sr: int = 44100) -> None:
        if section not in self.SECTION_PATHS:
            raise ValueError(f"Unknown VSCO section '{section}'. Valid: {sorted(self.SECTION_PATHS)}")
        self.section = section
        self.sr = sr
        rel, self.attack_s, self.release_s, self.default_pan = self.SECTION_PATHS[section]
        self.folder = SFZ_ROOT / "VSCO-2-CE" / rel
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Missing VSCO-2-CE directory: {self.folder}")

        self._samples: list[_VSCOSample] = []
        self._raw_cache: dict[Path, np.ndarray] = {}
        self._shifted_cache: dict[tuple[Path, int], np.ndarray] = {}
        self._rr_counter: dict[int, int] = {}
        self.rejected_out_of_range = 0
        self._scan_samples()

    def _scan_samples(self) -> None:
        for wav in sorted(self.folder.glob("*.wav")):
            stem = wav.stem
            pitch: int | None = None
            for tok in stem.split("_"):
                m = re.fullmatch(r"([A-G][#b]?)(-?\d+)", tok)
                if m:
                    nm = m.group(1)[0].upper() + m.group(1)[1:]
                    octv = int(m.group(2))
                    if nm in _NOTE_TO_SEMI:
                        pitch = (octv + 2) * 12 + _NOTE_TO_SEMI[nm]
                        break
            if pitch is None:
                continue
            vm = _VSCO_VEL_RE.search(stem)
            rm = _VSCO_RR_RE.search(stem)
            self._samples.append(
                _VSCOSample(
                    midi_pitch=pitch,
                    vel_layer=int(vm.group(1)) if vm else 1,
                    rr=int(rm.group(1)) if rm else 1,
                    path=wav,
                )
            )
        if not self._samples:
            raise FileNotFoundError(f"No recognized WAV samples in {self.folder}")
        self._max_vel_layer = max(s.vel_layer for s in self._samples)

    def _get_shifted(self, path: Path, semitones: float) -> np.ndarray:
        key = (path, int(round(semitones * 100.0)))
        if key not in self._shifted_cache:
            if path not in self._raw_cache:
                y, sr_in = sf.read(str(path), dtype="float32")
                st = _to_stereo_44k(y, sr_in, self.sr)
                self._raw_cache[path] = _trim_leading_silence(st, self.sr, thresh_rel=0.010, max_trim_s=0.14)
            self._shifted_cache[key] = _pitch_shift_fft(self._raw_cache[path], semitones)
        return self._shifted_cache[key]

    def _pick_sample(self, midi_pitch: int, velocity: int) -> tuple[_VSCOSample, float] | None:
        best_dist = min(abs(s.midi_pitch - midi_pitch) for s in self._samples)
        if best_dist > MAX_TRANSPOSE_SEMITONES:
            return None
        v_norm = max(0.0, min(1.0, (velocity - 1) / 126.0))
        target_v = 1 + int(round(v_norm * (self._max_vel_layer - 1)))

        at_pitch = [s for s in self._samples if abs(s.midi_pitch - midi_pitch) <= best_dist + 1]
        best_v_dist = min(abs(s.vel_layer - target_v) for s in at_pitch)
        at_vel = [s for s in at_pitch if abs(s.vel_layer - target_v) == best_v_dist]
        min_p = min(abs(s.midi_pitch - midi_pitch) for s in at_vel)
        cands = [s for s in at_vel if abs(s.midi_pitch - midi_pitch) == min_p]

        cnt = self._rr_counter.get(midi_pitch, 0)
        self._rr_counter[midi_pitch] = cnt + 1
        chosen = cands[cnt % len(cands)]
        return chosen, float(midi_pitch - chosen.midi_pitch)

    def render_instrument(
        self,
        inst: pretty_midi.Instrument,
        duration_s: float,
        gain_scale: float = 0.65,
        *,
        pan_override: float | None = None,
        detune_cents: float = 0.0,
        dynamic_timbre: bool = False,
        timing_jitter_s: float = 0.0,
        seed: int = 0,
    ) -> np.ndarray:
        n_tot = max(1, int(round(duration_s * self.sr)))
        out = np.zeros((2, n_tot), dtype=np.float32)
        self.rejected_out_of_range = 0
        is_stac = self.section.endswith("_stac")
        pan = self.default_pan if pan_override is None else pan_override
        rng = np.random.default_rng(seed)

        for note in sorted(inst.notes, key=lambda n: n.start):
            if note.start < 0.0 or note.start >= duration_s or note.end <= note.start:
                continue
            picked = self._pick_sample(int(note.pitch), int(note.velocity))
            if picked is None:
                self.rejected_out_of_range += 1
                continue
            samp, shift = picked
            shifted = self._get_shifted(samp.path, shift + detune_cents / 100.0)

            dur_n = max(0.04, min(note.end - note.start, duration_s - note.start))
            hold_samples = int(round(dur_n * self.sr))
            att_s = min(self.attack_s, dur_n * 0.35)
            rel_s = self.release_s
            need = hold_samples + int(round(rel_s * self.sr))
            extended = shifted[:, : min(shifted.shape[1], need)] if is_stac else _loop_extend_sustain(shifted, need, self.sr)
            if dynamic_timbre:
                extended = _apply_dynamic_timbre(
                    extended, self.sr, int(note.velocity), min_hz=2300.0, max_hz=9200.0, warm_drive=1.15
                )

            vel_gain = (0.24 + 0.76 * ((max(1, min(127, note.velocity)) / 127.0) ** 1.25)) * gain_scale
            voiced = _apply_pan_and_envelope(extended, hold_samples, self.sr, att_s, rel_s, pan=pan, gain=vel_gain)

            jitter = float(rng.uniform(-timing_jitter_s, timing_jitter_s)) if timing_jitter_s > 0.0 else 0.0
            s0 = max(0, int(round((note.start + jitter) * self.sr)))
            s1 = min(n_tot, s0 + voiced.shape[1])
            if s1 > s0:
                out[:, s0:s1] += voiced[:, : s1 - s0]
        return out


class StringEnsemble:
    """Three-section CC0 string ensemble (Cello < 55, Viola 55..65, Violin >= 66 with blend overlap)."""

    def __init__(self, sr: int = 44100) -> None:
        self.sr = sr
        self.cello = VSCOInstrument("cello", sr=sr)
        self.viola = VSCOInstrument("viola", sr=sr)
        self.violin = VSCOInstrument("violin", sr=sr)

    def render_instrument(self, inst: pretty_midi.Instrument, duration_s: float) -> np.ndarray:
        c_inst = pretty_midi.Instrument(42, name="Cello")
        va_inst = pretty_midi.Instrument(41, name="Viola")
        vn_inst = pretty_midi.Instrument(40, name="Violin")
        for n in inst.notes:
            if n.pitch < 55:
                c_inst.notes.append(n)
            elif n.pitch < 66:
                va_inst.notes.append(n)
                if n.pitch <= 59:
                    c_inst.notes.append(pretty_midi.Note(int(n.velocity * 0.75), n.pitch, n.start, n.end))
            else:
                vn_inst.notes.append(n)
                if n.pitch <= 70:
                    va_inst.notes.append(pretty_midi.Note(int(n.velocity * 0.65), n.pitch, n.start, n.end))

        y = self.cello.render_instrument(c_inst, duration_s, gain_scale=0.58)
        y += self.viola.render_instrument(va_inst, duration_s, gain_scale=0.52)
        y += self.violin.render_instrument(vn_inst, duration_s, gain_scale=0.58)
        return y


DEFAULT_ROOM_WET: dict[str, float] = {
    "bass": 0.04,
    "drums": 0.11,
    "piano": 0.14,
    "sax": 0.19,
    "saxes": 0.21,
    "brass": 0.24,
    "strings": 0.27,
}


def apply_room_bus(
    stems: dict[str, np.ndarray],
    sr: int = 44100,
    wet_map: dict[str, float] | None = None,
    ir_path: Path | None = None,
    highpass_hz: float = 160.0,
) -> np.ndarray:
    """Glue dry instrument stems in one shared CC0 hall impulse response using BSD scipy fftconvolve."""
    if not stems:
        raise ValueError("apply_room_bus requires at least one stereo stem.")
    shapes = {arr.shape for arr in stems.values()}
    if len(shapes) != 1:
        raise ValueError(f"All stems must share identical stereo shape, got: {shapes}")
    shape = next(iter(shapes))
    if len(shape) != 2 or shape[0] != 2 or shape[1] < 1:
        raise ValueError(f"Expected (2, N) stereo stems, got shape {shape}")

    ir_file = DEFAULT_ROOM_IR if ir_path is None else Path(ir_path)
    if not ir_file.is_file():
        raise FileNotFoundError(f"Missing CC0 room impulse response: {ir_file}")
    ir_raw, ir_sr = sf.read(str(ir_file), dtype="float32")
    ir = _to_stereo_44k(ir_raw, ir_sr, sr)
    ir_energy = float(np.sqrt(np.mean(np.sum(ir.astype(np.float64) ** 2, axis=1))))
    if ir_energy < 1e-6:
        raise ValueError(f"Impulse response is silent: {ir_file}")
    ir = (ir / (ir_energy * 2.2)).astype(np.float32)

    sends = DEFAULT_ROOM_WET if wet_map is None else wet_map
    dry_sum = np.zeros(shape, dtype=np.float32)
    wet_in = np.zeros(shape, dtype=np.float32)
    for name, arr in stems.items():
        dry_sum += arr
        w = float(sends.get(name, 0.16))
        if w > 0.0:
            wet_in += arr * w

    if float(np.max(np.abs(wet_in))) > 1e-7:
        if highpass_hz > 10.0:
            sos_hp = butter(2, highpass_hz / (0.5 * sr), btype="highpass", output="sos")
            wet_in = sosfilt(sos_hp, wet_in, axis=1).astype(np.float32)
        wet_out = np.empty(shape, dtype=np.float32)
        for ch in range(2):
            wet_out[ch] = fftconvolve(wet_in[ch], ir[ch], mode="full")[: shape[1]].astype(np.float32)
        return (dry_sum + wet_out).astype(np.float32)
    return dry_sum
