"""Multi-Mic, Multi-Velocity, Round-Robin Studio SFZ Sampler (Pure Python/NumPy/SciPy, ZERO GPL/LGPL).

Renders:
  - `VirtuosityDrumKit` (Virtuosity Drums CC0 1.0, 5 synchronized studio mics, up to 16 vel, 4x RR, hi-hat choke)
  - `SwirlyBrushesKit` (Karoryfer Swirly Drums CC0 1.0, jazz brushes + continuous GM_BRUSH_STIR)
  - `MeatbassPizz` (Karoryfer Meatbass CC0 1.0, 4 vel x 4 RR, monophonic legato release + optional warm ballad sustain)
  - `SalamanderGrandPiano` (Salamander Grand V3 CC-BY 3.0, Yamaha C5, 16 vel + real CC64 sustain + resonant damper release)
  - `apply_cc0_room_ir` & `clean_master_bus` (pure NumPy/SciPy convolution & mastering — ZERO GPL Pedalboard!)
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy import signal

_DEFAULT_SOUNDFONTS_ROOT = Path(
    os.environ.get(
        "BANDLEADER_SOUNDFONTS_DIR",
        str(Path(__file__).resolve().parents[2] / "soundfonts"),
    )
)
DEFAULT_VIRTUOSITY_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/virtuosity_drums/Samples"
DEFAULT_SWIRLY_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/karoryfer.swirly-drums/Samples"
DEFAULT_MEATBASS_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/karoryfer.meatbass/Samples/pizz"
DEFAULT_ELECTRIC_BASS_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/karoryfer.black-and-blue-basses/Samples/babyblue/reg"
DEFAULT_SHINY_ELECTRIC_GTR_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/karoryfer.shinyguitar/Samples/electric"
DEFAULT_SALAMANDER_ROOT = _DEFAULT_SOUNDFONTS_ROOT / "sfz/SalamanderGrandPiano/Samples"
DEFAULT_CC0_IR = _DEFAULT_SOUNDFONTS_ROOT / "ir/jazz_club_cc0_ir.wav"

DRUM_MIC_PRESETS: dict[str, dict[str, float]] = {
    "intimate_ballad": {"oh": 0.95, "kickmic": 0.58, "snaremic": 0.45, "mid": 0.42, "room": 0.60},
    "vintage_70s_ballad": {"oh": 0.88, "kickmic": 0.78, "snaremic": 0.68, "mid": 0.36, "room": 0.44},
    "club_jazz": {"oh": 0.92, "kickmic": 0.72, "snaremic": 0.58, "mid": 0.38, "room": 0.48},
    "studio_punch": {"oh": 0.85, "kickmic": 0.92, "snaremic": 0.80, "mid": 0.32, "room": 0.35},
}

GM_TO_VIRTUOSITY: dict[int, tuple[str, str]] = {
    35: ("kick", "kick_snon"),
    36: ("kick", "kick_snon"),
    37: ("snare", "snare_crossstick"),
    38: ("snare", "snare_center"),
    39: ("snare", "snare_offcenter"),
    40: ("snare", "snare_rimshot"),
    41: ("ltom", "ltom_center"),
    42: ("hh", "hh_closed"),
    43: ("ltom", "ltom_center"),
    44: ("hh", "hh_pedal"),
    45: ("ltom", "ltom_offcenter"),
    46: ("hh", "hh_open"),
    47: ("htom", "htom_offcenter"),
    48: ("htom", "htom_center"),
    49: ("crash", "crash_crash"),
    50: ("htom", "htom_center"),
    51: ("ride", "ride_ride"),
    52: ("crash", "crash_sizzle"),
    53: ("ride", "ride_bell"),
    55: ("flatride", "flatride_crash"),
    57: ("crash", "crash_sizzle"),
    59: ("flatride", "flatride_ride"),
    22: ("hh", "hh_closed"),
    26: ("hh", "hh_half"),
    27: ("snare", "snare_buzz"),
    28: ("snare", "snare_flam"),
    29: ("hh", "hh_splash"),
}

DEFAULT_DRUM_MICS: dict[str, float] = {
    "oh": 0.92,
    "kickmic": 0.72,
    "snaremic": 0.58,
    "mid": 0.38,
    "room": 0.48,
}

_NOTE_NAME_TO_MIDI = {
    "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3, "e": 4,
    "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8, "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11,
}

GM_BRUSH_STIR = 30
SWIRLY_MAP: dict[int, tuple[str, str, bool]] = {
    30: ("snare_stir", "stir_dl", False),
    35: ("kick_buzz", "buzz_kick_with_snare_buzz_vl", False),
    36: ("kick_buzz", "buzz_kick_with_snare_buzz_vl", False),
    37: ("snare_edge", "snare_edge_vl", True),
    38: ("snare_main", "snare_hit_vl", True),
    39: ("snare_edge", "snare_edge_vl", True),
    40: ("snare_main", "snare_hit_vl", True),
    41: ("tom_floor", "tom_floor_vl", False),
    42: ("hat_closed", "hh_closed_vl", False),
    43: ("tom_floor", "tom_floor_vl", False),
    44: ("hat_foot", "hh_foot_vl", False),
    45: ("tom_mlow", "tom_mlow_vl", False),
    46: ("hat_open", "hh_open_vl", False),
    47: ("tom_mhi", "tom_mhi_vl", False),
    48: ("tom_mhi", "tom_mhi_vl", False),
    49: ("crash", "crash_vl", False),
    50: ("tom_mhi", "tom_mhi_vl", False),
    51: ("ride", "ride_vl", False),
    53: ("ride", "ride_vl", False),
    57: ("crash", "crash_vl", False),
    26: ("hat_half", "hh_half_vl", False),
}


def _to_stereo_44k(audio: np.ndarray, sr: int, target_sr: int = 44100) -> np.ndarray:
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    else:
        audio = audio.T
    if sr != target_sr:
        n_out = max(1, int(round(audio.shape[1] * target_sr / float(sr))))
        audio = signal.resample(audio, n_out, axis=1)
    return audio.astype(np.float32, copy=False)


class VirtuosityDrumKit:
    """Multi-mic, multi-velocity, round-robin sampler for Virtuosity Drums (CC0)."""

    def __init__(
        self,
        samples_root: Path = DEFAULT_VIRTUOSITY_ROOT,
        mic_mix: dict[str, float] | None = None,
        preset: str | None = None,
        sr: int = 44100,
    ) -> None:
        self.root = samples_root
        if mic_mix is not None:
            self.mic_mix = dict(mic_mix)
        elif preset is not None and preset in DRUM_MIC_PRESETS:
            self.mic_mix = dict(DRUM_MIC_PRESETS[preset])
        else:
            self.mic_mix = dict(DEFAULT_DRUM_MICS)
        self.sr = sr
        self._index: dict[tuple[str, str], list[tuple[int, list[str]]]] = {}
        self._audio_cache: dict[tuple[str, str, int, str], np.ndarray] = {}
        self._rr_counter: dict[tuple[str, str, int], int] = defaultdict(int)
        self._last_vl: dict[tuple[str, str], int] = {}
        self._scan_overheads()

    def _scan_overheads(self) -> None:
        oh_root = self.root / "oh"
        if not oh_root.exists():
            raise FileNotFoundError(f"Brak Virtuosity Drums w {self.root}")
        pat = re.compile(r"^oh_(.+?)_vl(\d+)(?:_(rr\d+))?\.flac$")
        pat_norr = re.compile(r"^oh_(.+?)_(rr\d+)\.flac$")
        grouped: dict[tuple[str, str], dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))

        for sub_dir in oh_root.iterdir():
            if not sub_dir.is_dir():
                continue
            for f in sorted(sub_dir.glob("*.flac")):
                m = pat.match(f.name)
                if m:
                    art, vl, rr = m.group(1), int(m.group(2)), m.group(3) or ""
                    grouped[(sub_dir.name, art)][vl].append(rr)
                else:
                    m2 = pat_norr.match(f.name)
                    if m2:
                        art, rr = m2.group(1), m2.group(2)
                        grouped[(sub_dir.name, art)][1].append(rr)

        for key, vl_map in grouped.items():
            self._index[key] = sorted((vl, sorted(rrs)) for vl, rrs in vl_map.items())

    def _load_multimic(self, sub: str, art: str, vl: int, rr: str) -> np.ndarray:
        cache_key = (sub, art, vl, rr)
        if cache_key in self._audio_cache:
            return self._audio_cache[cache_key]

        mixed: np.ndarray | None = None
        for mic, gain in self.mic_mix.items():
            if gain <= 0.0:
                continue
            if rr and vl == 1 and not (self.root / mic / sub / f"{mic}_{art}_vl1_{rr}.flac").exists():
                fname = f"{mic}_{art}_{rr}.flac"
            elif rr:
                fname = f"{mic}_{art}_vl{vl}_{rr}.flac"
            else:
                fname = f"{mic}_{art}_vl{vl}.flac"
            fpath = self.root / mic / sub / fname
            if not fpath.exists():
                continue
            y, sr = sf.read(str(fpath), dtype="float32")
            st = _to_stereo_44k(y, sr, self.sr) * float(gain)
            if mixed is None:
                mixed = st.copy()
            else:
                if st.shape[1] > mixed.shape[1]:
                    mixed = np.pad(mixed, ((0, 0), (0, st.shape[1] - mixed.shape[1])))
                elif st.shape[1] < mixed.shape[1]:
                    st = np.pad(st, ((0, 0), (0, mixed.shape[1] - st.shape[1])))
                mixed += st

        if mixed is None:
            mixed = np.zeros((2, 64), dtype=np.float32)
        else:
            pk_m = float(np.max(np.abs(mixed)))
            if pk_m > 1e-5:
                env_m = np.max(np.abs(mixed), axis=0)
                ab_m = np.flatnonzero(env_m >= 0.04 * pk_m)
                if len(ab_m) > 0:
                    cut_m = max(0, min(int(ab_m[0]) - int(0.0015 * self.sr), int(0.045 * self.sr)))
                    if cut_m > 0:
                        mixed = mixed[:, cut_m:]
        self._audio_cache[cache_key] = mixed
        return mixed

    def _pick_sample(self, pitch: int, velocity: int) -> tuple[np.ndarray, float]:
        if pitch == 38 and velocity < 42 and ("snare", "snare_offcenter") in self._index:
            sub, art = "snare", "snare_offcenter"
        elif pitch == 46 and velocity < 78 and ("hh", "hh_half") in self._index:
            sub, art = "hh", "hh_half"
        else:
            sub, art = GM_TO_VIRTUOSITY.get(pitch, ("snare", "snare_center"))

        layers = self._index.get((sub, art))
        if not layers:
            sub, art = "snare", "snare_center"
            layers = self._index[(sub, art)]

        v_norm = float(np.clip(velocity, 1, 127)) / 127.0
        n_layers = len(layers)
        idx = max(0, min(n_layers - 1, int(round((v_norm ** 1.05) * (n_layers - 1)))))

        vl, rrs = layers[idx]
        if len(rrs) == 1 and n_layers >= 6 and self._last_vl.get((sub, art)) == vl:
            alt_idx = idx - 1 if idx > 0 else idx + 1
            vl, rrs = layers[alt_idx]
        self._last_vl[(sub, art)] = vl

        rr_idx = self._rr_counter[(sub, art, vl)] % len(rrs)
        self._rr_counter[(sub, art, vl)] += 1
        rr = rrs[rr_idx]

        layer_center = (idx + 0.5) / float(n_layers)
        fine_gain = float(np.clip(0.55 + 0.55 * v_norm, 0.35, 1.15)) if n_layers <= 4 else float(np.clip(0.82 + 0.25 * (v_norm - layer_center + 0.5), 0.55, 1.12))
        # Virtuosity Drums has dedicated close mics for kick (`kickmic`) and snare (`snaremic`) but NO close hi-hat mic
        # (hi-hat is overhead-only, ~8 dB quieter than close-miked shells); compensate so studio hi-hats cut cleanly!
        if sub == "hh":
            fine_gain *= 2.85
        elif art == "snare_crossstick":
            fine_gain *= 1.85
        return self._load_multimic(sub, art, vl, rr), fine_gain

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        """Render drum MIDI track with real hi-hat choke groups."""
        out_len = int((total_dur_s + 4.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)
        notes = sorted(inst.notes, key=lambda n: n.start)
        hh_choke_times = [n.start for n in notes if n.pitch in (22, 42, 44)]

        for n in notes:
            start_i = int(round(n.start * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            wav, gain = self._pick_sample(n.pitch, n.velocity)
            seg = wav * gain

            if n.pitch in (26, 46):
                next_close = next((ct for ct in hh_choke_times if ct > n.start + 0.015), None)
                if next_close is not None:
                    cut_samps = int((next_close - n.start) * self.sr)
                    fade_samps = int(0.028 * self.sr)
                    if cut_samps < seg.shape[1]:
                        seg = seg[:, : min(seg.shape[1], cut_samps + fade_samps)].copy()
                        f_len = seg.shape[1] - cut_samps
                        if f_len > 0:
                            seg[:, cut_samps:] *= np.linspace(1.0, 0.0, f_len, dtype=np.float32)

            end_i = min(out_len, start_i + seg.shape[1])
            buf[:, start_i:end_i] += seg[:, : end_i - start_i]
        return buf


class SwirlyBrushesKit:
    """Real acoustic Jazz Brushes drum kit (Karoryfer Swirly Drums, CC0 1.0) with brush stir + choke."""

    def __init__(self, samples_root: Path = DEFAULT_SWIRLY_ROOT, sr: int = 44100) -> None:
        self.root = samples_root
        self.sr = sr
        self._index: dict[tuple[str, str], list[tuple[int, list[int]]]] = {}
        self._cache: dict[tuple[str, str, int, int, bool], np.ndarray] = {}
        self._rr: dict[tuple[str, str, int], int] = defaultdict(int)
        self._scan()

    def _scan(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Brak Swirly Drums w {self.root}")
        for sub, prefix, has_tb in set(SWIRLY_MAP.values()):
            d = self.root / sub
            if not d.exists():
                continue
            pat_str = (
                rf"^{re.escape(prefix)}(\d+)_rr(\d+)_top\.wav$"
                if has_tb
                else rf"^{re.escape(prefix)}(\d+)_rr(\d+)\.wav$"
            )
            pat = re.compile(pat_str)
            by_vl: dict[int, list[int]] = defaultdict(list)
            for f in sorted(d.glob("*.wav")):
                m = pat.match(f.name)
                if m:
                    by_vl[int(m.group(1))].append(int(m.group(2)))
            if by_vl:
                self._index[(sub, prefix)] = sorted((vl, sorted(rrs)) for vl, rrs in by_vl.items())

    def _load(self, sub: str, prefix: str, vl: int, rr: int, has_tb: bool) -> np.ndarray:
        key = (sub, prefix, vl, rr, has_tb)
        if key in self._cache:
            return self._cache[key]
        if has_tb:
            p_top = self.root / sub / f"{prefix}{vl}_rr{rr}_top.wav"
            p_btm = self.root / sub / f"{prefix}{vl}_rr{rr}_btm.wav"
            y1, sr1 = sf.read(str(p_top), dtype="float32")
            st = _to_stereo_44k(y1, sr1, self.sr) * 0.85
            if p_btm.exists():
                y2, sr2 = sf.read(str(p_btm), dtype="float32")
                st2 = _to_stereo_44k(y2, sr2, self.sr) * 0.45
                n = max(st.shape[1], st2.shape[1])
                if st.shape[1] < n:
                    st = np.pad(st, ((0, 0), (0, n - st.shape[1])))
                if st2.shape[1] < n:
                    st2 = np.pad(st2, ((0, 0), (0, n - st2.shape[1])))
                st = st + st2
        else:
            p = self.root / sub / f"{prefix}{vl}_rr{rr}.wav"
            y, sr = sf.read(str(p), dtype="float32")
            st = _to_stereo_44k(y, sr, self.sr)
        self._cache[key] = st
        return st

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        out_len = int((total_dur_s + 4.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)
        notes = sorted(inst.notes, key=lambda n: n.start)
        hh_close_times = [n.start for n in notes if n.pitch in (42, 44)]

        for n in notes:
            start_i = int(round(n.start * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            if n.pitch == 38 and n.velocity < 45:
                sub, prefix, has_tb = ("snare_edge", "snare_edge_vl", True)
            elif n.pitch == 46 and n.velocity < 76:
                sub, prefix, has_tb = ("hat_half", "hh_half_vl", False)
            else:
                sub, prefix, has_tb = SWIRLY_MAP.get(n.pitch, ("snare_main", "snare_hit_vl", True))

            layers = self._index.get((sub, prefix))
            if not layers:
                continue
            v_norm = float(np.clip(n.velocity, 1, 127)) / 127.0
            idx = max(0, min(len(layers) - 1, int(round(v_norm * (len(layers) - 1)))))
            vl, rrs = layers[idx]
            rr = rrs[self._rr[(sub, prefix, vl)] % len(rrs)]
            self._rr[(sub, prefix, vl)] += 1

            seg = self._load(sub, prefix, vl, rr, has_tb).copy()
            seg *= float(0.42 + 0.68 * v_norm)

            if n.pitch == GM_BRUSH_STIR:
                dur_samps = max(int(0.25 * self.sr), int((n.end - n.start) * self.sr))
                seg = seg[:, : min(seg.shape[1], dur_samps + int(0.18 * self.sr))]
                fi = min(seg.shape[1] // 4, int(0.06 * self.sr))
                fo = min(seg.shape[1] // 3, int(0.18 * self.sr))
                if fi > 0:
                    seg[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
                if fo > 0:
                    seg[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
            elif n.pitch in (26, 46):
                next_c = next((ct for ct in hh_close_times if ct > n.start + 0.015), None)
                if next_c is not None:
                    cut = int((next_c - n.start) * self.sr)
                    fade = int(0.03 * self.sr)
                    if cut < seg.shape[1]:
                        seg = seg[:, : min(seg.shape[1], cut + fade)]
                        fl = seg.shape[1] - cut
                        if fl > 0:
                            seg[:, cut:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)

            end_i = min(out_len, start_i + seg.shape[1])
            buf[:, start_i:end_i] += seg[:, : end_i - start_i]
        return buf


class MeatbassPizz:
    """Multi-velocity, 4x round-robin upright pizzicato bass sampler (Karoryfer Meatbass CC0)."""

    def __init__(
        self,
        samples_root: Path = DEFAULT_MEATBASS_ROOT,
        sr: int = 44100,
        warm_ballad_sustain: bool = False,
    ) -> None:
        self.root = samples_root
        self.sr = sr
        self.warm_ballad_sustain = warm_ballad_sustain
        self._index: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
        self._cache: dict[tuple[Path, int], np.ndarray] = {}
        self._rr: dict[tuple[int, int], int] = defaultdict(int)
        self._scan()

    def _scan(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Brak Meatbass w {self.root}")
        pat = re.compile(r"^([a-g][b#]?)(\d)_vl(\d+)_rr(\d+)\.wav$", re.IGNORECASE)
        for f in sorted(self.root.glob("*.wav")):
            m = pat.match(f.name)
            if not m:
                continue
            note_name, octv, vl = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            midi_p = (octv + 1) * 12 + _NOTE_NAME_TO_MIDI[note_name]
            self._index[midi_p][vl].append(f)
        self._recorded_pitches = sorted(self._index.keys())

    def _load_shifted(self, fpath: Path, semitone_shift: int) -> np.ndarray:
        key = (fpath, semitone_shift)
        if key in self._cache:
            return self._cache[key]
        y, sr = sf.read(str(fpath), dtype="float32")
        st = _to_stereo_44k(y, sr, self.sr)
        if semitone_shift != 0:
            ratio = 2.0 ** (semitone_shift / 12.0)
            n_new = max(64, int(round(st.shape[1] / ratio)))
            st = signal.resample(st, n_new, axis=1).astype(np.float32)
        self._cache[key] = st
        return st

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        """Render bass monophonically with warm pizzicato decay (or warm sustained ballad low-end)."""
        out_len = int((total_dur_s + 4.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)
        notes = sorted(inst.notes, key=lambda n: n.start)

        for idx, n in enumerate(notes):
            start_i = int(round(n.start * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            pitch = int(np.clip(n.pitch, 28, 67))
            nearest = min(self._recorded_pitches, key=lambda rp: abs(rp - pitch))
            shift = pitch - nearest

            v_norm = float(np.clip(n.velocity, 1, 127)) / 127.0
            vls = sorted(self._index[nearest].keys())
            vl = vls[min(len(vls) - 1, int(v_norm * len(vls)))]
            rrs = self._index[nearest][vl]
            rr_i = self._rr[(nearest, vl)] % len(rrs)
            self._rr[(nearest, vl)] += 1

            seg = self._load_shifted(rrs[rr_i], shift).copy()
            seg *= float(0.45 + 0.65 * v_norm)

            next_start = notes[idx + 1].start if (idx + 1 < len(notes)) else (n.end + 0.6)
            hold_s = min(max(0.10, n.end - n.start), max(0.10, next_start - n.start))
            hold_i = int(hold_s * self.sr)
            rel_i = int((0.18 if self.warm_ballad_sustain else 0.085) * self.sr)
            if hold_i < seg.shape[1]:
                seg = seg[:, : min(seg.shape[1], hold_i + rel_i)]
                fade_len = seg.shape[1] - hold_i
                if fade_len > 0:
                    seg[:, hold_i:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32) ** 1.4

            end_i = min(out_len, start_i + seg.shape[1])
            buf[:, start_i:end_i] += seg[:, : end_i - start_i]

        if self.warm_ballad_sustain:
            # Gentle warm 1970s ballad bass tone: smooth roll-off above 1.4 kHz + warm low body (<220 Hz)
            sos_lp = signal.butter(2, 1400.0 / (self.sr / 2.0), btype="lowpass", output="sos")
            sos_sub = signal.butter(2, 220.0 / (self.sr / 2.0), btype="lowpass", output="sos")
            warm = signal.sosfiltfilt(sos_lp, buf, axis=1).astype(np.float32)
            sub = signal.sosfiltfilt(sos_sub, buf, axis=1).astype(np.float32)
            buf = warm * 0.85 + sub * 0.35
        return buf


class SalamanderGrandPiano:
    """16-velocity Yamaha C5 Concert Grand Piano sampler (Salamander V3, CC-BY 3.0) with real CC64 sustain."""

    def __init__(
        self,
        samples_root: Path = DEFAULT_SALAMANDER_ROOT,
        sr: int = 44100,
        damper_scale: float = 1.0,
        warm_body: bool = True,
    ) -> None:
        self.root = samples_root
        self.sr = sr
        self.damper_scale = float(damper_scale)
        self.warm_body = bool(warm_body)
        self._index: dict[int, dict[int, Path]] = defaultdict(dict)
        self._cache: dict[tuple[Path, int], np.ndarray] = {}
        self._scan()

    def _scan(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Brak SalamanderGrandPiano w {self.root}")
        pat = re.compile(r"^([A-G]#?)(\d)v(\d+)\.flac$")
        for f in sorted(self.root.glob("*.flac")):
            m = pat.match(f.name)
            if not m:
                continue
            name, octv, vl = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            midi_p = (octv + 1) * 12 + _NOTE_NAME_TO_MIDI[name]
            self._index[midi_p][vl] = f
        self._recorded = sorted(self._index.keys())

    def _load_shifted(self, fpath: Path, semitone_shift: int) -> np.ndarray:
        key = (fpath, semitone_shift)
        if key in self._cache:
            return self._cache[key]
        y, sr = sf.read(str(fpath), dtype="float32")
        st = _to_stereo_44k(y, sr, self.sr)
        if semitone_shift != 0:
            ratio = 2.0 ** (semitone_shift / 12.0)
            n_new = max(64, int(round(st.shape[1] / ratio)))
            st = signal.resample(st, n_new, axis=1).astype(np.float32)
        self._cache[key] = st
        return st

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        """Render Grand Piano MIDI with authentic CC64 sustain pedal holding & lush damper release."""
        out_len = int((total_dur_s + 6.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)

        cc64 = sorted(
            [(cc.time, cc.value >= 64) for cc in inst.control_changes if cc.number == 64],
            key=lambda x: x[0],
        )

        def _effective_release_time(note_start: float, note_end: float) -> float:
            """If CC64 sustain pedal is down at note_end (or pressed right after note_start), ring until pedal lifts!"""
            if not cc64:
                return note_end
            down = False
            for t_cc, is_down in cc64:
                if t_cc <= max(note_end, note_start + 0.04):
                    down = is_down
                else:
                    if down and not is_down:
                        return min(note_end + 8.0, t_cc)
                    elif not down:
                        return note_end
            return min(note_end + 5.0, total_dur_s + 2.0) if down else note_end

        notes = sorted(inst.notes, key=lambda n: n.start)
        for n in notes:
            start_i = int(round(n.start * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            pitch = int(np.clip(n.pitch, 21, 108))
            nearest = min(self._recorded, key=lambda rp: abs(rp - pitch))
            shift = pitch - nearest

            v_norm = float(np.clip(n.velocity, 1, 127)) / 127.0
            vls = sorted(self._index[nearest].keys())
            idx = max(0, min(len(vls) - 1, int(round(v_norm * (len(vls) - 1)))))
            vl = vls[idx]

            seg = self._load_shifted(self._index[nearest][vl], shift).copy()
            seg *= float(0.45 + 0.65 * (v_norm ** 0.85))

            rel_t = _effective_release_time(n.start, n.end)
            hold_s = max(0.08, rel_t - n.start)
            hold_i = int(hold_s * self.sr)
            damper_s = (0.45 if pitch < 48 else (0.32 if pitch < 72 else 0.22)) * self.damper_scale
            rel_i = int(damper_s * self.sr)
            if hold_i < seg.shape[1]:
                seg = seg[:, : min(seg.shape[1], hold_i + rel_i)]
                f_len = seg.shape[1] - hold_i
                if f_len > 0:
                    fade = np.linspace(1.0, 0.0, f_len, dtype=np.float32) ** 1.5
                    seg[:, hold_i:] *= fade

            end_i = min(out_len, start_i + seg.shape[1])
            buf[:, start_i:end_i] += seg[:, : end_i - start_i]

        if self.warm_body:
            # Gentle 1970s concert-grand warmth (smooth low-mid resonance + silky top without brittleness)
            sos_lp = signal.butter(2, 6800.0 / (self.sr / 2.0), btype="lowpass", output="sos")
            sos_warm = signal.butter(2, [140.0 / (self.sr / 2.0), 520.0 / (self.sr / 2.0)], btype="bandpass", output="sos")
            smooth = signal.sosfiltfilt(sos_lp, buf, axis=1).astype(np.float32)
            body = signal.sosfiltfilt(sos_warm, buf, axis=1).astype(np.float32)
            buf = smooth * 0.90 + body * 0.22
        return buf


class KaroryferElectricBass:
    """2-velocity (`f`/`ff`) x 8x round-robin fingerstyle electric bass sampler (Black & Blue Basses CC0).

    Empirically verified via YIN F0 on WAV files: `babyblue_<note><oct>` sounds at concert `oct * 12 + semi`
    (`babyblue_c3` = 65.4 Hz = concert C2 = MIDI 36; `babyblue_a2` = 55.0 Hz = concert A1 = MIDI 33).
    """

    def __init__(
        self,
        samples_root: Path = DEFAULT_ELECTRIC_BASS_ROOT,
        sr: int = 44100,
    ) -> None:
        self.root = samples_root
        self.sr = sr
        self._index: dict[int, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
        self._cache: dict[tuple[Path, int], np.ndarray] = {}
        self._rr: dict[tuple[int, str], int] = defaultdict(int)
        self._scan()

    def _scan(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Brak Black-and-Blue Electric Bass w {self.root}")
        pat = re.compile(r"^babyblue_([a-g][b#]?)(\d)_(f|ff)_rr(\d+)\.wav$", re.IGNORECASE)
        for f in sorted(self.root.glob("*.wav")):
            m = pat.match(f.name)
            if not m:
                continue
            note_name, octv, dyn = m.group(1).lower(), int(m.group(2)), m.group(3).lower()
            # YIN-verified 8vb bass naming: `c3` sounds at 65.41 Hz (MIDI 36)
            midi_p = octv * 12 + _NOTE_NAME_TO_MIDI[note_name]
            self._index[midi_p][dyn].append(f)
        self._recorded = sorted(self._index.keys())
        if not self._recorded:
            raise FileNotFoundError(f"No recognized babyblue WAVs in {self.root}")

    def _load_shifted(self, fpath: Path, semitone_shift: int) -> np.ndarray:
        key = (fpath, semitone_shift)
        if key not in self._cache:
            y, sr = sf.read(str(fpath), dtype="float32")
            st = _to_stereo_44k(y, sr, self.sr)
            if semitone_shift != 0:
                ratio = 2.0 ** (semitone_shift / 12.0)
                n_new = max(64, int(round(st.shape[1] / ratio)))
                st = signal.resample(st, n_new, axis=1).astype(np.float32)
            self._cache[key] = st
        return self._cache[key]

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        """Render monophonic electric bass with clean fingerstyle voice-stealing (zero low-end mud overlap)."""
        out_len = int((total_dur_s + 4.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)
        notes = sorted(inst.notes, key=lambda n: n.start)

        for idx, n in enumerate(notes):
            start_i = int(round(n.start * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            pitch = int(np.clip(n.pitch, 28, 64))
            nearest = min(self._recorded, key=lambda rp: abs(rp - pitch))
            shift = int(np.clip(pitch - nearest, -7, 7))

            v_norm = float(np.clip(n.velocity, 1, 127)) / 127.0
            dyn_want = "ff" if n.velocity >= 84 else "f"
            avail = self._index[nearest]
            dyn = dyn_want if dyn_want in avail else next(iter(avail.keys()))
            rrs = avail[dyn]
            rr_i = self._rr[(nearest, dyn)] % len(rrs)
            self._rr[(nearest, dyn)] += 1

            seg = self._load_shifted(rrs[rr_i], shift).copy()
            seg *= float(0.38 + 0.68 * (v_norm ** 0.95))

            next_start = notes[idx + 1].start if (idx + 1 < len(notes)) else (n.end + 0.35)
            hold_s = min(max(0.08, n.end - n.start), max(0.07, next_start - n.start + 0.006))
            hold_i = int(hold_s * self.sr)
            rel_i = int(0.048 * self.sr)
            if hold_i < seg.shape[1]:
                seg = seg[:, : min(seg.shape[1], hold_i + rel_i)]
                fade_len = seg.shape[1] - hold_i
                if fade_len > 0:
                    seg[:, hold_i:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32) ** 1.35

            end_i = min(out_len, start_i + seg.shape[1])
            buf[:, start_i:end_i] += seg[:, : end_i - start_i]

        if np.max(np.abs(buf)) > 1e-6:
            sos_hp = signal.butter(2, 36.0 / (self.sr / 2.0), btype="highpass", output="sos")
            sos_lp = signal.butter(2, 2400.0 / (self.sr / 2.0), btype="lowpass", output="sos")
            buf = signal.sosfiltfilt(sos_lp, signal.sosfiltfilt(sos_hp, buf, axis=1), axis=1).astype(np.float32)
        return buf


class KaroryferElectricGuitar:
    """4-velocity x 4x round-robin electric guitar sampler (Shinyguitar Electric CC0) with Clean & Double-Tracked Tube Crunch Amp.

    Empirically verified via YIN F0 on WAV files: `<note><oct>_vl<1..4>_rr<1..4>_2.wav` sounds at concert
    `(oct + 1) * 12 + semi` (`a2` = 110.0 Hz = MIDI 45; `a3` = 220.0 Hz = MIDI 57).
    Supports dynamic clean-to-overdrive morphing via `CC 19` (`0` = clean Fender rhythm, `127` = double-tracked
    stereo asymmetric tube crunch + 4x12 Celestion cabinet).
    """

    def __init__(
        self,
        samples_root: Path = DEFAULT_SHINY_ELECTRIC_GTR_ROOT,
        sr: int = 44100,
        pan: float = 0.22,
    ) -> None:
        self.root = samples_root
        self.sr = sr
        self.pan = float(np.clip(pan, -1.0, 1.0))
        self._index: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
        self._cache: dict[tuple[Path, int], np.ndarray] = {}
        self._rr: dict[tuple[int, int], int] = defaultdict(int)
        self._scan()

    def _scan(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Brak Shinyguitar Electric w {self.root}")
        pat = re.compile(r"^([a-g][b#]?)(\d)_vl(\d+)_rr(\d+)_2\.wav$", re.IGNORECASE)
        for f in sorted(self.root.glob("*.wav")):
            m = pat.match(f.name)
            if not m:
                continue
            name, octv, vl = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            midi_p = (octv + 1) * 12 + _NOTE_NAME_TO_MIDI[name]
            self._index[midi_p][vl].append(f)
        self._recorded = sorted(self._index.keys())
        if not self._recorded:
            raise FileNotFoundError(f"No recognized electric guitar WAVs in {self.root}")

    def _load_shifted(self, fpath: Path, semitone_shift: int) -> np.ndarray:
        key = (fpath, semitone_shift)
        if key not in self._cache:
            y, sr = sf.read(str(fpath), dtype="float32")
            st = _to_stereo_44k(y, sr, self.sr)
            # Trim any >3 ms pre-pick silence so chord strums lock tightly to pick sweep!
            pk = float(np.max(np.abs(st)))
            if pk > 1e-5:
                env = np.max(np.abs(st), axis=0)
                ab = np.flatnonzero(env >= 0.025 * pk)
                if len(ab) > 0:
                    cut = max(0, min(int(ab[0]) - int(0.002 * self.sr), int(0.050 * self.sr)))
                    st = st[:, cut:]
            if semitone_shift != 0:
                ratio = 2.0 ** (semitone_shift / 12.0)
                n_new = max(64, int(round(st.shape[1] / ratio)))
                st = signal.resample(st, n_new, axis=1).astype(np.float32)
            self._cache[key] = st
        return self._cache[key]

    def _render_di_take(
        self,
        notes: list[pretty_midi.Note],
        out_len: int,
        rr_offset: int = 0,
        time_offset_s: float = 0.0,
    ) -> np.ndarray:
        def _string_of_pitch(p: int) -> int:
            if p <= 44:
                return 0
            if p <= 49:
                return 1
            if p <= 54:
                return 2
            if p <= 58:
                return 3
            if p <= 63:
                return 4
            return 5

        starts_by_string: dict[int, list[float]] = defaultdict(list)
        for n in notes:
            s_idx = _string_of_pitch(int(n.pitch))
            t_eff = n.start + time_offset_s
            if not starts_by_string[s_idx] or (t_eff - starts_by_string[s_idx][-1]) > 0.025:
                starts_by_string[s_idx].append(t_eff)

        mono = np.zeros(out_len, dtype=np.float32)
        rr_local: dict[tuple[int, int], int] = defaultdict(int)
        for n in notes:
            t_s = n.start + time_offset_s
            start_i = int(round(t_s * self.sr))
            if start_i < 0 or start_i >= out_len:
                continue
            pitch = int(np.clip(n.pitch, 38, 84))
            s_idx = _string_of_pitch(pitch)
            nearest = min(self._recorded, key=lambda rp: abs(rp - pitch))
            shift = int(np.clip(pitch - nearest, -7, 7))

            v_norm = float(np.clip(n.velocity, 1, 127)) / 127.0
            vls = sorted(self._index[nearest].keys())
            vl_idx = min(len(vls) - 1, int((v_norm ** 1.15) * len(vls)))
            vl = vls[vl_idx]
            rrs = self._index[nearest][vl]
            rr_i = (rr_local[(nearest, vl)] + rr_offset) % len(rrs)
            rr_local[(nearest, vl)] += 1

            seg_st = self._load_shifted(rrs[rr_i], shift)
            seg = (0.5 * (seg_st[0] + seg_st[1])).copy()
            gain = float(0.32 + 0.62 * (v_norm ** 1.05))
            seg *= gain

            str_list = starts_by_string[s_idx]
            nxt_same_str = next((st_t for st_t in str_list if st_t > t_s + 0.030), n.end + time_offset_s + 0.35)
            raw_dur = n.end - n.start
            is_chk = raw_dur <= 0.125
            hold_s = min(max(0.055 if is_chk else 0.15, raw_dur), max(0.055, nxt_same_str - t_s))
            hold_i = int(hold_s * self.sr)
            rel_i = int((0.035 if is_chk else 0.090) * self.sr)
            if hold_i < len(seg):
                seg = seg[: min(len(seg), hold_i + rel_i)]
                f_len = len(seg) - hold_i
                if f_len > 0:
                    seg[hold_i:] *= np.linspace(1.0, 0.0, f_len, dtype=np.float32) ** 1.3

            end_i = min(out_len, start_i + len(seg))
            mono[start_i:end_i] += seg[: end_i - start_i]
        return mono

    def _shape_crunch_amp_cab(self, di_mono: np.ndarray, drive_amount: float) -> np.ndarray:
        """Envelope-preserving 2x-oversampled asymmetric tube overdrive + 4x12 Celestion speaker cabinet."""
        pk = float(np.max(np.abs(di_mono)))
        if pk < 1e-6:
            return di_mono
        x = (di_mono / pk).astype(np.float64)
        sos_pre_hp = signal.butter(2, 155.0 / (self.sr / 2.0), btype="highpass", output="sos")
        sos_pre_mid = signal.butter(2, [420.0 / (self.sr / 2.0), 1650.0 / (self.sr / 2.0)], btype="bandpass", output="sos")
        pre = signal.sosfiltfilt(sos_pre_hp, x) + 0.85 * signal.sosfiltfilt(sos_pre_mid, x)

        # Compute smooth 65 ms local RMS envelope so tube waveshaping adds rich harmonics WITHOUT brickwall-flattening phrase dynamics!
        win_e = max(64, int(0.065 * self.sr))
        ker = np.ones(win_e, dtype=np.float64) / float(win_e)
        env_loc = np.sqrt(np.convolve(pre * pre, ker, mode="same") + 1e-12)
        max_env = float(np.max(env_loc)) + 1e-9
        # Normalize carrier locally while letting louder picking push the tube ~35% harder
        touch_dyn = (env_loc / max_env) ** 0.30
        carrier = (pre / (2.2 * env_loc + 1e-5)) * touch_dyn

        pre_2x = signal.resample_poly(carrier, 2, 1)
        drv = 1.9 + 4.2 * float(np.clip(drive_amount, 0.0, 1.0))
        asym = 0.20
        sat_2x = np.tanh(drv * pre_2x + asym * ((drv * pre_2x) ** 2)) - float(np.tanh(asym))
        sat_2x /= max(0.35, float(np.tanh(drv)))
        sat = signal.resample_poly(sat_2x, 1, 2)[: len(di_mono)] * env_loc

        sos_cab_hp = signal.butter(2, 92.0 / (self.sr / 2.0), btype="highpass", output="sos")
        sos_cab_lp = signal.butter(6, 3850.0 / (self.sr / 2.0), btype="lowpass", output="sos")
        sos_thump = signal.butter(2, [115.0 / (self.sr / 2.0), 330.0 / (self.sr / 2.0)], btype="bandpass", output="sos")
        sos_pres = signal.butter(2, [1650.0 / (self.sr / 2.0), 3050.0 / (self.sr / 2.0)], btype="bandpass", output="sos")
        cab = signal.sosfiltfilt(sos_cab_lp, signal.sosfiltfilt(sos_cab_hp, sat))
        cab = cab + 0.42 * signal.sosfiltfilt(sos_thump, cab) + 0.30 * signal.sosfiltfilt(sos_pres, cab)
        c_pk = float(np.max(np.abs(cab))) + 1e-9
        return (cab * (pk / c_pk)).astype(np.float32)

    def render_instrument(self, inst: pretty_midi.Instrument, total_dur_s: float) -> np.ndarray:
        """Render 6-string electric guitar with dynamic CC19 clean-to-rock-overdrive morphing & stereo double-tracking."""
        out_len = int((total_dur_s + 4.0) * self.sr)
        buf = np.zeros((2, out_len), dtype=np.float32)
        notes = sorted(inst.notes, key=lambda n: (n.start, n.pitch))
        if not notes:
            return buf

        di_a = self._render_di_take(notes, out_len, rr_offset=0, time_offset_s=0.0)
        if float(np.max(np.abs(di_a))) < 1e-6:
            return buf

        crunch_ccs = sorted([cc for cc in inst.control_changes if cc.number == 19], key=lambda c: c.time)
        if crunch_ccs:
            cc_t = np.array([c.time for c in crunch_ccs], dtype=np.float64)
            cc_v = np.array([np.clip(c.value / 127.0, 0.0, 1.0) for c in crunch_ccs], dtype=np.float64)
            hop_c = max(64, int(0.025 * self.sr))
            nf_c = max(2, out_len // hop_c + 1)
            f_times = np.arange(nf_c, dtype=np.float64) * (hop_c / float(self.sr))
            f_crunch = np.interp(f_times, cc_t, cc_v)
            crunch_env = np.interp(np.linspace(0, nf_c - 1, out_len), np.arange(nf_c), f_crunch).astype(np.float32)
            max_crunch = float(np.max(f_crunch))
        else:
            crunch_env = np.zeros(out_len, dtype=np.float32)
            max_crunch = 0.0

        sos_hp = signal.butter(2, 82.0 / (self.sr / 2.0), btype="highpass", output="sos")
        sos_lp = signal.butter(3, 3600.0 / (self.sr / 2.0), btype="lowpass", output="sos")
        clean_m = signal.sosfiltfilt(sos_lp, signal.sosfiltfilt(sos_hp, di_a)).astype(np.float32)
        p_cl = float(np.max(np.abs(clean_m))) + 1e-9
        clean_m = (np.tanh((clean_m / p_cl) * 1.18) / float(np.tanh(1.18)) * p_cl).astype(np.float32)

        angle = (self.pan + 1.0) * 0.25 * np.pi
        gl = float(np.cos(angle) * np.sqrt(2.0))
        gr = float(np.sin(angle) * np.sqrt(2.0))
        clean_st = np.vstack([clean_m * gl, clean_m * gr])

        if max_crunch < 0.08:
            return clean_st

        di_b = self._render_di_take(notes, out_len, rr_offset=2, time_offset_s=0.011)
        crunch_l = self._shape_crunch_amp_cab(di_a, max_crunch)
        crunch_r = self._shape_crunch_amp_cab(di_b, max_crunch)
        crunch_st = np.vstack([0.86 * crunch_l + 0.18 * crunch_r, 0.18 * crunch_l + 0.86 * crunch_r])

        w = crunch_env[None, :]
        return ((1.0 - w) * clean_st + w * crunch_st).astype(np.float32)


def apply_cc0_room_ir(
    stereo: np.ndarray,
    sr: int = 44100,
    wet_mix: float = 0.18,
    ir_path: Path = DEFAULT_CC0_IR,
) -> np.ndarray:
    """Clean BSD/MIT/CC0 room convolution reverb via scipy.signal.fftconvolve (ZERO GPL Pedalboard!)."""
    if wet_mix <= 0.0 or not ir_path.exists():
        return stereo
    ir, ir_sr = sf.read(str(ir_path), dtype="float32")
    ir_st = _to_stereo_44k(ir, ir_sr, sr)
    ir_energy = float(np.sqrt(np.sum(ir_st ** 2) / 2.0)) + 1e-9
    ir_st = ir_st / ir_energy
    n = stereo.shape[1]
    wet = np.zeros_like(stereo)
    for ch in range(2):
        conv = signal.fftconvolve(stereo[ch], ir_st[ch], mode="full")[:n]
        wet[ch] = conv.astype(np.float32)
    return (1.0 - wet_mix * 0.35) * stereo + wet_mix * wet


def clean_master_bus(
    stereo: np.ndarray,
    sr: int = 44100,
    target_rms_db: float = -20.5,
    max_peak_dbfs: float = -1.2,
) -> np.ndarray:
    """Pure NumPy/SciPy master bus: gentle 30 Hz HPF + linear headroom calibration + soft ceiling limiter (no GPL!)."""
    sos = signal.butter(2, 30.0 / (sr / 2.0), btype="highpass", output="sos")
    out = signal.sosfiltfilt(sos, stereo, axis=1).astype(np.float32)
    rms = float(np.sqrt(np.mean(out ** 2))) + 1e-9
    target_lin = 10.0 ** (target_rms_db / 20.0)
    ceil_lin = 10.0 ** (max_peak_dbfs / 20.0)
    peak = float(np.max(np.abs(out))) + 1e-9
    gain = min(target_lin / rms, (ceil_lin * 1.15) / peak)
    out = out * gain
    thresh = ceil_lin * 0.88
    over = np.abs(out) > thresh
    if np.any(over):
        sign = np.sign(out[over])
        excess = (np.abs(out[over]) - thresh) / max(ceil_lin - thresh, 1e-6)
        out[over] = sign * (thresh + (ceil_lin - thresh) * np.tanh(excess))
    return out
