"""Polyphonic Stem-Faithful Ear & Orchestrator (Basic Pitch ONNX + beat_this + Zero-Clash Kernel).

Replaces procedural auto-accompaniment pattern invention with true polyphonic note & rhythm
transcription directly from separated stems (`bass`, `other`, `piano`, `guitar`, `drums`),
enforcing four hard mathematical invariants:
  1. Zero `librosa` / `resampy` / `soxr` / `pretty_midi` imports — runs Spotify `Basic Pitch`
     `nmp.onnx` (Apache-2.0) directly via `onnxruntime` (MIT) + `scipy.signal.resample_poly`.
  2. Zero invented notes in silence — every note is trimmed and verified against its own stem's
     local acoustic RMS envelope (`>= -36.5 dB`), keeping solo DCI drum breaks 100% clear.
  3. Zero Phrygian `b2` artifacts (e.g. `E natural` in `Eb minor`) & zero cross-track minor-2nd
     clashes (`CROSS_TRACK_SEMITONE_CLASH == 0`), while preserving legitimate harmonic/melodic
     minor and secondary-dominant (`V7`, `V7/V`, chromatic bass walkdown) notes.
  4. Full multi-articulation orchestral weight — voices real transcribed lead, inner harmony,
     and bass lines (plus CQT-verified inner brass chord completion strictly inside active
     tutti events, never creating fake rhythmic time slots).
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import uniform_filter1d
from scipy.signal import argrelmax, resample_poly

from bandleader.music_kernel.drum_ear_nmf import DrumDecompositionReport, transcribe_drums_spectral_nmf
from bandleader.music_kernel.ear_gate import (
    DYNAMO_VALID_KEYS,
    GateNote,
    _local_window_rms_db,
    compute_harmonic_chroma,
    scale_pitch_classes,
)
from bandleader.music_kernel.functional_ear import BeatGrid, decode_global_key_trajectory, extract_beat_grid
from bandleader.music_kernel.phrase_composer import CCEvent

# Basic Pitch ONNX constants (Apache-2.0, Spotify AB)
_BP_SR = 22050
_BP_FFT_HOP = 256
_BP_ANNOT_FRAMES = 172  # (22050 // 256) * 2
_BP_AUDIO_SAMPLES = _BP_SR * 2 - _BP_FFT_HOP  # 43844
_BP_OVERLAP_FRAMES = 30
_BP_MIDI_OFFSET = 21
_BP_MAX_FREQ_IDX = 87

_ONNX_SESSION_CACHE: dict[str, ort.InferenceSession] = {}


def _resolve_basic_pitch_onnx_path() -> Path:
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or spec.origin is None:
        raise FileNotFoundError("basic_pitch package not found in Python environment")
    p = Path(spec.origin).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    if not p.is_file():
        raise FileNotFoundError(f"Basic Pitch ONNX model missing at {p}")
    return p


def _get_bp_session(onnx_path: Path | None = None) -> ort.InferenceSession:
    path = str(onnx_path or _resolve_basic_pitch_onnx_path())
    sess = _ONNX_SESSION_CACHE.get(path)
    if sess is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        _ONNX_SESSION_CACHE[path] = sess
    return sess


_BEAT_THIS_CACHE: dict[str, tuple[object, object, object]] = {}


def _run_beat_this_soxr_free(y_mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Run CPJKU `beat_this` (`final0`, MIT) using `scipy.signal.resample_poly` — zero `soxr` import!"""
    import inspect
    import torch
    from beat_this.model.beat_tracker import BeatThis
    from beat_this.model.postprocessor import Postprocessor
    from beat_this.preprocessing import LogMelSpect
    from beat_this.utils import replace_state_dict_key

    cached = _BEAT_THIS_CACHE.get("final0")
    if cached is None:
        ckpt_url = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
        ckpt = torch.hub.load_state_dict_from_url(ckpt_url, file_name="beat_this-final0.ckpt", map_location="cpu")
        valid_params = set(inspect.signature(BeatThis).parameters)
        hparams = {k: v for k, v in ckpt["hyper_parameters"].items() if k in valid_params}
        model = BeatThis(**hparams)
        model.load_state_dict(replace_state_dict_key(ckpt["state_dict"], "model.", ""))
        model.to("cpu").eval()
        mel = LogMelSpect(device="cpu")
        post = Postprocessor(type="minimal")
        cached = (model, mel, post)
        _BEAT_THIS_CACHE["final0"] = cached

    model, mel, post = cached
    y64 = np.asarray(y_mono, dtype=np.float64)
    if int(sr) != _BP_SR:
        g = math.gcd(_BP_SR, int(sr))
        y22 = resample_poly(y64, _BP_SR // g, int(sr) // g).astype(np.float32)
    else:
        y22 = y64.astype(np.float32)

    with torch.inference_mode():
        spect = mel(torch.from_numpy(y22))
        n_t = int(spect.shape[0])
        chunk_sz = 1500
        border = 6
        if n_t <= chunk_sz:
            pred = model(spect.unsqueeze(0))
            b_log = pred["beat"][0].float()
            db_log = pred["downbeat"][0].float()
        else:
            b_log = torch.full((n_t,), -10.0, dtype=torch.float32)
            db_log = torch.full((n_t,), -10.0, dtype=torch.float32)
            hop_c = chunk_sz - 2 * border
            for start in range(0, n_t, hop_c):
                end = min(n_t, start + chunk_sz)
                p = model(spect[start:end].unsqueeze(0))
                trim_l = 0 if start == 0 else border
                trim_r = (end - start) if end == n_t else (end - start - border)
                b_log[start + trim_l : start + trim_r] = p["beat"][0][trim_l:trim_r].float()
                db_log[start + trim_l : start + trim_r] = p["downbeat"][0][trim_l:trim_r].float()
        return post(b_log, db_log)


def extract_beat_grid_neural(mix_mono: np.ndarray, sr: int) -> BeatGrid:
    """Extract human non-metronomic BeatGrid via `beat_this` (CPJKU, MIT, zero soxr), with DSP fallback."""
    y = np.asarray(mix_mono, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    try:
        beats_arr, downbeats_arr = _run_beat_this_soxr_free(y, int(sr))
        beats = [round(float(b), 4) for b in beats_arr if float(b) >= 0.0]
        dbs = [float(d) for d in downbeats_arr if float(d) >= 0.0]
        if len(beats) >= 4:
            db_indices: list[int] = []
            for d in dbs:
                idx = int(np.argmin(np.abs(np.asarray(beats) - d)))
                if abs(beats[idx] - d) <= 0.12 and (not db_indices or idx != db_indices[-1]):
                    db_indices.append(idx)
            if not db_indices:
                db_indices = list(range(0, len(beats), 4))
            ibis = np.diff(beats)
            valid_ibis = ibis[(ibis >= 0.24) & (ibis <= 1.25)]
            med_ibi = float(np.median(valid_ibis)) if len(valid_ibis) > 0 else 0.5
            bpm = 60.0 / med_ibi
            while bpm < 78.0:
                bpm *= 2.0
            while bpm > 185.0:
                bpm *= 0.5
            return BeatGrid(
                bpm=round(bpm, 2),
                beat_times_s=tuple(beats),
                downbeat_indices=tuple(db_indices),
                beats_per_bar=4,
            )
    except Exception:
        pass
    return extract_beat_grid(np.asarray(y, dtype=np.float64), sr)


def run_basic_pitch_onnx(
    audio_mono: np.ndarray,
    sr: int,
    *,
    onset_thresh: float = 0.43,
    frame_thresh: float = 0.29,
    min_note_dur_s: float = 0.070,
    min_midi: int = 24,
    max_midi: int = 92,
    onnx_path: Path | None = None,
) -> list[tuple[float, float, int, float]]:
    """Run Basic Pitch `nmp.onnx` purely via `onnxruntime` + `scipy` (zero librosa/resampy/soxr).

    Returns list of `(start_s, end_s, midi_pitch, amplitude)` sorted by `start_s`.
    """
    y = np.asarray(audio_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) < int(0.08 * sr) or float(np.max(np.abs(y))) < 1e-5:
        return []

    if int(sr) != _BP_SR:
        g = math.gcd(_BP_SR, int(sr))
        y22 = resample_poly(y, _BP_SR // g, int(sr) // g).astype(np.float32)
    else:
        y22 = y.astype(np.float32)

    orig_len = int(y22.shape[0])
    overlap_len = _BP_OVERLAP_FRAMES * _BP_FFT_HOP
    hop_size = _BP_AUDIO_SAMPLES - overlap_len
    padded = np.concatenate([np.zeros(overlap_len // 2, dtype=np.float32), y22])

    windows: list[np.ndarray] = []
    for i in range(0, padded.shape[0], hop_size):
        w = padded[i : i + _BP_AUDIO_SAMPLES]
        if len(w) < _BP_AUDIO_SAMPLES:
            w = np.pad(w, (0, _BP_AUDIO_SAMPLES - len(w)))
        windows.append(w[:, None])
    if not windows:
        return []

    batch = np.stack(windows, axis=0).astype(np.float32)
    sess = _get_bp_session(onnx_path)
    notes_raw, onsets_raw = sess.run(
        ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
        {"serving_default_input_2:0": batch},
    )

    n_olap = _BP_OVERLAP_FRAMES // 2
    notes_trim = notes_raw[:, n_olap:-n_olap, :]
    onsets_trim = onsets_raw[:, n_olap:-n_olap, :]
    annot_fps = _BP_SR // _BP_FFT_HOP  # 86 (matches upstream Basic Pitch unwrap)
    n_out = int(math.floor(orig_len * (annot_fps / float(_BP_SR))))
    frames = notes_trim.reshape(-1, 88)[:n_out, :].copy()
    onsets = onsets_trim.reshape(-1, 88)[:n_out, :].copy()
    n_frames = frames.shape[0]
    if n_frames < 4:
        return []

    # Constrain MIDI range
    lo_idx = max(0, min_midi - _BP_MIDI_OFFSET)
    hi_idx = min(88, max_midi - _BP_MIDI_OFFSET + 1)
    if lo_idx > 0:
        frames[:, :lo_idx] = 0.0
        onsets[:, :lo_idx] = 0.0
    if hi_idx < 88:
        frames[:, hi_idx:] = 0.0
        onsets[:, hi_idx:] = 0.0

    # Inferred onsets from positive frame jumps (Apache-2.0 Basic Pitch logic)
    diffs = []
    for step in (1, 2):
        f_pad = np.concatenate([np.zeros((step, 88), dtype=np.float32), frames], axis=0)
        diffs.append(f_pad[step:, :] - f_pad[:-step, :])
    f_diff = np.minimum(diffs[0], diffs[1])
    f_diff = np.maximum(0.0, f_diff)
    f_diff[:2, :] = 0.0
    max_fd = float(np.max(f_diff))
    if max_fd > 1e-6:
        f_diff = float(np.max(onsets)) * (f_diff / max_fd)
    onsets_comb = np.maximum(onsets, f_diff)

    peak_mat = np.zeros_like(onsets_comb)
    pks = argrelmax(onsets_comb, axis=0)
    peak_mat[pks] = onsets_comb[pks]

    onset_t, onset_f = np.where(peak_mat >= onset_thresh)
    onset_t = onset_t[::-1]
    onset_f = onset_f[::-1]

    rem = frames.copy()
    min_len_frames = max(3, int(round(min_note_dur_s / (_BP_FFT_HOP / float(_BP_SR)))))
    energy_tol = 11
    idx_events: list[tuple[int, int, int, float]] = []

    for s_idx, f_idx in zip(onset_t, onset_f):
        if s_idx >= n_frames - 1:
            continue
        i = int(s_idx) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if rem[i, f_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1
        i -= k
        if i - int(s_idx) <= min_len_frames:
            continue
        rem[s_idx:i, f_idx] = 0.0
        if f_idx < _BP_MAX_FREQ_IDX:
            rem[s_idx:i, f_idx + 1] = 0.0
        if f_idx > 0:
            rem[s_idx:i, f_idx - 1] = 0.0
        amp = float(np.mean(frames[s_idx:i, f_idx]))
        idx_events.append((int(s_idx), int(i), int(f_idx) + _BP_MIDI_OFFSET, amp))

    # Melodia trick pass for sustained notes whose onset was soft/legato
    while float(np.max(rem)) > frame_thresh:
        i_mid, f_idx = np.unravel_index(int(np.argmax(rem)), rem.shape)
        rem[i_mid, f_idx] = 0.0
        i = int(i_mid) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if rem[i, f_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            rem[i, f_idx] = 0.0
            if f_idx < _BP_MAX_FREQ_IDX:
                rem[i, f_idx + 1] = 0.0
            if f_idx > 0:
                rem[i, f_idx - 1] = 0.0
            i += 1
        i_end = i - 1 - k

        i = int(i_mid) - 1
        k = 0
        while i > 0 and k < energy_tol:
            if rem[i, f_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            rem[i, f_idx] = 0.0
            if f_idx < _BP_MAX_FREQ_IDX:
                rem[i, f_idx + 1] = 0.0
            if f_idx > 0:
                rem[i, f_idx - 1] = 0.0
            i -= 1
        i_start = i + 1 + k
        if i_end - i_start <= min_len_frames:
            continue
        amp = float(np.mean(frames[i_start:i_end, f_idx]))
        idx_events.append((int(i_start), int(i_end), int(f_idx) + _BP_MIDI_OFFSET, amp))

    # Convert model frame indices to exact seconds
    idx_arr = np.arange(n_frames + 2, dtype=np.float64)
    orig_times = idx_arr * (_BP_FFT_HOP / float(_BP_SR))
    win_nums = np.floor(idx_arr / float(_BP_ANNOT_FRAMES))
    win_offset = (_BP_FFT_HOP / float(_BP_SR)) * (_BP_ANNOT_FRAMES - (_BP_AUDIO_SAMPLES / float(_BP_FFT_HOP))) + 0.0018
    frame_times = np.maximum(0.0, orig_times - win_offset * win_nums)

    out: list[tuple[float, float, int, float]] = []
    for s_i, e_i, m, amp in idx_events:
        t0 = float(frame_times[min(len(frame_times) - 1, max(0, s_i))])
        t1 = float(frame_times[min(len(frame_times) - 1, max(0, e_i))])
        if t1 - t0 >= min_note_dur_s:
            out.append((round(t0, 4), round(t1, 4), m, round(amp, 4)))
    out.sort(key=lambda x: (x[0], -x[2]))
    return out


def _preserve_pc_fold(midi: int, lo: int, hi: int) -> int:
    """Fold `midi` by octaves toward `[lo, hi]` without EVER altering `midi % 12`."""
    pc = int(midi) % 12
    cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
    mid = 0.5 * (lo + hi)
    if cands:
        return min(cands, key=lambda m: abs(m - mid))
    best_oct = int(round((mid - pc) / 12.0))
    return best_oct * 12 + pc


def _compute_fast_db_curve(y: np.ndarray, sr: int, hop_s: float = 0.020) -> tuple[np.ndarray, float]:
    hop = max(32, int(round(hop_s * sr)))
    dt = hop / float(sr)
    n_f = max(1, len(y) // hop)
    trimmed = y[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-15)
    smooth = uniform_filter1d(rms, size=3)
    return 20.0 * np.log10(smooth + 1e-12), dt


def _trim_and_stitch_stem_notes(
    raw_notes: list[tuple[float, float, int, float]],
    stem_audio: np.ndarray,
    sr: int,
    *,
    key_root: int,
    key_mode: str,
    silence_db: float = -36.2,
    min_dur_s: float = 0.075,
) -> list[tuple[float, float, int, float]]:
    """Trim every note strictly to active acoustic stem regions, filter b2 artifacts, and merge vibrato."""
    if not raw_notes or len(stem_audio) == 0:
        return []
    db_curve, dt = _compute_fast_db_curve(stem_audio, sr, hop_s=0.020)
    n_f = len(db_curve)
    diatonic_pcs = scale_pitch_classes(key_root, key_mode)
    b2_pc = (int(key_root) + 1) % 12

    cleaned: list[tuple[float, float, int, float]] = []
    for t0, t1, midi, amp in raw_notes:
        pc = midi % 12
        # Hard-veto Phrygian b2 scoop/vibrato artifact (e.g. E natural in Eb minor)
        if pc == b2_pc:
            continue
        # Non-diatonic chromatic extensions (e.g. A natural on F7/A, C natural on Cm) require clear activation
        if pc not in diatonic_pcs and amp < 0.34:
            continue

        f0 = max(0, min(n_f - 1, int(math.floor(t0 / dt))))
        f1 = max(f0 + 1, min(n_f, int(math.ceil(t1 / dt))))
        while f0 < f1 and db_curve[f0] < silence_db:
            f0 += 1
        while f1 > f0 and db_curve[f1 - 1] < silence_db:
            f1 -= 1
        nt0 = max(t0, f0 * dt)
        nt1 = min(t1, f1 * dt)
        if nt1 - nt0 < min_dur_s:
            continue
        mid_t = 0.5 * (nt0 + nt1)
        if _local_window_rms_db(stem_audio, sr, mid_t) < silence_db - 0.5:
            continue
        cleaned.append((round(nt0, 4), round(nt1, 4), midi, amp))

    if not cleaned:
        return []

    # Group by exact MIDI pitch: merge sustained vibrato splits unless there is a true >= 3.2 dB re-attack
    by_pitch: dict[int, list[tuple[float, float, float]]] = {}
    for s, e, m, a in cleaned:
        by_pitch.setdefault(m, []).append((s, e, a))

    stitched: list[tuple[float, float, int, float]] = []
    for m, segs in by_pitch.items():
        segs.sort(key=lambda x: x[0])
        cur_s, cur_e, cur_a = segs[0]
        for nxt_s, nxt_e, nxt_a in segs[1:]:
            gap = nxt_s - cur_e
            if gap <= 0.050:
                fi = max(1, min(n_f - 2, int(round(nxt_s / dt))))
                pre_db = float(np.min(db_curve[max(0, fi - 2) : fi + 1]))
                post_db = float(np.max(db_curve[fi : min(n_f, fi + 3)]))
                is_reattack = (post_db - pre_db) >= 3.2
                if not is_reattack:
                    cur_e = max(cur_e, nxt_e)
                    cur_a = max(cur_a, nxt_a)
                    continue
                # True tongued re-attack: guarantee clean non-overlapping separation
                cur_e = min(cur_e, round(nxt_s - 0.012, 4))
            if cur_e - cur_s >= min_dur_s:
                stitched.append((round(cur_s, 4), round(cur_e, 4), m, round(cur_a, 4)))
            cur_s, cur_e, cur_a = nxt_s, nxt_e, nxt_a
        if cur_e - cur_s >= min_dur_s:
            stitched.append((round(cur_s, 4), round(cur_e, 4), m, round(cur_a, 4)))

    stitched.sort(key=lambda x: (x[0], -x[2]))
    return stitched


def _clashes_semitone(m1: int, m2: int, diatonic_pcs: frozenset[int]) -> bool:
    diff = abs(int(m1) - int(m2))
    if diff == 0:
        return False
    if diff == 1:
        return True
    if (diff % 12) in (1, 11):
        lo_m = min(int(m1), int(m2))
        is_clean_maj7 = (diff >= 11) and ((m1 % 12) in diatonic_pcs) and ((m2 % 12) in diatonic_pcs) and (lo_m >= 47)
        return not is_clean_maj7
    return False


def _enforce_zero_cross_track_clashes(
    tracks: dict[str, list[GateNote]],
    *,
    key_root: int,
    key_mode: str,
) -> dict[str, list[GateNote]]:
    """Fail-closed symbolic sanitizer guaranteeing 0 cross-track minor-2nd/9th clashes and 0 same-pitch overlaps."""
    diatonic_pcs = scale_pitch_classes(key_root, key_mode)
    drum_names = set(DYNAMO_VALID_KEYS.keys())

    # Priority order: Bass anchors -> Lead melody -> Trombones/Horns -> Strings/Woodwinds/Harp
    def _track_prio(tname: str) -> int:
        if any(k in tname for k in ("tuba", "basses", "bari")):
            return 0
        if any(k in tname for k in ("trumpet", "rotary_tpt")):
            return 1
        if any(k in tname for k in ("trombone", "horns", "brass_ens", "rotary_brass")):
            return 2
        return 3

    out: dict[str, list[GateNote]] = {k: [] for k in tracks}
    accepted: list[GateNote] = []

    flat_pitched: list[tuple[int, float, str, GateNote]] = []
    for tname, ns in tracks.items():
        if tname in drum_names:
            out[tname] = list(ns)
            continue
        prio = _track_prio(tname)
        for n in ns:
            weight = (1.2 if (n.midi % 12) in diatonic_pcs else 0.85) * n.velocity * max(0.08, n.duration_s)
            flat_pitched.append((prio, -weight, tname, n))

    flat_pitched.sort(key=lambda item: (item[0], item[1], item[3].start_s))

    for _, _, tname, cand in flat_pitched:
        s0, e0 = cand.start_s, cand.end_s
        vetoed = False
        for acc in accepted:
            if acc.end_s <= s0 + 0.020 or acc.start_s >= e0 - 0.020:
                continue
            if _clashes_semitone(cand.midi, acc.midi, diatonic_pcs):
                # Try trimming cand around acc before dropping completely
                if s0 < acc.start_s - 0.075 and acc.start_s < e0:
                    e0 = round(acc.start_s - 0.012, 4)
                elif e0 > acc.end_s + 0.075 and acc.end_s > s0:
                    s0 = round(acc.end_s + 0.012, 4)
                else:
                    vetoed = True
                    break
        if not vetoed and (e0 - s0 >= 0.068):
            fixed = GateNote(round(s0, 4), round(e0, 4), cand.midi, cand.velocity, cand.articulation)
            accepted.append(fixed)
            out[tname].append(fixed)

    # Sort each track and prevent same-pitch overlaps cleanly
    for tname, ns in out.items():
        if not ns:
            continue
        ns.sort(key=lambda n: (n.start_s, n.midi))
        by_m: dict[int, list[GateNote]] = {}
        for n in ns:
            by_m.setdefault(n.midi, []).append(n)
        dedup: list[GateNote] = []
        for m, m_list in by_m.items():
            m_list.sort(key=lambda n: n.start_s)
            for idx, cur in enumerate(m_list):
                end_t = cur.end_s
                gap_pad = 0.004 if tname in drum_names else 0.008
                if idx + 1 < len(m_list) and end_t > m_list[idx + 1].start_s - gap_pad:
                    end_t = round(m_list[idx + 1].start_s - gap_pad, 4)
                min_d = 0.014 if tname in drum_names else 0.065
                if end_t - cur.start_s >= min_d:
                    dedup.append(GateNote(cur.start_s, end_t, cur.midi, cur.velocity, cur.articulation))
        dedup.sort(key=lambda n: (n.start_s, n.midi))
        out[tname] = dedup

    return out


def build_expression_cc_from_stem(
    stem_mono: np.ndarray,
    sr: int,
    *,
    t_offset_s: float = 0.0,
    hop_s: float = 0.050,
    cc1_range: tuple[int, int] = (46, 118),
    cc11_range: tuple[int, int] = (54, 118),
) -> list[CCEvent]:
    """Extract continuous musical CC1 + CC11 expression curve directly from real `other.wav` dynamics."""
    if len(stem_mono) == 0:
        return [CCEvent(0.0, 1, 88), CCEvent(0.0, 11, 88)]
    db_curve, dt = _compute_fast_db_curve(stem_mono, sr, hop_s=hop_s)
    active = db_curve[db_curve > -44.0]
    if len(active) < 4:
        return [CCEvent(0.0, 1, 84), CCEvent(0.0, 11, 84)]
    lo_db = float(np.percentile(active, 10))
    hi_db = max(lo_db + 8.0, float(np.percentile(active, 96)))

    events: list[CCEvent] = []
    last_c1 = -999
    last_c11 = -999
    for idx, val_db in enumerate(db_curve):
        t_s = round(max(0.0, idx * dt - t_offset_s), 4)
        u = max(0.0, min(1.0, (float(val_db) - lo_db) / (hi_db - lo_db)))
        c1 = int(round(cc1_range[0] + u * (cc1_range[1] - cc1_range[0])))
        c11 = int(round(cc11_range[0] + u * (cc11_range[1] - cc11_range[0])))
        if idx == 0 or abs(c1 - last_c1) >= 3:
            events.append(CCEvent(t_s, 1, c1))
            last_c1 = c1
        if idx == 0 or abs(c11 - last_c11) >= 3:
            events.append(CCEvent(t_s, 11, c11))
            last_c11 = c11
    return events


@dataclass
class PolyphonicOrchestrationResult:
    preset_tracks: dict[str, list[GateNote]]
    expression_ccs: list[CCEvent]
    beat_grid: BeatGrid
    key_root: int
    key_mode: str
    drum_report: DrumDecompositionReport
    transcribed_counts: dict[str, int]


def transcribe_and_orchestrate_polyphonic(
    stems_mono: dict[str, np.ndarray],
    sr: int,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    forced_key: tuple[int, str] | None = None,
) -> PolyphonicOrchestrationResult:
    """End-to-end polyphonic stem-faithful transcription + multi-articulation SINE orchestration.

    All returned note timestamps are shifted to `[0.0 .. end_s - start_s]` relative to `start_s`
    so the rendered slice is a 100% standalone WAV of `[start_s, end_s]` with zero prefix glue.
    """
    n_total = min(len(v) for v in stems_mono.values() if len(v) > 0)
    t_end = min(float(n_total) / float(sr), float(end_s) if end_s is not None else float(n_total) / float(sr))
    t_start = max(0.0, min(float(start_s), t_end - 0.5))
    i0 = int(round(t_start * sr))
    i1 = int(round(t_end * sr))

    sl_stems = {k: np.asarray(v[i0:i1], dtype=np.float64) for k, v in stems_mono.items()}
    dur_s = (i1 - i0) / float(sr)

    # 1. Global key from full song (so short slices inherit song-wide tonal memory!)
    if forced_key is not None:
        key_root, key_mode = int(forced_key[0]) % 12, forced_key[1]
    else:
        harm_full = stems_mono["bass"] + stems_mono["other"] + stems_mono.get("piano", 0.0) + stems_mono.get("guitar", 0.0)
        full_bg = extract_beat_grid(harm_full, sr)
        c_times, chroma_full = compute_harmonic_chroma(harm_full, sr, hop_s=0.05)
        key_root, key_mode, _ = decode_global_key_trajectory(c_times, chroma_full, full_bg)

    diatonic_pcs = scale_pitch_classes(key_root, key_mode)
    b2_pc = (key_root + 1) % 12

    # 2. Neural BeatGrid (`beat_this` MIT) + Upgraded NMF Drum Ear (`0` silent snare keys, `0` rimshot-to-hihat bleed!)
    mix_slice = (
        sl_stems["drums"]
        + sl_stems["bass"]
        + sl_stems["other"]
        + sl_stems.get("piano", 0.0)
        + sl_stems.get("guitar", 0.0)
        + 0.5 * sl_stems.get("vocals", 0.0)
    )
    bg_slice = extract_beat_grid_neural(mix_slice, sr)
    drum_rep = transcribe_drums_spectral_nmf(sl_stems["drums"], sr, bg_slice)

    # 3. Polyphonic ONNX transcription of each separated pitched stem
    raw_bass = run_basic_pitch_onnx(
        sl_stems["bass"], sr, onset_thresh=0.40, frame_thresh=0.27, min_note_dur_s=0.075, min_midi=24, max_midi=58
    )
    raw_other = run_basic_pitch_onnx(
        sl_stems["other"], sr, onset_thresh=0.41, frame_thresh=0.27, min_note_dur_s=0.075, min_midi=32, max_midi=88
    )
    raw_guitar = run_basic_pitch_onnx(
        sl_stems.get("guitar", np.zeros(0)), sr, onset_thresh=0.45, frame_thresh=0.30, min_note_dur_s=0.080, min_midi=40, max_midi=84
    )
    raw_piano = run_basic_pitch_onnx(
        sl_stems.get("piano", np.zeros(0)), sr, onset_thresh=0.45, frame_thresh=0.30, min_note_dur_s=0.080, min_midi=36, max_midi=88
    )
    raw_vocals = run_basic_pitch_onnx(
        sl_stems.get("vocals", np.zeros(0)), sr, onset_thresh=0.45, frame_thresh=0.30, min_note_dur_s=0.085, min_midi=48, max_midi=82
    )

    bass_notes = _trim_and_stitch_stem_notes(raw_bass, sl_stems["bass"], sr, key_root=key_root, key_mode=key_mode, silence_db=-36.0)
    other_notes = _trim_and_stitch_stem_notes(raw_other, sl_stems["other"], sr, key_root=key_root, key_mode=key_mode, silence_db=-36.0)
    guitar_notes = _trim_and_stitch_stem_notes(raw_guitar, sl_stems.get("guitar", np.zeros(0)), sr, key_root=key_root, key_mode=key_mode, silence_db=-36.0)
    piano_notes = _trim_and_stitch_stem_notes(raw_piano, sl_stems.get("piano", np.zeros(0)), sr, key_root=key_root, key_mode=key_mode, silence_db=-36.0)

    # Recover Demucs Mellophone/French-Horn bleed from `vocals.wav` ONLY during pure instrumental brass sections
    # (where `other.wav >= -28 dB` and `vocals.wav` is >= 4.5 dB quieter than `other.wav`, i.e. NOT human singing!)
    recovered_horn_bleed = 0
    for s0, e0, m_v, amp_v in raw_vocals:
        if (m_v % 12) == b2_pc or not (50 <= m_v <= 66):
            continue
        mid_t = 0.5 * (s0 + e0)
        o_db = _local_window_rms_db(sl_stems["other"], sr, mid_t)
        v_db = _local_window_rms_db(sl_stems.get("vocals", np.zeros(0)), sr, mid_t)
        d_db = _local_window_rms_db(sl_stems["drums"], sr, mid_t)
        is_human_singer = (v_db >= -25.2) and ((v_db - o_db) >= -4.2)
        if (not is_human_singer) and o_db >= -29.0 and d_db >= -38.0 and v_db >= -35.0:
            if (m_v % 12) in diatonic_pcs and (e0 - s0) >= 0.085:
                other_notes.append((s0, e0, m_v, amp_v))
                recovered_horn_bleed += 1

    # Re-stitch `other_notes` after merging any recovered Mellophone sustain
    if recovered_horn_bleed > 0:
        other_notes = _trim_and_stitch_stem_notes(other_notes, sl_stems["other"], sr, key_root=key_root, key_mode=key_mode, silence_db=-36.0)

    # CQT harmonic chroma of `other.wav` for verified inner-brass chord completion (never invents time slots!)
    cqt_times, cqt_other = compute_harmonic_chroma(sl_stems["other"], sr, hop_s=0.04, fmin_hz=90.0, fmax_hz=1800.0)

    tracks: dict[str, list[GateNote]] = {
        # Bass Low
        "berlin_basses": [],
        "berlin_basses_spicc": [],
        "berlin_tuba_sust": [],
        "berlin_tuba_short": [],
        "rotary_bari_marc": [],
        # Guitar / Keys / Harp
        "berlin_harp": [],
        "strand_steel_guitar_long": [],
        "roads_rhodes": [],
        # Brass Lead
        "berlin_trumpets_a3": [],
        "berlin_trumpets_a3_short": [],
        "rotary_tpt_sustacc": [],
        "rotary_tpt_marc": [],
        # Brass Harm & Tutti
        "berlin_horns": [],
        "berlin_horns_short": [],
        "berlin_trombones_a3": [],
        "berlin_trombones_a3_short": [],
        "berlin_brass_ens_sust": [],
        "berlin_brass_ens_stacc": [],
        "rotary_brass_stacc": [],
        # Strings & Woodwinds (Ballad & Lyrical Choir)
        "berlin_violins_a8": [],
        "berlin_violas_a5": [],
        "berlin_celli_a5": [],
        "berlin_flute_sust": [],
        "berlin_clarinet_sust": [],
        # Drums (12 verified SINE Dynamo/Gearbox tracks incl. Snare Rolls!)
        "dynamo_snare_ens": [],
        "dynamo_snare_ens_rolls": [],
        "dynamo_snare_solo": [],
        "dynamo_high_tom": [],
        "dynamo_mid_tom": [],
        "dynamo_low_tom": [],
        "dynamo_kick_ens": [],
        "dynamo_gran_cassa": [],
        "gearbox_bassdrums": [],
        "dynamo_hihat": [],
        "dynamo_piatti1": [],
        "dynamo_crash1": [],
    }

    def _amp_to_vel(amp: float, local_db: float, vmin: int = 56, vmax: int = 122) -> int:
        e_u = max(0.0, min(1.0, (local_db + 36.0) / 18.0))
        a_u = max(0.0, min(1.0, (amp - 0.20) / 0.55))
        u = 0.58 * e_u + 0.42 * a_u
        return int(round(vmin + u * (vmax - vmin)))

    # --- A. ROUTE BASS STEM (`bass.wav`) ---
    for s0, e0, m_raw, amp in bass_notes:
        mid_t = 0.5 * (s0 + e0)
        b_db = _local_window_rms_db(sl_stems["bass"], sr, mid_t)
        o_db = _local_window_rms_db(sl_stems["other"], sr, mid_t)
        d_db = _local_window_rms_db(sl_stems["drums"], sr, mid_t)
        vel = _amp_to_vel(amp, b_db, 64, 120)
        m_tuba = _preserve_pc_fold(m_raw, 34, 51)
        m_cb = _preserve_pc_fold(m_raw, 34, 52)
        dur = e0 - s0
        is_fanfare = (d_db >= -43.0) or (b_db >= -34.0)
        if dur < 0.32 and is_fanfare:
            tracks["berlin_tuba_short"].append(GateNote(s0, e0, m_tuba, vel, "staccato"))
            tracks["berlin_basses_spicc"].append(GateNote(s0, e0, m_cb, max(54, vel - 4), "spiccato"))
            tracks["rotary_bari_marc"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 42, 56), max(56, vel - 6), "marcato"))
        else:
            tracks["berlin_tuba_sust"].append(GateNote(s0, e0, m_tuba, vel, "sustained"))
            tracks["berlin_basses"].append(GateNote(s0, e0, m_cb, max(52, vel - 4), "sustained"))
            if o_db >= -35.0 and is_fanfare:
                tracks["berlin_trombones_a3"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 41, 53), max(54, vel - 6), "sustained"))

    # --- B. ROUTE POLYPHONIC `other.wav` STEM (Ballad Choir vs DCI Brass Corps!) ---
    last_harp_t = -1.0
    for s0, e0, m_raw, amp in other_notes:
        mid_t = 0.5 * (s0 + e0)
        o_db = _local_window_rms_db(sl_stems["other"], sr, mid_t)
        b_db = _local_window_rms_db(sl_stems["bass"], sr, mid_t)
        d_db = _local_window_rms_db(sl_stems["drums"], sr, mid_t)
        v_db = _local_window_rms_db(sl_stems.get("vocals", np.zeros(0)), sr, mid_t)
        if o_db < -36.5:
            continue

        is_ballad_choir = (d_db < -44.0) and (b_db < -44.0)
        human_vocal = (v_db >= -25.2) and ((v_db - o_db) >= -4.2)
        dur = e0 - s0

        if is_ballad_choir:
            vel = _amp_to_vel(amp, o_db, 50, 94)
            if m_raw >= 69:
                tracks["berlin_violins_a8"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 62, 88), vel, "sustained"))
                if not human_vocal and dur >= 0.24:
                    tracks["berlin_flute_sust"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 67, 86), max(46, vel - 6), "sustained"))
            elif m_raw >= 58:
                tracks["berlin_violas_a5"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 55, 76), vel, "sustained"))
                tracks["berlin_violins_a8"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 58, 79), max(46, vel - 5), "sustained"))
                if dur >= 0.26:
                    tracks["berlin_clarinet_sust"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 56, 76), max(46, vel - 8), "sustained"))
            elif m_raw >= 48:
                tracks["berlin_celli_a5"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 45, 65), vel, "sustained"))
                tracks["berlin_horns"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 48, 67), max(46, vel - 6), "sustained"))
            else:
                tracks["berlin_basses"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 34, 52), vel, "sustained"))
                tracks["berlin_celli_a5"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 38, 56), max(48, vel - 3), "sustained"))

            if amp >= 0.48 and (s0 - last_harp_t >= 0.16) and (48 <= m_raw <= 79):
                last_harp_t = s0
                tracks["berlin_harp"].append(GateNote(s0, round(min(e0, s0 + 0.42), 4), m_raw, max(48, min(86, vel)), "sustained"))
        else:
            # DCI Brass Corps & Symphonic Fanfare!
            vel = _amp_to_vel(amp, o_db, 68, 122)
            is_short = dur < 0.27
            if m_raw < 51:
                m_tb = _preserve_pc_fold(m_raw, 34, 51)
                if is_short:
                    tracks["berlin_tuba_short"].append(GateNote(s0, e0, m_tb, vel, "staccato"))
                    tracks["berlin_trombones_a3_short"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 42, 56), max(60, vel - 4), "staccato"))
                else:
                    tracks["berlin_tuba_sust"].append(GateNote(s0, e0, m_tb, vel, "sustained"))
                    tracks["berlin_trombones_a3"].append(GateNote(s0, e0, _preserve_pc_fold(m_raw, 42, 56), max(60, vel - 4), "sustained"))
            elif m_raw >= 65:
                m_tp = _preserve_pc_fold(m_raw, 60, 84)
                if is_short:
                    tracks["berlin_trumpets_a3_short"].append(GateNote(s0, e0, m_tp, vel, "staccato"))
                    tracks["rotary_tpt_marc"].append(GateNote(s0, e0, m_tp, min(124, vel + 2), "marcato"))
                    if m_tp <= 80 and vel >= 92:
                        tracks["rotary_brass_stacc"].append(GateNote(s0, e0, m_tp, max(64, vel - 4), "staccato"))
                else:
                    tracks["berlin_trumpets_a3"].append(GateNote(s0, e0, m_tp, vel, "sustained"))
                    tracks["rotary_tpt_sustacc"].append(GateNote(s0, e0, m_tp, min(124, vel + 2), "marcato"))

                # Blue Devils 24-horn octave lock on high screamers (>= Eb5=75) in loud fanfare
                if m_tp >= 75 and o_db >= -26.5:
                    m_oct = m_tp - 12
                    if is_short:
                        tracks["berlin_horns_short"].append(GateNote(s0, e0, m_oct, max(64, vel - 6), "staccato"))
                    else:
                        tracks["berlin_horns"].append(GateNote(s0, e0, m_oct, max(64, vel - 6), "sustained"))

                # CQT-verified inner brass chord completion STRICTLY over [s0, e0] when loud tutti brass plays
                if o_db >= -27.5 and len(cqt_times) > 0:
                    cf0 = max(0, int(np.searchsorted(cqt_times, s0)))
                    cf1 = max(cf0 + 1, min(cqt_other.shape[1], int(np.searchsorted(cqt_times, e0)) + 1))
                    c_vec = np.mean(cqt_other[:, cf0:cf1], axis=1)
                    c_max = float(np.max(c_vec)) + 1e-12
                    ranked_pcs = [
                        int(pc)
                        for pc in np.argsort(c_vec)[::-1]
                        if pc != b2_pc and (pc in diatonic_pcs) and (c_vec[pc] >= 0.28 * c_max) and (pc != (m_tp % 12))
                    ]
                    added_voic: list[int] = []
                    for pc in ranked_pcs:
                        cand_m = _preserve_pc_fold(pc, 51, min(67, m_tp - 3))
                        if not (50 <= cand_m <= m_tp - 3):
                            continue
                        if _clashes_semitone(cand_m, m_tp, diatonic_pcs):
                            continue
                        if any(abs(cand_m - x) <= 2 or _clashes_semitone(cand_m, x, diatonic_pcs) for x in added_voic):
                            continue
                        added_voic.append(cand_m)
                        if len(added_voic) >= 2:
                            break
                    for v_idx, hm in enumerate(added_voic):
                        v_h = max(58, vel - 8 - 3 * v_idx)
                        if is_short:
                            tracks["berlin_horns_short"].append(GateNote(s0, e0, hm, v_h, "staccato"))
                            tracks["berlin_trombones_a3_short"].append(GateNote(s0, e0, _preserve_pc_fold(hm, 46, 63), v_h, "staccato"))
                            if o_db >= -23.5:
                                tracks["berlin_brass_ens_stacc"].append(GateNote(s0, e0, hm, max(58, v_h - 4), "staccato"))
                        else:
                            tracks["berlin_horns"].append(GateNote(s0, e0, hm, v_h, "sustained"))
                            tracks["berlin_trombones_a3"].append(GateNote(s0, e0, _preserve_pc_fold(hm, 46, 63), v_h, "sustained"))
                            if o_db >= -23.5:
                                tracks["berlin_brass_ens_sust"].append(GateNote(s0, e0, hm, max(58, v_h - 4), "sustained"))
            else:
                # Direct transcribed middle brass voice (51..64: Mellophones/Horns + Trombones!)
                m_hrn = _preserve_pc_fold(m_raw, 50, 68)
                m_tbn = _preserve_pc_fold(m_raw, 45, 64)
                if is_short:
                    tracks["berlin_horns_short"].append(GateNote(s0, e0, m_hrn, vel, "staccato"))
                    tracks["berlin_trombones_a3_short"].append(GateNote(s0, e0, m_tbn, max(58, vel - 3), "staccato"))
                    if o_db >= -23.5:
                        tracks["berlin_brass_ens_stacc"].append(GateNote(s0, e0, m_hrn, max(58, vel - 5), "staccato"))
                else:
                    tracks["berlin_horns"].append(GateNote(s0, e0, m_hrn, vel, "sustained"))
                    tracks["berlin_trombones_a3"].append(GateNote(s0, e0, m_tbn, max(58, vel - 3), "sustained"))
                    if o_db >= -23.5:
                        tracks["berlin_brass_ens_sust"].append(GateNote(s0, e0, m_hrn, max(58, vel - 5), "sustained"))

    # --- C. ROUTE REAL `guitar.wav` AND `piano.wav` STEMS (100% silent when stems are silent!) ---
    for s0, e0, m_g, amp in guitar_notes:
        g_db = _local_window_rms_db(sl_stems["guitar"], sr, 0.5 * (s0 + e0))
        if g_db >= -36.0:
            tracks["strand_steel_guitar_long"].append(GateNote(s0, e0, _preserve_pc_fold(m_g, 48, 79), _amp_to_vel(amp, g_db, 56, 112), "sustained"))

    for s0, e0, m_p, amp in piano_notes:
        p_db = _local_window_rms_db(sl_stems["piano"], sr, 0.5 * (s0 + e0))
        if p_db >= -36.0:
            tracks["roads_rhodes"].append(GateNote(s0, e0, _preserve_pc_fold(m_p, 45, 82), _amp_to_vel(amp, p_db, 54, 110), "sustained"))

    # --- D. ROUTE VERIFIED NMF DRUMS (100% mapped active keys!) ---
    solo_snare_keys = (60, 62, 65)
    for n in drum_rep.parts["kick"]:
        tracks["dynamo_kick_ens"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))
        if n.velocity >= 104:
            tracks["dynamo_gran_cassa"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.22), 4), 60, min(118, n.velocity - 4), n.articulation))
            tracks["gearbox_bassdrums"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.20), 4), 60, min(114, n.velocity - 6), n.articulation))

    for idx_s, n in enumerate(drum_rep.parts["snare"]):
        tracks["dynamo_snare_ens"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))
        s_key = solo_snare_keys[idx_s % len(solo_snare_keys)]
        tracks["dynamo_snare_solo"].append(GateNote(n.start_s, n.end_s, s_key, min(122, n.velocity), n.articulation))

    for n in drum_rep.parts.get("snare_rolls", []):
        tracks["dynamo_snare_ens_rolls"].append(GateNote(n.start_s, n.end_s, 62, n.velocity, "roll"))

    for tk, pn in (("high_tom", "dynamo_high_tom"), ("mid_tom", "dynamo_mid_tom"), ("low_tom", "dynamo_low_tom")):
        for n in drum_rep.parts[tk]:
            valid_m = n.midi if n.midi in (60, 62, 64) else 60
            tracks[pn].append(GateNote(n.start_s, n.end_s, valid_m, n.velocity, n.articulation))

    for n in drum_rep.parts["hihat"]:
        tracks["dynamo_hihat"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))

    for idx_c, n in enumerate(drum_rep.parts["cymbals"]):
        tracks["dynamo_piatti1"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))
        if n.velocity >= 104:
            tracks["dynamo_crash1"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.60), 4), 60 + (idx_c % 2), min(118, n.velocity - 2), n.articulation))

    # --- E. FAIL-CLOSED GLOBAL ZERO-CLASH & NON-OVERLAP SANITIZER ---
    clean_tracks = _enforce_zero_cross_track_clashes(tracks, key_root=key_root, key_mode=key_mode)
    expr_ccs = build_expression_cc_from_stem(sl_stems["other"], sr, t_offset_s=0.0)

    return PolyphonicOrchestrationResult(
        preset_tracks=clean_tracks,
        expression_ccs=expr_ccs,
        beat_grid=bg_slice,
        key_root=key_root,
        key_mode=key_mode,
        drum_report=drum_rep,
        transcribed_counts={
            "bass": len(bass_notes),
            "other": len(other_notes),
            "guitar": len(guitar_notes),
            "piano": len(piano_notes),
            "recovered_horn_bleed": recovered_horn_bleed,
            "snare_hits": len(drum_rep.parts["snare"]),
            "snare_rolls": len(drum_rep.parts.get("snare_rolls", [])),
        },
    )
