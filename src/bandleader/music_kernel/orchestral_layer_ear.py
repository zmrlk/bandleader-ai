"""Cryo-EM Multi-Layer Blind Orchestral Ear & Conducted SINE Orchestrator (v7, backward-compatible v5 API).

Implements the unanimous 4/4 Council #8, #9, and #10 ("Rada Molekularna / Cryo-EM") architecture —
100% general (zero song-specific rules, zero score data in `src/`):

  0. Regime-Aware Segmented Neural `TempoMap` Clock (`SegmentedClockV2`):
     - Runs `beat_this` (CPJKU, MIT, zero `soxr`) on the full track first, separating
       `SILENCE_TAIL`, `SOLO_VOCAL_BREAK`, `RUBATO_NO_PULSE`, and `GROOVE_PULSE`.
     - Bidirectionally merges `0.5x` half-bars (`~0.82 s`), splits `2x` double-bars (`~3.28 s`),
       bridges short a-tempo vocal breaks in phase, and segments rubato intros/codas by harmonic
       novelty + breath valleys (eliminating `0.08 s` glitches and `16.6 s` outro mega-bars).
  1. Non-Crystallographic Symmetry (NCS) Class Averaging & Functional Harmony HMM:
     - Clusters repeated/symmetric groove bars (`cosine >= 0.86`, weighted against vocal bleed)
       to denoise beat-synchronous harmonic chroma while honoring per-bar key modulations.
     - Zero mixing of `vocals.wav` into `other.wav` (eliminating vocal-formant brass hallucinations).
  2. Strict Vertical Lattice Lock & 8-Archetype Mutual-Exclusion Texture Grammar (`MolProbity` for Music):
     - `H0_TACET_BREATH`, `H1_RUBATO_CHORALE`, `H2_VOCAL_SUPPORT_PAD`, `H3_UNISON_RIFF`,
       `H4_PEDAL_SHOUT_4BEAT`, `H5_STOP_TIME_STINGER`, `H6_DIALOGUE_CALL_SWELL`, `H7_CRESCENDO_TUTTI`.
     - Every groove attack locks strictly onto the bar's discrete subdivision grid (`0 ms` free-floating
       drift before `ConductorEngine` micro-pocket), short plunger calls are strictly monophonic `a2`
       unisons resolving onto grid-locked Beat-3 half-note swells, unison riffs forbid 3-note chords,
       and vocal verses tuck warm horn/string shells below the singer.
  3. Flat-Top Log-Frequency Harmonic Comb & Drum-Wiener De-Aliasing before Layer C:
     - Subtracts 2nd–10th harmonics of active bass/brass fundamentals (`±33 cents` flat-top zero)
       and forbids `m-4` vs `m-3` oboe-clarinet minor-2nd steric clashes.

Pure Python / NumPy / SciPy / ONNXRuntime / PyTorch (`beat_this` MIT) — zero `librosa`, zero `soxr`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft

from bandleader.drum_director.rudiment_engine import DrumHit
from bandleader.music_kernel.conductor import (
    ConductorRole,
    compile_hermite_cc_arc,
    conduct_symbolic_tracks,
)
from bandleader.music_kernel.cryo_ear_refiner import (
    AcousticRegime,
    BarTextureArchetype,
    compute_bar_symmetry_consensus,
    dealias_upper_woodwind_residual,
    extract_segmented_beat_grid_v2,
)
from bandleader.music_kernel.voice_stream_ear import _snap_to_bar_lattice, decompose_polyphonic_voice_streams
from bandleader.music_kernel.drum_ear_nmf import DrumDecompositionReport, transcribe_drums_spectral_nmf
from bandleader.music_kernel.ear_gate import (
    GateNote,
    _local_window_rms_db,
    compute_harmonic_chroma,
    scale_pitch_classes,
)
from bandleader.music_kernel.functional_ear import (
    BeatGrid,
    ChordBeat,
    decode_beat_chords_hmm,
    decode_global_key_trajectory,
    extract_beat_grid,
)
from bandleader.music_kernel.phrase_composer import CCEvent
from bandleader.music_kernel.polyphonic_ear import (
    _BP_ANNOT_FRAMES,
    _BP_AUDIO_SAMPLES,
    _BP_FFT_HOP,
    _BP_MIDI_OFFSET,
    _BP_OVERLAP_FRAMES,
    _BP_SR,
    _compute_fast_db_curve,
    _get_bp_session,
    _preserve_pc_fold,
    _trim_and_stitch_stem_notes,
    build_expression_cc_from_stem,
    run_basic_pitch_onnx,
)


@dataclass(frozen=True)
class SegmentedClockReport:
    beat_grid: BeatGrid
    clock_source: str
    fast_tempo_bpm: float
    bar_windows_s: tuple[tuple[float, float], ...]
    bar_subdivisions: tuple[str, ...]
    bar_regimes: tuple[AcousticRegime, ...] = ()


def extract_segmented_beat_grid(
    full_mix_mono: np.ndarray,
    sr: int,
    *,
    slice_start_s: float = 0.0,
    slice_end_s: float | None = None,
    groove_ref_mono: np.ndarray | None = None,
    stems_full_mono: dict[str, np.ndarray] | None = None,
    allow_dsp_fallback: bool = False,
) -> SegmentedClockReport:
    """Run `SegmentedClockV2` on full stems (or fallback mix wrapper) and return `SegmentedClockReport`."""
    if stems_full_mono is not None:
        rep2 = extract_segmented_beat_grid_v2(
            stems_full_mono,
            sr,
            slice_start_s=slice_start_s,
            slice_end_s=slice_end_s,
            allow_dsp_fallback=allow_dsp_fallback,
            dsp_fallback_fn=extract_beat_grid,
        )
    else:
        y = np.asarray(full_mix_mono, dtype=np.float64)
        if y.ndim > 1:
            y = y.mean(axis=1)
        g = np.asarray(groove_ref_mono if groove_ref_mono is not None else y, dtype=np.float64)
        synth_stems = {
            "drums": g,
            "bass": g * 0.5,
            "other": y,
            "vocals": np.zeros_like(y),
            "piano": np.zeros_like(y),
            "guitar": np.zeros_like(y),
        }
        rep2 = extract_segmented_beat_grid_v2(
            synth_stems,
            sr,
            slice_start_s=slice_start_s,
            slice_end_s=slice_end_s,
            allow_dsp_fallback=allow_dsp_fallback,
            dsp_fallback_fn=extract_beat_grid,
        )
    return SegmentedClockReport(
        beat_grid=rep2.beat_grid,
        clock_source=rep2.clock_source,
        fast_tempo_bpm=rep2.fast_tempo_bpm,
        bar_windows_s=rep2.bar_windows_s,
        bar_subdivisions=rep2.bar_subdivisions,
        bar_regimes=rep2.bar_regimes,
    )


def _run_basic_pitch_matrices(
    audio_mono: np.ndarray,
    sr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return full Basic Pitch ONNX posteriorgrams `(notes [T,88], onsets [T,88], contours [T,264], frame_times [T])`.

    Includes full tail padding so long tracks (e.g. 183.85 s) never truncate the last 1.2 s of frames.
    """
    y = np.asarray(audio_mono, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur_s = len(y) / float(sr)
    if len(y) < int(0.08 * sr) or float(np.max(np.abs(y))) < 1e-5:
        z88 = np.zeros((1, 88), dtype=np.float32)
        z264 = np.zeros((1, 264), dtype=np.float32)
        return z88, z88, z264, np.zeros(1, dtype=np.float64)

    if int(sr) != _BP_SR:
        g = math.gcd(_BP_SR, int(sr))
        y22 = resample_poly(y, _BP_SR // g, int(sr) // g).astype(np.float32)
    else:
        y22 = y.astype(np.float32)

    orig_len = int(y22.shape[0])
    overlap_len = _BP_OVERLAP_FRAMES * _BP_FFT_HOP
    hop_size = _BP_AUDIO_SAMPLES - overlap_len
    # Pad both head (`overlap_len // 2`) AND tail (`_BP_AUDIO_SAMPLES`) so the final seconds are never dropped!
    padded = np.concatenate(
        [
            np.zeros(overlap_len // 2, dtype=np.float32),
            y22,
            np.zeros(_BP_AUDIO_SAMPLES, dtype=np.float32),
        ]
    )

    windows: list[np.ndarray] = []
    for i in range(0, orig_len + overlap_len // 2, hop_size):
        w = padded[i : i + _BP_AUDIO_SAMPLES]
        if len(w) < _BP_AUDIO_SAMPLES:
            w = np.pad(w, (0, _BP_AUDIO_SAMPLES - len(w)))
        windows.append(w[:, None])

    batch = np.stack(windows, axis=0).astype(np.float32)
    sess = _get_bp_session()
    notes_raw, onsets_raw, contours_raw = sess.run(
        ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
        {"serving_default_input_2:0": batch},
    )
    n_olap = _BP_OVERLAP_FRAMES // 2
    notes_cat = notes_raw[:, n_olap:-n_olap, :].reshape(-1, 88)
    onsets_cat = onsets_raw[:, n_olap:-n_olap, :].reshape(-1, 88)
    contours_cat = contours_raw[:, n_olap:-n_olap, :].reshape(-1, 264)

    # Effective frame rate of Basic Pitch unwrapped windows: `(BP_ANNOT_FRAMES - BP_OVERLAP_FRAMES)` frames per `hop_size` audio samples
    frames_per_win = notes_raw.shape[1] - 2 * n_olap
    sec_per_frame = (hop_size / float(_BP_SR)) / float(max(1, frames_per_win))
    n_out = min(notes_cat.shape[0], max(1, int(math.ceil(dur_s / sec_per_frame))))

    notes = notes_cat[:n_out, :].copy()
    onsets = onsets_cat[:n_out, :].copy()
    contours = contours_cat[:n_out, :].copy()
    frame_times = np.arange(n_out, dtype=np.float64) * sec_per_frame
    return notes, onsets, contours, frame_times


BLIND_TRACK_CONDUCTOR_ROLES: dict[str, ConductorRole] = {
    "berlin_basses":             ConductorRole.LOW_FOUNDATION,
    "berlin_basses_spicc":       ConductorRole.LOW_FOUNDATION,
    "berlin_celli_a5":           ConductorRole.LOW_FOUNDATION,
    "berlin_tuba_sust":          ConductorRole.LOW_FOUNDATION,
    "berlin_tuba_short":         ConductorRole.LOW_FOUNDATION,
    "berlin_trombones_a3":       ConductorRole.LOW_FOUNDATION,
    "berlin_trombones_a3_short": ConductorRole.LOW_FOUNDATION,
    "rotary_tbn_sustacc":        ConductorRole.LOW_FOUNDATION,
    "rotary_bari_marc":          ConductorRole.LOW_FOUNDATION,
    "berlin_bass_clarinet_sust": ConductorRole.LOW_FOUNDATION,
    "berlin_bassoon_sust":       ConductorRole.LOW_FOUNDATION,
    "berlin_bassoon_short":      ConductorRole.LOW_FOUNDATION,
    "berlin_contrabassoon_sust": ConductorRole.LOW_FOUNDATION,
    "berlin_contrabassoon_short":ConductorRole.LOW_FOUNDATION,
    "berlin_timpani":            ConductorRole.LOW_FOUNDATION,
    "rotary_tpt_sustacc":        ConductorRole.FOREGROUND_LEAD,
    "rotary_tpt_marc":           ConductorRole.FOREGROUND_LEAD,
    "rotary_tpt_fall":           ConductorRole.FOREGROUND_LEAD,
    "rotary_tpt_mute_sustacc":   ConductorRole.FOREGROUND_LEAD,
    "rotary_tpt_mute_marc":      ConductorRole.FOREGROUND_LEAD,
    "rotary_tpt_mute_fall":      ConductorRole.FOREGROUND_LEAD,
    "berlin_horns":              ConductorRole.FOREGROUND_LEAD,
    "rotary_brass_sustacc":      ConductorRole.BRASS_CHOIR,
    "rotary_brass_marc_long":    ConductorRole.BRASS_CHOIR,
    "rotary_brass_stacc":        ConductorRole.BRASS_CHOIR,
    "rotary_brass_fall":         ConductorRole.BRASS_CHOIR,
    "berlin_trumpets_a3":        ConductorRole.BRASS_CHOIR,
    "berlin_trumpets_a3_short":  ConductorRole.BRASS_CHOIR,
    "berlin_horns_short":        ConductorRole.BRASS_CHOIR,
    "berlin_brass_ens_sust":     ConductorRole.BRASS_CHOIR,
    "berlin_brass_ens_stacc":    ConductorRole.BRASS_CHOIR,
    "berlin_english_horn_sust":  ConductorRole.BRASS_CHOIR,
    "rotary_sax_marc":           ConductorRole.BRASS_CHOIR,
    "berlin_violins_a8":         ConductorRole.HARMONIC_BED,
    "berlin_violas_a5":          ConductorRole.HARMONIC_BED,
    "berlin_harp":               ConductorRole.HARMONIC_BED,
    "berlin_vibraphone":         ConductorRole.HARMONIC_BED,
    "berlin_tubular_bells":      ConductorRole.HARMONIC_BED,
    "strand_steel_guitar_long":  ConductorRole.HARMONIC_BED,
    "roads_rhodes":              ConductorRole.HARMONIC_BED,
    "berlin_flute_sust":         ConductorRole.ORNAMENT_COLOR,
    "berlin_flute_short":        ConductorRole.ORNAMENT_COLOR,
    "berlin_clarinet_sust":      ConductorRole.ORNAMENT_COLOR,
    "berlin_clarinet_short":     ConductorRole.ORNAMENT_COLOR,
    "berlin_oboe_sust":          ConductorRole.ORNAMENT_COLOR,
    "berlin_piccolo_short":      ConductorRole.ORNAMENT_COLOR,
    "berlin_strings_spicc":      ConductorRole.ORNAMENT_COLOR,
    "berlin_glockenspiel":       ConductorRole.ORNAMENT_COLOR,
    "sfz_studio_dci_drums":      ConductorRole.RHYTHM_KIT,
}


@dataclass
class MultiLayerOrchestrationResult:
    preset_tracks: dict[str, list[GateNote]]
    expression_ccs: list[CCEvent]
    plunger_wah_ccs: list[CCEvent]
    clock_report: SegmentedClockReport
    key_root: int
    key_mode: str
    drum_report: DrumDecompositionReport
    layer_stats: dict[str, int | float | str | list]
    woodwind_ccs: list[CCEvent] = field(default_factory=list)
    studio_dci_drum_hits: list[DrumHit] = field(default_factory=list)
    track_conductor_roles: dict[str, ConductorRole] = field(default_factory=lambda: dict(BLIND_TRACK_CONDUCTOR_ROLES))
    bar_archetypes: list[str] = field(default_factory=list)
    vocal_active_by_bar: list[bool] = field(default_factory=list)
    allowed_chord_pcs_by_bar: list[set[int]] = field(default_factory=list)
    shout_windows_s: list[tuple[float, float]] = field(default_factory=list)
    dialogue_windows_s: list[tuple[float, float]] = field(default_factory=list)


def _select_clean_chord_voicing(
    fused_pc: np.ndarray,
    chord_prior_pcs: set[int],
    bass_pc: int | None,
    *,
    lead_midi_hint: int,
    max_voices: int = 3,
    allow_chromatic_planing: bool = True,
    prior_weight: float = 0.14,
    top_skyline_pc: int | None = None,
) -> list[int]:
    """Build a steric-clash-free big-band voicing (`<= max_voices`, `>= 3` st spacing, no unlicensed `b2`!)."""
    scores = fused_pc.copy()
    for pc in chord_prior_pcs:
        scores[pc % 12] += prior_weight
    if not allow_chromatic_planing:
        for pc in range(12):
            if pc not in chord_prior_pcs:
                scores[pc] *= 0.60

    ranked = [int(pc) for pc in np.argsort(scores)[::-1] if scores[pc] >= 0.24]
    if not ranked:
        ranked = [int(np.argmax(scores))]

    if bass_pc is not None:
        filtered = [
            pc for pc in ranked
            if min((pc - bass_pc) % 12, (bass_pc - pc) % 12) != 1 or fused_pc[pc] >= 0.72 or pc in chord_prior_pcs
        ]
        if filtered:
            ranked = filtered

    # Select distinct non-clashing chord pitch classes first, then voice them strictly TOP-DOWN from `top_skyline_pc` / `lead_midi_hint`!
    chosen_pcs: list[int] = []
    if top_skyline_pc is not None and scores[top_skyline_pc % 12] >= 0.30:
        chosen_pcs.append(int(top_skyline_pc % 12))
    for pc in ranked:
        if len(chosen_pcs) >= max_voices:
            break
        if pc in chosen_pcs:
            continue
        if any(min((pc - c) % 12, (c - pc) % 12) == 1 for c in chosen_pcs):
            continue
        chosen_pcs.append(pc)

    if not chosen_pcs:
        chosen_pcs = [ranked[0]]

    # Fold all chosen chord tones near `lead_midi_hint` and sort DESCENDING so Lead Trumpet ALWAYS gets the true highest chord tone!
    lead_pc = chosen_pcs[0]
    m_lead = _preserve_pc_fold(lead_pc, max(64, lead_midi_hint - 5), min(82, lead_midi_hint + 5))
    voicing = [m_lead]
    for pc in chosen_pcs[1:]:
        cand_hi = _preserve_pc_fold(pc, max(50, m_lead - 14), min(81, m_lead + 5))
        if all(abs(cand_hi - v) >= 3 for v in voicing):
            voicing.append(cand_hi)
        else:
            cand_lo = _preserve_pc_fold(pc, 48, min(voicing) - 3)
            if all(abs(cand_lo - v) >= 3 for v in voicing):
                voicing.append(cand_lo)
    voicing.sort(reverse=True)
    return voicing


def transcribe_and_orchestrate_multilayer_v5(
    stems_mono: dict[str, np.ndarray],
    sr: int,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    forced_key: tuple[int, str] | None = None,
    allow_dsp_clock_fallback: bool = False,
    precomputed_clock: SegmentedClockReport | None = None,
) -> MultiLayerOrchestrationResult:
    """Cryo-EM Blind Multi-Layer Orchestral Ear & Non-March SINE Orchestrator (v7 engine, v5-compatible entrypoint)."""
    n_total = min(len(v) for v in stems_mono.values() if len(v) > 0)
    t_end = min(float(n_total) / float(sr), float(end_s) if end_s is not None else float(n_total) / float(sr))
    t_start = max(0.0, min(float(start_s), t_end - 0.5))
    i0 = int(round(t_start * sr))
    i1 = int(round(t_end * sr))
    dur_s = (i1 - i0) / float(sr)

    sl = {k: np.asarray(v[i0:i1], dtype=np.float64) for k, v in stems_mono.items()}
    voc = sl.get("vocals", np.zeros_like(sl["other"]))
    pno = sl.get("piano", np.zeros_like(sl["other"]))
    gtr = sl.get("guitar", np.zeros_like(sl["other"]))

    # 1. Regime-Aware Segmented Neural Clock on FULL track (`0.5x` merge + `2x` split + rubato novelty segmentation!)
    clock_rep = (
        precomputed_clock
        if precomputed_clock is not None
        else extract_segmented_beat_grid(
            sl["other"],
            sr,
            slice_start_s=t_start,
            slice_end_s=t_end,
            stems_full_mono=stems_mono,
            allow_dsp_fallback=allow_dsp_clock_fallback,
        )
    )
    n_bars = len(clock_rep.bar_windows_s)
    bar_regimes = (
        clock_rep.bar_regimes
        if len(clock_rep.bar_regimes) == n_bars
        else tuple(AcousticRegime.GROOVE_PULSE for _ in range(n_bars))
    )

    # 2. Global + Per-Bar Key Trajectory (`Eb minor -> Bb major` modulation aware, 100% vocal-free!)
    if forced_key is not None:
        key_root, key_mode = int(forced_key[0]) % 12, forced_key[1]
        key_by_bar = [(key_root, key_mode) for _ in range(n_bars)]
    else:
        harm_full = (
            np.asarray(stems_mono["bass"][:n_total], dtype=np.float64)
            + np.asarray(stems_mono["other"][:n_total], dtype=np.float64)
            + np.asarray(stems_mono.get("piano", np.zeros(n_total))[:n_total], dtype=np.float64)
            + np.asarray(stems_mono.get("guitar", np.zeros(n_total))[:n_total], dtype=np.float64)
        )
        c_times_full, chroma_full = compute_harmonic_chroma(harm_full, sr, hop_s=0.05)
        full_bg = (
            clock_rep.beat_grid
            if (t_start <= 0.05 and (n_total / float(sr) - t_end) <= 0.5 and len(clock_rep.beat_grid.beat_times_s) >= 24)
            else extract_segmented_beat_grid(
                harm_full,
                sr,
                slice_start_s=0.0,
                slice_end_s=None,
                stems_full_mono=stems_mono,
                allow_dsp_fallback=True,
            ).beat_grid
        )
        key_root, key_mode, full_key_traj = decode_global_key_trajectory(c_times_full, chroma_full, full_bg, mod_penalty=2.6)
        full_dbs = list(full_bg.downbeat_indices)
        full_bts = list(full_bg.beat_times_s)
        key_by_bar = []
        for bs, be in clock_rep.bar_windows_s:
            abs_mid = t_start + 0.5 * (bs + be)
            chosen = (key_root, key_mode)
            for k_i, dbi in enumerate(full_dbs):
                if dbi < len(full_bts):
                    t_db0 = full_bts[dbi]
                    t_db1 = full_bts[full_dbs[k_i + 1]] if (k_i + 1 < len(full_dbs) and full_dbs[k_i + 1] < len(full_bts)) else 1e9
                    if t_db0 <= abs_mid < t_db1 and k_i < len(full_key_traj):
                        chosen = (full_key_traj[k_i][0], full_key_traj[k_i][1])
                        break
            key_by_bar.append(chosen)

    # 3. Beat-Synchronous Functional Chord HMM + NCS Bar-Symmetry Consensus (100% vocal-free!)
    harm_slice = sl["other"] + pno + gtr
    h_cqt_t, h_cqt = compute_harmonic_chroma(harm_slice, sr, hop_s=0.035, fmin_hz=65.0, fmax_hz=2100.0)
    b_cqt_t, b_cqt = compute_harmonic_chroma(sl["bass"], sr, hop_s=0.035, fmin_hz=36.0, fmax_hz=245.0)
    chords_hmm: list[ChordBeat] = decode_beat_chords_hmm(
        h_cqt_t, h_cqt, clock_rep.beat_grid, key_root, key_mode, bass_chroma=b_cqt
    )

    def _chord_pcs_at(t_q: float, b_idx: int) -> set[int]:
        for cb in chords_hmm:
            if cb.start_s <= t_q < cb.end_s:
                return set(cb.chord_pcs)
        if chords_hmm:
            nearest_cb = min(chords_hmm, key=lambda cb: abs(0.5 * (cb.start_s + cb.end_s) - t_q))
            if abs(0.5 * (nearest_cb.start_s + nearest_cb.end_s) - t_q) <= 0.60:
                return set(nearest_cb.chord_pcs)
        kr_b, km_b = key_by_bar[b_idx]
        return set(scale_pitch_classes(kr_b, km_b))

    vocal_active_by_bar: list[bool] = []
    for bs, be in clock_rep.bar_windows_s:
        mid_b = 0.5 * (bs + be)
        hw = max(0.22, 0.44 * (be - bs))
        v_db = _local_window_rms_db(voc, sr, mid_b, half_win_s=hw)
        o_db = _local_window_rms_db(harm_slice, sr, mid_b, half_win_s=hw)
        # Singer is foreground when vocals >= -24.5 dB and within -5.5 dB of full accompaniment (`other+piano+guitar`)
        vocal_active_by_bar.append(bool(v_db >= -24.5 and (v_db - o_db) >= -5.5))

    denoised_bar_chroma, symmetry_clusters = compute_bar_symmetry_consensus(
        h_cqt,
        b_cqt,
        h_cqt_t,
        clock_rep.bar_windows_s,
        bar_regimes,
        vocal_active_by_bar,
    )

    # 4. NMF Drum Ear (`gamma_kick` click subtraction + sub-bar silence & applause gate)
    drum_rep = transcribe_drums_spectral_nmf(sl["drums"], sr, clock_rep.beat_grid, tacet_db=-38.0)

    # 5. Pure Vocal-Free Band-Split of full harmonic accompaniment `harm_slice = other + piano + guitar`
    sos_low = butter(4, 250.0, btype="lowpass", fs=sr, output="sos")
    sos_mid = butter(4, [195.0, 1750.0], btype="bandpass", fs=sr, output="sos")
    ot_low = sosfiltfilt(sos_low, harm_slice)
    ot_mid = sosfiltfilt(sos_mid, harm_slice)

    tracks: dict[str, list[GateNote]] = {
        "berlin_basses": [],
        "berlin_basses_spicc": [],
        "berlin_tuba_sust": [],
        "berlin_tuba_short": [],
        "berlin_bass_clarinet_sust": [],
        "berlin_bassoon_sust": [],
        "berlin_bassoon_short": [],
        "berlin_contrabassoon_sust": [],
        "berlin_contrabassoon_short": [],
        "rotary_tbn_sustacc": [],
        "rotary_bari_marc": [],
        "rotary_sax_marc": [],
        "berlin_timpani": [],
        "rotary_brass_sustacc": [],
        "rotary_brass_marc_long": [],
        "rotary_brass_stacc": [],
        "rotary_brass_fall": [],
        "rotary_tpt_marc": [],
        "rotary_tpt_sustacc": [],
        "rotary_tpt_fall": [],
        "rotary_tpt_mute_marc": [],
        "rotary_tpt_mute_sustacc": [],
        "rotary_tpt_mute_fall": [],
        "berlin_trumpets_a3": [],
        "berlin_trumpets_a3_short": [],
        "berlin_horns": [],
        "berlin_horns_short": [],
        "berlin_trombones_a3": [],
        "berlin_trombones_a3_short": [],
        "berlin_brass_ens_sust": [],
        "berlin_brass_ens_stacc": [],
        "berlin_english_horn_sust": [],
        "berlin_piccolo_short": [],
        "berlin_flute_sust": [],
        "berlin_flute_short": [],
        "berlin_oboe_sust": [],
        "berlin_clarinet_sust": [],
        "berlin_clarinet_short": [],
        "berlin_violins_a8": [],
        "berlin_violas_a5": [],
        "berlin_celli_a5": [],
        "berlin_strings_spicc": [],
        "berlin_harp": [],
        "berlin_vibraphone": [],
        "berlin_glockenspiel": [],
        "berlin_tubular_bells": [],
        "strand_steel_guitar_long": [],
        "roads_rhodes": [],
        "dynamo_kick_ens": [],
        "gearbox_bassdrums": [],
        "dynamo_gran_cassa": [],
        "dynamo_snare_solo": [],
        "dynamo_snare_ens": [],
        "dynamo_snare_ens_rolls": [],
        "dynamo_high_tom": [],
        "dynamo_mid_tom": [],
        "dynamo_low_tom": [],
        "dynamo_hihat": [],
        "gearbox_tambourine": [],
        "dynamo_piatti1": [],
        "dynamo_crash1": [],
    }

    # Precompute 4-Stream Polyphonic Harmonic-Temporal Decomposition (`v8` Core Ear on PyTorch MPS / CPU fallback)
    mid_cqt_t, mid_cqt = compute_harmonic_chroma(ot_mid, sr, hop_s=0.025, fmin_hz=195.0, fmax_hz=1650.0)
    mid_db_curve, mid_dt = _compute_fast_db_curve(ot_mid, sr, hop_s=0.015)

    pedal_bars_detected = 0
    riff_bars_detected = 0
    plunger_events_count = 0
    fall_events_count = 0
    chromatic_brass_pcs_emitted: set[int] = set()
    plunger_wah_ccs: list[CCEvent] = [CCEvent(0.0, 1, 96), CCEvent(0.0, 11, 92)]

    bar_archetypes: list[BarTextureArchetype] = []
    allowed_chord_pcs_by_bar: list[set[int]] = []
    shout_windows_s: list[tuple[float, float]] = []
    dialogue_windows_s: list[tuple[float, float]] = []

    for b_idx, (bs, be) in enumerate(clock_rep.bar_windows_s):
        bdur = be - bs
        bar_prior_pcs = _chord_pcs_at(bs + 0.25 * bdur, b_idx) | _chord_pcs_at(bs + 0.75 * bdur, b_idx)
        allowed_chord_pcs_by_bar.append(set(bar_prior_pcs))

    stream_dec = decompose_polyphonic_voice_streams(
        sl,
        sr,
        bar_windows_s=clock_rep.bar_windows_s,
        bar_regimes=bar_regimes,
        key_by_bar=key_by_bar,
        chord_pcs_by_bar=allowed_chord_pcs_by_bar,
        vocal_active_by_bar=vocal_active_by_bar,
        prefer_mps=True,
    )

    # =========================================================================
    # MULTI-TIMESCALE 4-STREAM ORCHESTRAL ROUTER (`V1_BASS .. V4_WOODWIND`)
    # =========================================================================
    groove_bar_spans: list[tuple[int, float, float, bool]] = []  # (b_idx, bs, max_active_end_s, is_vocal_pad)

    for b_idx, (bs, be) in enumerate(clock_rep.bar_windows_s):
        bdur = be - bs
        mid_b = 0.5 * (bs + be)
        hw = max(0.20, 0.45 * bdur)
        reg = bar_regimes[b_idx]

        d_bar_db = _local_window_rms_db(sl["drums"], sr, mid_b, half_win_s=hw)
        b_bar_db = _local_window_rms_db(sl["bass"], sr, mid_b, half_win_s=hw)
        o_bar_db = _local_window_rms_db(harm_slice, sr, mid_b, half_win_s=hw)
        voc_act = vocal_active_by_bar[b_idx]

        # --- H0: SILENCE / TRUE SOLO VOCAL BREAK / SOLO DRUM PICKUP / CELESTA BREATH ---
        if reg == AcousticRegime.SILENCE_TAIL or (
            reg == AcousticRegime.SOLO_VOCAL_BREAK and o_bar_db < -35.5 and b_bar_db < -36.5
        ) or (
            o_bar_db < -42.5 and b_bar_db < -38.0
        ):
            bar_archetypes.append(BarTextureArchetype.H0_TACET_BREATH)
            continue

        # --- H1: RUBATO CHORALE (Intro Ballad & Coda Fermata — pulseless warm chamber choir!) ---
        if reg in (AcousticRegime.RUBATO_NO_PULSE, AcousticRegime.SOLO_VOCAL_BREAK) or (d_bar_db < -44.0 and b_bar_db < -44.0):
            min_o_floor = -36.5 if voc_act else -42.5
            if o_bar_db < min_o_floor:
                bar_archetypes.append(BarTextureArchetype.H0_TACET_BREATH)
                continue

            if o_bar_db < -35.5:
                bar_archetypes.append(BarTextureArchetype.H0_TACET_BREATH)
                continue

            bar_archetypes.append(BarTextureArchetype.H1_RUBATO_CHORALE)
            c_h1 = np.mean(denoised_bar_chroma[b_idx][:, :2], axis=1)
            c_h2 = np.mean(denoised_bar_chroma[b_idx][:, 2:], axis=1)
            cos_12 = float(np.dot(c_h1, c_h2) / (np.linalg.norm(c_h1) * np.linalg.norm(c_h2) + 1e-12))
            sub_spans = [(bs, be, c_h1 + c_h2)] if (cos_12 >= 0.82 or bdur < 1.50) else [(bs, mid_b, c_h1), (mid_b, be, c_h2)]

            for sp_a, sp_b, c_vec in sub_spans:
                sp_end = sp_b - 0.02
                probe_t = sp_a + 0.35 * (sp_b - sp_a)
                while sp_end > sp_a + 0.45 and _local_window_rms_db(harm_slice, sr, sp_end - 0.12, half_win_s=0.14) < -39.0:
                    sp_end -= 0.12
                loc_odb = _local_window_rms_db(harm_slice, sr, probe_t, half_win_s=0.25)
                if loc_odb < min_o_floor or (sp_end - sp_a) < 0.32:
                    continue

                c_norm = c_vec / (float(np.max(c_vec)) + 1e-12)
                prior_sp = _chord_pcs_at(probe_t, b_idx)
                voicing_rub = _select_clean_chord_voicing(
                    c_norm, prior_sp, None, lead_midi_hint=69 if not voc_act else 65, max_voices=3, allow_chromatic_planing=False
                )
                vel_rub = int(round(max(58, min(110, 72 + (loc_odb + 33.0) * 2.2))))
                sa_r, se_r = round(sp_a, 4), round(sp_end, 4)

                tracks["berlin_violins_a8"].append(GateNote(sa_r, se_r, _preserve_pc_fold(voicing_rub[0], 62, 79), vel_rub, "sustained"))
                if len(voicing_rub) >= 2:
                    tracks["berlin_violas_a5"].append(GateNote(sa_r, se_r, _preserve_pc_fold(voicing_rub[1], 53, 72), max(50, vel_rub - 4), "sustained"))
                low_pc = voicing_rub[-1] % 12
                tracks["berlin_celli_a5"].append(GateNote(sa_r, se_r, _preserve_pc_fold(low_pc, 43, 59), max(52, vel_rub - 2), "sustained"))
                if loc_odb >= -29.5:
                    tracks["berlin_horns"].append(GateNote(sa_r, se_r, _preserve_pc_fold(voicing_rub[min(1, len(voicing_rub) - 1)], 48, 65), max(52, vel_rub - 4), "sustained"))
                if loc_odb >= -25.5:
                    tracks["berlin_basses"].append(GateNote(sa_r, se_r, _preserve_pc_fold(low_pc, 34, 48), max(56, vel_rub - 6), "sustained"))
                    tracks["rotary_brass_sustacc"].append(GateNote(sa_r, se_r, _preserve_pc_fold(voicing_rub[0], 56, 74), max(56, vel_rub - 6), "sustained"))
                arp_e = round(min(se_r, sa_r + 0.55), 4)
                tracks["berlin_harp"].append(GateNote(sa_r, arp_e, _preserve_pc_fold(voicing_rub[0], 55, 76), max(48, vel_rub - 4), "sustained"))
                tracks["berlin_vibraphone"].append(GateNote(sa_r, arp_e, _preserve_pc_fold(low_pc, 55, 74), max(46, vel_rub - 8), "sustained"))
            continue

        # --- GROOVE_PULSE BARS: Classify bar acoustic envelope for stop-time cut, vocal pad, dialogue vs shout ---
        mf0 = max(0, int(round(bs / mid_dt)))
        mf1 = min(len(mid_db_curve), int(round(be / mid_dt)))
        m_seg_db = mid_db_curve[mf0:mf1] if (mf1 - mf0 >= 4) else np.full(4, -60.0, dtype=np.float64)
        max_mid_db = float(np.max(m_seg_db))
        n_mseg = len(m_seg_db)
        q1_db = float(np.mean(m_seg_db[: max(1, n_mseg // 4)]))
        # True Beat-1 Stop-Time Stinger (e.g. Bars 12, 16, 25): BOTH `ot_mid` AND `bass` slam into silence (< -35.5 dB)
        # by Beat 2 (`0.33 * bdur`)! Beat 1-2 `0.60 s` Brass Falls + Woodwind Answers (Bars 19 & 21) are NOT stop-time stingers!
        post_b1_mid = m_seg_db[max(1, int(round(0.32 * n_mseg))) :]
        mid_tail_silent = float(np.mean(post_b1_mid < -35.2)) if len(post_b1_mid) > 0 else 0.0
        bass_q2_db = _local_window_rms_db(sl["bass"], sr, bs + 0.42 * bdur, half_win_s=0.14)
        bass_q3_db = _local_window_rms_db(sl["bass"], sr, bs + 0.72 * bdur, half_win_s=0.18)
        is_stop_time_bar = (
            (max_mid_db >= -31.5)
            and (q1_db >= -33.5)
            and (mid_tail_silent >= 0.78)
            and (bass_q2_db < -35.5)
            and (bass_q3_db < -36.5)
        )
        is_vocal_pad = bool(voc_act and o_bar_db < -25.2 and max_mid_db < -21.5)

        bar_bass = [bn for bn in stream_dec.bass_notes if bn.end_s > bs + 0.05 and bn.start_s < be - 0.05]
        bar_short_attacks = [
            bn for bn in bar_bass
            if bs - 0.04 <= bn.start_s < be - 0.04 and (min(bn.end_s, be) - max(bn.start_s, bs)) < 0.72
        ]
        has_long_hold_in_bar = any((min(bn.end_s, be) - max(bn.start_s, bs)) >= 0.84 for bn in bar_bass)
        if any(bn.duration_s >= 0.95 for bn in bar_bass):
            pedal_bars_detected += 1
        elif len(bar_bass) >= 3:
            riff_bars_detected += 1

        if is_stop_time_bar:
            bar_archetypes.append(BarTextureArchetype.H5_STOP_TIME_STINGER)
            groove_bar_spans.append((b_idx, bs, round(bs + min(0.30, 0.22 * bdur), 4), False))
        elif is_vocal_pad:
            bar_archetypes.append(BarTextureArchetype.H2_VOCAL_SUPPORT_PAD)
            groove_bar_spans.append((b_idx, bs, be, True))
        elif (
            len(bar_short_attacks) >= 3
            and (not has_long_hold_in_bar)
            and (not voc_act)
            and ((b_bar_db - o_bar_db) >= 3.2)
            and float(np.median([min(bn.end_s, be) - max(bn.start_s, bs) for bn in bar_short_attacks])) < 0.34
        ):
            bar_archetypes.append(BarTextureArchetype.H3_UNISON_RIFF)
            groove_bar_spans.append((b_idx, bs, be, False))
        elif o_bar_db >= -21.2 and not voc_act:
            bar_archetypes.append(BarTextureArchetype.H7_CRESCENDO_TUTTI)
            shout_windows_s.append((bs, be))
            groove_bar_spans.append((b_idx, bs, be, False))
        else:
            bar_archetypes.append(BarTextureArchetype.H6_DIALOGUE_CALL_SWELL)
            if not voc_act:
                dialogue_windows_s.append((bs, be))
            groove_bar_spans.append((b_idx, bs, be, False))

    groove_bar_map = {b_idx_g: (bs_g, max_e_g, is_vpad) for b_idx_g, bs_g, max_e_g, is_vpad in groove_bar_spans}

    def _active_groove_bar(t_mid: float, t_start_n: float) -> tuple[int, float, float, bool] | None:
        for b_idx_g, bs_g, max_e_g, is_vpad in groove_bar_spans:
            be_full = clock_rep.bar_windows_s[b_idx_g][1]
            if bs_g - 0.02 <= t_start_n < be_full - 0.02:
                if t_start_n >= max_e_g:
                    return None
                # Allow syncopated `4&` anticipations & multi-bar pedals to tie smoothly across normal groove barlines!
                # Only clip at `max_e_g` if this bar is a stop-time stinger (`max_e_g < be_full - 0.05`) OR the next bar is tacet/stop-time!
                eff_max_e = max_e_g
                if max_e_g >= be_full - 0.03:
                    k_nxt = b_idx_g + 1
                    while k_nxt in groove_bar_map:
                        nxt_bs, nxt_max_e, _ = groove_bar_map[k_nxt]
                        nxt_be = clock_rep.bar_windows_s[k_nxt][1]
                        if nxt_max_e < nxt_be - 0.03:
                            eff_max_e = nxt_max_e
                            break
                        eff_max_e = nxt_be
                        k_nxt += 1
                return b_idx_g, bs_g, eff_max_e, is_vpad
        return None

    # 1) Route Stream `V1_BASS` (`stream_dec.bass_notes` — unbroken walking half-notes, pedals, and low-brass triplets!)
    all_bass_notes = list(stream_dec.bass_notes)
    for idx_bn, bn in enumerate(all_bass_notes):
        g_info = _active_groove_bar(0.5 * (bn.start_s + bn.end_s), bn.start_s)
        if g_info is None:
            continue
        b_idx_g, bs_g, max_e_g, is_vpad = g_info
        be_full_b = clock_rep.bar_windows_s[b_idx_g][1]
        voc_act = vocal_active_by_bar[b_idx_g]
        ns0 = bn.start_s
        ne0 = round(min(bn.end_s, max_e_g), 4)
        ndur = ne0 - ns0
        if ndur < 0.085:
            continue

        near_kick = any(abs(k_n.start_s - ns0) <= 0.060 for k_n in drum_rep.parts["kick"])
        loc_o_chk = _local_window_rms_db(harm_slice, sr, 0.5 * (ns0 + ne0), half_win_s=0.09)
        loc_b_chk = _local_window_rms_db(sl["bass"], sr, 0.5 * (ns0 + ne0), half_win_s=0.08)
        if ndur < 0.145 and loc_o_chk < -40.0 and loc_b_chk < -31.5 and near_kick:
            continue

        m_tuba = _preserve_pc_fold(bn.midi, 33, 50)
        m_cb = _preserve_pc_fold(bn.midi, 33, 51)
        vel_b = bn.velocity

        # Route to crisp `spiccato / tuba_short` ONLY when part of a genuine >=3-note contiguous fast riff in the bar!
        bar_short_ns = [
            x for x in all_bass_notes
            if bs_g - 0.04 <= x.start_s < be_full_b + 0.02 and x.duration_s < 0.24
        ]
        has_tight_neighbor = (
            (idx_bn > 0 and all_bass_notes[idx_bn - 1].duration_s < 0.24 and (bn.start_s - all_bass_notes[idx_bn - 1].end_s) <= 0.12)
            or (idx_bn + 1 < len(all_bass_notes) and all_bass_notes[idx_bn + 1].duration_s < 0.24 and (all_bass_notes[idx_bn + 1].start_s - bn.end_s) <= 0.12)
        )
        is_riff_bar = bar_archetypes[b_idx_g] == BarTextureArchetype.H3_UNISON_RIFF
        use_short_riff = (len(bar_short_ns) >= 3 and has_tight_neighbor and ndur < 0.235) or (is_riff_bar and ndur < 0.65)

        if use_short_riff:
            g_end = round(ns0 + min(ndur, 0.22), 4)
            tracks["berlin_basses_spicc"].append(GateNote(ns0, g_end, m_cb, vel_b, "staccato"))
            tracks["berlin_tuba_short"].append(GateNote(ns0, g_end, m_tuba, vel_b, "staccato"))
            if not voc_act:
                tracks["rotary_bari_marc"].append(GateNote(ns0, g_end, _preserve_pc_fold(bn.midi, 36, 54), vel_b, "staccato"))
                tracks["berlin_bass_clarinet_sust"].append(GateNote(ns0, g_end, _preserve_pc_fold(bn.midi, 38, 58), max(58, vel_b - 4), "staccato"))
        else:
            nxt_b_start = all_bass_notes[idx_bn + 1].start_s if (idx_bn + 1 < len(all_bass_notes)) else (ne0 + 1.0)
            # In vocal support / non-riff groove bars, skip <165 ms fret-slide release transients jammed (<190 ms IOI) into the next sustained bass note!
            if voc_act and ndur < 0.165 and (nxt_b_start - ns0) < 0.195:
                continue
            min_sust_end = min(max_e_g, nxt_b_start - 0.012, ns0 + 0.245)
            s_end_b = round(max(ns0 + 0.12, ne0, min_sust_end), 4)
            tracks["berlin_basses"].append(GateNote(ns0, s_end_b, m_cb, vel_b, "sustained"))
            tracks["berlin_tuba_sust"].append(GateNote(ns0, s_end_b, m_tuba, max(54, vel_b - (8 if voc_act else 5)), "sustained"))
            if ndur >= 0.42:
                tracks["berlin_celli_a5"].append(GateNote(ns0, s_end_b, _preserve_pc_fold(bn.midi, 42, 58), max(56, vel_b - 5), "sustained"))
            if not voc_act and loc_o_chk >= -34.0:
                tracks["berlin_bass_clarinet_sust"].append(GateNote(ns0, s_end_b, _preserve_pc_fold(bn.midi, 38, 58), max(56, vel_b - 5), "sustained"))
            if ndur >= 1.15 and loc_b_chk >= -20.5 and not voc_act and abs(ns0 - bs_g) <= 0.08:
                tracks["berlin_timpani"].append(GateNote(ns0, round(min(s_end_b, ns0 + 0.42), 4), _preserve_pc_fold(bn.midi, 48, 59), min(114, vel_b), "marcato"))

    # Helper to estimate a clean 3-4 voice vertical brass chord on `[w_a, w_b]` by fusing `stream_dec.choir_notes`,
    # `mid_cqt`, and NCS `denoised_bar_chroma`!
    def _estimate_vertical_chord_block(w_a: float, w_b: float, b_idx_c: int, max_v: int = 4, prior_w: float = 0.12) -> list[int]:
        probe_a = min(w_b - 0.04, w_a + 0.045)
        cf0 = max(0, int(np.searchsorted(mid_cqt_t, probe_a)))
        cf1 = max(cf0 + 1, min(mid_cqt.shape[1], int(np.searchsorted(mid_cqt_t, min(w_b, probe_a + 0.36))) + 1))
        cqt_v = np.mean(mid_cqt[:, cf0:cf1], axis=1).copy()

        act_bass = next(
            (bn_k.midi % 12 for bn_k in stream_dec.bass_notes if bn_k.start_s <= w_a + 0.12 and bn_k.end_s >= w_a + 0.16),
            None,
        )
        # Suppress 3rd/6th harmonic (`R + 7` = P5) overtone bleed in raw `cqt_v` when `stream_dec` already stripped it or `b5` (`R + 6`) is active!
        if act_bass is not None:
            p5_pc = (act_bass + 7) % 12
            b5_pc = (act_bass + 6) % 12
            if cqt_v[b5_pc] >= 0.32 * float(np.max(cqt_v) + 1e-12):
                cqt_v[p5_pc] *= 0.25
        cqt_v /= float(np.max(cqt_v)) + 1e-12

        stream_pc = np.zeros(12, dtype=np.float64)
        top_hint = 70
        sky_pc: int | None = None
        for cn_k in stream_dec.choir_notes:
            if min(w_b, cn_k.end_s) - max(w_a, cn_k.start_s) >= 0.10:
                stream_pc[cn_k.midi % 12] = max(stream_pc[cn_k.midi % 12], cn_k.velocity / 120.0)
                if cn_k.midi >= top_hint:
                    top_hint = cn_k.midi
                    sky_pc = cn_k.midi % 12
        for ev_k in stream_dec.lead_notes:
            if min(w_b, ev_k.end_s) - max(w_a, ev_k.start_s) >= 0.08:
                stream_pc[ev_k.midi % 12] = max(stream_pc[ev_k.midi % 12], ev_k.velocity / 120.0)
                if ev_k.midi >= top_hint:
                    top_hint = ev_k.midi
                    sky_pc = ev_k.midi % 12
        if float(np.max(stream_pc)) > 1e-6:
            stream_pc /= float(np.max(stream_pc))

        bs_c, be_c = clock_rep.bar_windows_s[b_idx_c]
        q_i = int(np.clip(math.floor((w_a - bs_c) / max(0.15, (be_c - bs_c) / 4.0)), 0, 3))
        ncs_c = denoised_bar_chroma[b_idx_c][:, q_i]
        ncs_n = ncs_c / (float(np.max(ncs_c)) + 1e-12)

        fused = 0.46 * stream_pc + 0.40 * cqt_v + 0.14 * ncs_n
        if act_bass is not None:
            p5_pc = (act_bass + 7) % 12
            b5_pc = (act_bass + 6) % 12
            if cqt_v[b5_pc] >= 0.22 or stream_pc[b5_pc] >= 0.28:
                fused[p5_pc] *= 0.28
        return _select_clean_chord_voicing(
            fused,
            _chord_pcs_at(w_a + 0.06, b_idx_c),
            act_bass,
            lead_midi_hint=65 if vocal_active_by_bar[b_idx_c] else top_hint,
            max_voices=max_v,
            allow_chromatic_planing=not vocal_active_by_bar[b_idx_c],
            prior_weight=prior_w,
            top_skyline_pc=None if vocal_active_by_bar[b_idx_c] else sky_pc,
        )

    # Identify bar-level multi-voice block windows (`stop-time Beat-1 stingers`, `4-beat punch bars` WITHOUT >=0.92s horn holds,
    # and `0.45..0.92 s` loud Beat-3 swells / Beat-1 falls in dialogue bars) so monophonic `V3` never pinballs inside chords!
    handled_chord_spans: list[tuple[float, float]] = []

    for b_idx_g, bs_g, max_e_g, is_vpad in groove_bar_spans:
        if is_vpad:
            continue
        arch_g = bar_archetypes[b_idx_g]
        if arch_g == BarTextureArchetype.H3_UNISON_RIFF:
            continue
        be_g = clock_rep.bar_windows_s[b_idx_g][1]
        bdur_g = be_g - bs_g
        beat_g = bdur_g / 4.0
        voc_g = vocal_active_by_bar[b_idx_g]
        diat_g = scale_pitch_classes(key_by_bar[b_idx_g][0], key_by_bar[b_idx_g][1])

        # Whole-bar bass pedal check (`>= 1.12 s` continuous bass pedal spanning this bar, e.g. Bars 10, 11, 14, 15, 24 —
        # NEVER Bars 18, 20 where bass enters on Beat 3, and NEVER Bar 23 where bass walks in two 0.78 s half-notes!)
        has_whole_bar_bass_pedal = any(
            (min(be_g, bn_k.end_s) - max(bs_g, bn_k.start_s)) >= min(1.12, 0.70 * bdur_g)
            for bn_k in stream_dec.bass_notes
        )
        # Multi-voice sustained horn hold (`>= 2` simultaneous mid/high choir voices holding `>= 1.00 s` across the bar,
        # e.g. Bar 24 `1.58 s F4 + 1.07 s D5` Horns -> NEVER chop Bar 24 into 4 quarters!)
        bar_high_holds = [
            cn_k for cn_k in stream_dec.choir_notes
            if min(be_g, cn_k.end_s) - max(bs_g, cn_k.start_s) >= 1.00 and cn_k.midi >= 64
        ]
        is_sustained_multi_horn_bar = len(bar_high_holds) >= 2

        if arch_g == BarTextureArchetype.H5_STOP_TIME_STINGER:
            c_end = round(min(max_e_g, bs_g + min(0.26, 0.60 * beat_g)), 4)
            v_st = _estimate_vertical_chord_block(bs_g, c_end, b_idx_g, max_v=3)
            loc_db = _local_window_rms_db(harm_slice, sr, bs_g + 0.09, half_win_s=0.07)
            vel_st = int(round(max(78, min(124, 88 + (loc_db + 26.0) * 2.3))))
            m_hi = _preserve_pc_fold(v_st[0], 65, 82)
            tracks["rotary_tpt_sustacc"].append(GateNote(round(bs_g, 4), c_end, m_hi, min(124, vel_st + 3), "staccato"))
            tracks["rotary_brass_stacc"].append(GateNote(round(bs_g, 4), c_end, m_hi, vel_st, "staccato"))
            for hm in v_st[1:]:
                tracks["rotary_brass_stacc"].append(GateNote(round(bs_g, 4), c_end, _preserve_pc_fold(hm, 54, 75), max(68, vel_st - 4), "staccato"))
                tracks["berlin_horns_short"].append(GateNote(round(bs_g, 4), c_end, _preserve_pc_fold(hm, 48, 69), max(66, vel_st - 5), "staccato"))
            handled_chord_spans.append((bs_g - 0.02, be_g))
            continue

        # 4-Beat Pedal Quarter-Punch Bar (e.g. Bars 10, 11, 14, 15): whole-bar bass pedal + 4 quarter brass punches, NOT a multi-horn hold!
        o_bar_here = _local_window_rms_db(harm_slice, sr, 0.5 * (bs_g + be_g), half_win_s=0.42 * bdur_g)
        sub_here = clock_rep.bar_subdivisions[b_idx_g] if b_idx_g < len(clock_rep.bar_subdivisions) else "quarter_4"
        if has_whole_bar_bass_pedal and (not is_sustained_multi_horn_bar) and (not voc_g) and (o_bar_here >= -24.2) and (sub_here == "quarter_4"):
            for q_i in range(4):
                qs = round(bs_g + q_i * beat_g, 4)
                qe_raw = bs_g + (q_i + 1) * beat_g
                q_db = _local_window_rms_db(harm_slice, sr, qs + 0.45 * beat_g, half_win_s=0.14)
                if q_db < -31.5:
                    continue
                hold_r = 0.72 if q_i == 3 else 0.88
                qe = round(qs + min(0.37, beat_g * hold_r), 4)
                # Weak beats 2 & 4 (`q_i in (1, 3)`) relax diatonic HMM prior (`0.03`) so passing chromatic neighbor chords (`A`, `Edim7`) survive!
                v_q = _estimate_vertical_chord_block(qs, qe_raw, b_idx_g, max_v=4, prior_w=0.03 if q_i in (1, 3) else 0.12)
                for mv_q in v_q:
                    if (mv_q % 12) not in diat_g:
                        chromatic_brass_pcs_emitted.add(mv_q % 12)
                vel_q = int(round(max(72, min(122, 84 + (q_db + 26.0) * 2.2))))
                m_top = _preserve_pc_fold(v_q[0], 65, 81)
                tracks["rotary_tpt_sustacc"].append(GateNote(qs, qe, m_top, min(124, vel_q + 2), "tenuto_marcato"))
                tracks["berlin_trumpets_a3"].append(GateNote(qs, qe, m_top, max(64, vel_q - 6), "tenuto_marcato"))
                tracks["rotary_brass_sustacc"].append(GateNote(qs, qe, m_top, vel_q, "tenuto_marcato"))
                for hm in v_q[1:]:
                    tracks["rotary_brass_sustacc"].append(GateNote(qs, qe, _preserve_pc_fold(hm, 54, 74), max(64, vel_q - 4), "tenuto_marcato"))
                    tracks["berlin_horns"].append(GateNote(qs, qe, _preserve_pc_fold(hm, 48, 69), max(64, vel_q - 4), "tenuto_marcato"))
                    if hm <= 62:
                        tracks["berlin_trombones_a3"].append(GateNote(qs, qe, _preserve_pc_fold(hm, 46, 59), max(60, vel_q - 5), "tenuto_marcato"))
            handled_chord_spans.append((bs_g - 0.02, be_g))
            continue

        # Dialogue Half-Bar Arrival Swells (`Beat 3..4`, e.g. `Cø7`, `Aø7`) & Beat 1..2 Dotted-Quarter Falls (`B°7`, `Bb7`):
        # Genuine call-and-swell / fall-and-answer bars exhibit >= 3.2 dB dynamic contrast between Half 1 and Half 2!
        # Continuous contrapuntal tutti bars (`|half1_db - half2_db| < 3.2 dB`, e.g. Bar 23 `Eb5->F5->Gb5 | F5->Eb5`!) keep moving leads!
        if (not is_sustained_multi_horn_bar) and (not voc_g):
            mid_bar = round(bs_g + 0.5 * bdur_g, 4)
            half1_db = _local_window_rms_db(harm_slice, sr, bs_g + 0.25 * bdur_g, half_win_s=0.20 * bdur_g)
            half2_db = _local_window_rms_db(harm_slice, sr, bs_g + 0.75 * bdur_g, half_win_s=0.20 * bdur_g)
            if abs(half1_db - half2_db) >= 3.2:
                winning_h = 0 if half1_db > half2_db else 1
                ha, hb = (round(bs_g, 4), mid_bar) if winning_h == 0 else (mid_bar, round(be_g, 4))
                h_db_1 = _local_window_rms_db(harm_slice, sr, ha + 0.16, half_win_s=0.12)
                h_db_2 = _local_window_rms_db(harm_slice, sr, ha + 0.46, half_win_s=0.14)
                if h_db_1 >= -21.2 or h_db_2 >= -20.8:
                    eff_hb = hb - 0.02
                    while eff_hb > ha + 0.44 and _local_window_rms_db(harm_slice, sr, eff_hb - 0.06, half_win_s=0.07) < -29.5:
                        eff_hb = round(eff_hb - 0.07, 4)
                    span_h = eff_hb - ha
                    if span_h >= 0.42:
                        v_h = _estimate_vertical_chord_block(ha, eff_hb, b_idx_g, max_v=4, prior_w=0.06)
                        act_bass_h = next(
                            (bn_k.midi % 12 for bn_k in stream_dec.bass_notes if bn_k.start_s <= ha + 0.16 and bn_k.end_s >= ha + 0.20),
                            None,
                        )
                        for mv_h in v_h:
                            if (mv_h % 12) not in diat_g:
                                chromatic_brass_pcs_emitted.add(mv_h % 12)
                        vel_h = int(round(max(76, min(124, 88 + (max(h_db_1, h_db_2) + 25.0) * 2.2))))
                        is_fall_h = (winning_h == 0) and (
                            (eff_hb < hb - 0.10)
                            or any(ev_k.articulation == "fall" and abs(ev_k.start_s - ha) <= 0.18 for ev_k in stream_dec.lead_notes)
                        )

                        # Close-Voiced Big-Band Rootless Upper Extension Triad for 3 Trumpets (`3rd + 5th + 7th` omitting bass root `R`)
                        non_root_vh = [mv for mv in v_h if act_bass_h is None or (mv % 12) != act_bass_h]
                        tpt_src = non_root_vh[:3] if len(non_root_vh) >= 3 else v_h[:3]
                        tpt_triad = [_preserve_pc_fold(tpt_src[0], 72, 79)]
                        for sub_v in tpt_src[1:3]:
                            hi_cap = max(63, tpt_triad[-1] - 2)
                            lo_cap = max(60, hi_cap - 6)
                            cand_t = _preserve_pc_fold(sub_v, lo_cap, hi_cap)
                            if cand_t not in tpt_triad:
                                tpt_triad.append(cand_t)

                        if is_fall_h:
                            fall_events_count += 1
                            for ti_i, tm in enumerate(tpt_triad):
                                tracks["rotary_tpt_mute_fall"].append(GateNote(ha, eff_hb, tm, max(70, vel_h - 2 * ti_i), "fall"))
                            tracks["rotary_brass_fall"].append(GateNote(ha, eff_hb, tpt_triad[0], vel_h, "fall"))
                        else:
                            plunger_events_count += 1
                            for ti_i, tm in enumerate(tpt_triad):
                                tracks["rotary_tpt_mute_sustacc"].append(GateNote(ha, eff_hb, tm, max(72, vel_h - 2 * ti_i), "sustained"))
                            mid_w = round(0.5 * (ha + eff_hb), 4)
                            plunger_wah_ccs.extend([
                                CCEvent(ha, 1, 64), CCEvent(ha, 11, 66),
                                CCEvent(mid_w, 1, 124), CCEvent(mid_w, 11, 125),
                                CCEvent(eff_hb, 1, 86), CCEvent(eff_hb, 11, 88),
                            ])

                        for hm in v_h:
                            if is_fall_h:
                                tracks["rotary_brass_sustacc"].append(GateNote(ha, eff_hb, _preserve_pc_fold(hm, 56, 78), max(68, vel_h - 3), "sustained"))
                            tracks["berlin_horns"].append(GateNote(ha, eff_hb, _preserve_pc_fold(hm, 48, 70), max(66, vel_h - 3), "sustained"))
                            if hm <= 64:
                                tracks["berlin_trombones_a3"].append(GateNote(ha, eff_hb, _preserve_pc_fold(hm, 46, 60), max(64, vel_h - 4), "sustained"))
                        handled_chord_spans.append((ha - 0.03, eff_hb + 0.03))

    def _in_handled_chord_span(sa: float, sb: float) -> bool:
        return any(min(sb, he) - max(sa, hs) >= 0.50 * max(0.05, sb - sa) for hs, he in handled_chord_spans)

    # 2) Route Stream `V2_INNER_CHOIR` (`stream_dec.choir_notes` — independent multi-timescale 4-voice holds outside block spans!)
    for cn in stream_dec.choir_notes:
        if _in_handled_chord_span(cn.start_s, cn.end_s):
            continue
        g_info = _active_groove_bar(0.5 * (cn.start_s + cn.end_s), cn.start_s)
        if g_info is None:
            continue
        b_idx_g, bs_g, max_e_g, is_vpad = g_info
        voc_act = vocal_active_by_bar[b_idx_g]
        kr_b, km_b = key_by_bar[b_idx_g]
        diatonic_b = scale_pitch_classes(kr_b, km_b)

        ns0 = cn.start_s
        ne0 = round(min(cn.end_s, max_e_g), 4)
        ndur = ne0 - ns0
        if ndur < 0.13:
            continue

        # Low-interval-limit orchestration law (`MIDI <= 60`): forbid unlicensed minor-2nd/minor-9th (`pc_dist == 1`)
        # mud collisions against active `V1_BASS`, and veto out-of-scale guitar-scrape transients under active vocals!
        if cn.midi <= 62:
            ov_bass = [
                bn_k for bn_k in all_bass_notes
                if min(ne0, bn_k.end_s) - max(ns0, bn_k.start_s) >= 0.09
            ]
            chord_pcs_here = allowed_chord_pcs_by_bar[b_idx_g]
            if any(
                min((cn.midi - bn_k.midi) % 12, (bn_k.midi - cn.midi) % 12) == 1
                and not (((bn_k.midi - cn.midi) % 12 == 1) and ((cn.midi % 12) in chord_pcs_here) and cn.midi >= 57)
                for bn_k in ov_bass
            ):
                continue
            if voc_act and (cn.midi % 12) not in (chord_pcs_here | diatonic_b):
                continue

        if (cn.midi % 12) not in diatonic_b:
            chromatic_brass_pcs_emitted.add(cn.midi % 12)

        if is_vpad:
            # Intimate vocal verse support pad: warm low/mid violas + horns tucked under singer, zero high trumpets!
            if 48 <= cn.midi <= 68 and ndur >= 0.35:
                v_pad = max(44, min(74, cn.velocity - 18))
                tracks["berlin_violas_a5"].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 53, 67), v_pad, "sustained"))
                tracks["berlin_horns"].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 48, 63), max(42, v_pad - 4), "sustained"))
            continue

        vel_c = max(56, min(118, cn.velocity - (6 if voc_act else 0)))
        is_short_c = ndur < 0.24
        if cn.midi <= 58:
            t_key = "berlin_trombones_a3_short" if is_short_c else "berlin_trombones_a3"
            tracks[t_key].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 44, 58), vel_c, cn.articulation))
        elif cn.midi <= 69:
            h_key = "berlin_horns_short" if is_short_c else "berlin_horns"
            tracks[h_key].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 48, 69), vel_c, cn.articulation))
            if not is_short_c and not voc_act:
                tracks["rotary_brass_sustacc"].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 55, 70), max(54, vel_c - 4), cn.articulation))
        else:
            b_key = "rotary_brass_stacc" if is_short_c else "rotary_brass_sustacc"
            tracks[b_key].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 62, 78), vel_c, cn.articulation))
            if not is_short_c and ndur >= 0.78 and cn.midi <= 75:
                # Soaring upper French Horn / Mellophone sustain line (`C5..Eb5`, e.g. `D5=74` horn hold!)
                tracks["berlin_horns"].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 52, 74), max(60, vel_c - 3), "sustained"))
            if not voc_act:
                t_sec = "berlin_trumpets_a3_short" if is_short_c else "berlin_trumpets_a3"
                tracks[t_sec].append(GateNote(ns0, ne0, _preserve_pc_fold(cn.midi, 64, 80), max(58, vel_c - 4), cn.articulation))

    # 3) Route Stream `V3_MOVING_LEAD` (`stream_dec.lead_notes` — legato calls `D5->Eb5->F5`, `Bb4->Cb5->D5`, plunger & falls!)
    lead_spans_used: list[tuple[float, float, int]] = []
    for ev_l in stream_dec.lead_notes:
        if _in_handled_chord_span(ev_l.start_s, ev_l.end_s):
            continue
        g_info = _active_groove_bar(0.5 * (ev_l.start_s + ev_l.end_s), ev_l.start_s)
        if g_info is None:
            continue
        b_idx_g, bs_g, max_e_g, is_vpad = g_info
        if is_vpad:
            continue
        if bar_archetypes[b_idx_g] == BarTextureArchetype.H3_UNISON_RIFF:
            continue
        voc_act = vocal_active_by_bar[b_idx_g]
        kr_b, km_b = key_by_bar[b_idx_g]
        diatonic_b = scale_pitch_classes(kr_b, km_b)

        ns0 = ev_l.start_s
        ne0 = round(min(ev_l.end_s, max_e_g), 4)
        ndur = ne0 - ns0
        if ndur < 0.095:
            continue
        if (ev_l.midi % 12) not in diatonic_b:
            chromatic_brass_pcs_emitted.add(ev_l.midi % 12)

        loc_o_db = _local_window_rms_db(harm_slice, sr, 0.5 * (ns0 + ne0), half_win_s=0.07)
        if voc_act and loc_o_db < -23.0:
            continue
        vel_l = max(62, min(124, ev_l.velocity - (8 if voc_act else 0)))
        use_plunger = bool(ev_l.is_muted_plunger or (not voc_act and loc_o_db < -23.5 and ndur <= 0.36))
        m_folded = _preserve_pc_fold(ev_l.midi, 64, 84)
        lead_spans_used.append((ns0, ne0, m_folded))

        if ev_l.articulation == "fall":
            fall_events_count += 1
            f_key = "rotary_tpt_mute_fall" if use_plunger else "rotary_tpt_fall"
            tracks[f_key].append(GateNote(ns0, ne0, _preserve_pc_fold(ev_l.midi, 66, 84), vel_l, "fall"))
            tracks["rotary_brass_fall"].append(GateNote(ns0, ne0, _preserve_pc_fold(ev_l.midi, 64, 82), max(60, vel_l - 4), "fall"))
        elif use_plunger:
            plunger_events_count += 1
            tracks["rotary_tpt_mute_sustacc"].append(GateNote(ns0, ne0, m_folded, vel_l, ev_l.articulation))
            mid_wah = round(0.5 * (ns0 + ne0), 4)
            plunger_wah_ccs.extend([
                CCEvent(ns0, 1, 60), CCEvent(ns0, 11, 62),
                CCEvent(mid_wah, 1, 124), CCEvent(mid_wah, 11, 125),
                CCEvent(ne0, 1, 82), CCEvent(ne0, 11, 84),
            ])
        else:
            tracks["rotary_tpt_sustacc"].append(GateNote(ns0, ne0, m_folded, vel_l, ev_l.articulation))
            if not voc_act and loc_o_db >= -27.5 and ndur >= 0.16:
                # Harmonize moving trumpet lead with 2 big-band inner section voices (`MIDI 53..71`, >=3 st below lead,
                # strictly chord-licensed & `b2`-free against lead and bass!) on Alto/Tenor Sax + Horns instead of thin unison!
                c_pcs_l = _chord_pcs_at(0.5 * (ns0 + ne0), b_idx_g)
                ov_b_pcs = {
                    bn_k.midi % 12
                    for bn_k in all_bass_notes
                    if min(ne0, bn_k.end_s) - max(ns0, bn_k.start_s) >= 0.08
                }
                inner_cands: list[int] = []
                for pc_in in sorted(c_pcs_l):
                    if pc_in == (m_folded % 12):
                        continue
                    if min((pc_in - m_folded) % 12, (m_folded - pc_in) % 12) == 1:
                        continue
                    if any(min((pc_in - bp) % 12, (bp - pc_in) % 12) == 1 for bp in ov_b_pcs):
                        continue
                    cand_m = _preserve_pc_fold(pc_in, max(54, m_folded - 13), max(55, m_folded - 3))
                    if 53 <= cand_m <= m_folded - 3:
                        inner_cands.append(cand_m)
                inner_cands.sort(reverse=True)
                chosen_in: list[int] = []
                for cm in inner_cands:
                    if all(abs(cm - x) >= 3 and min((cm - x) % 12, (x - cm) % 12) != 1 for x in chosen_in):
                        chosen_in.append(cm)
                    if len(chosen_in) >= 2:
                        break
                if chosen_in:
                    tracks["rotary_sax_marc"].append(GateNote(ns0, ne0, chosen_in[0], max(58, vel_l - 5), ev_l.articulation))
                    if len(chosen_in) >= 2:
                        tracks["berlin_horns"].append(GateNote(ns0, ne0, chosen_in[1], max(56, vel_l - 6), "sustained" if ndur >= 0.34 else ev_l.articulation))
            elif ndur >= 0.38:
                tracks["rotary_brass_sustacc"].append(GateNote(ns0, ne0, _preserve_pc_fold(ev_l.midi, 62, 80), max(60, vel_l - 4), "sustained"))

    # Add 2nd/3rd Trumpet harmony voices ONLY on 0.44..0.92 s multi-voice big-band arrival swells/falls (zero collision!)
    for cn in stream_dec.choir_notes:
        if not (65 <= cn.midi <= 80 and 0.44 <= cn.duration_s <= 0.92):
            continue
        g_info = _active_groove_bar(0.5 * (cn.start_s + cn.end_s), cn.start_s)
        if g_info is None or g_info[3]:
            continue
        b_idx_g, _, max_e_g, _ = g_info
        if vocal_active_by_bar[b_idx_g]:
            continue
        ns0, ne0 = cn.start_s, round(min(cn.end_s, max_e_g), 4)
        if ne0 - ns0 < 0.42:
            continue
        if _local_window_rms_db(harm_slice, sr, 0.5 * (ns0 + ne0), half_win_s=0.12) < -22.5:
            continue
        if any(min(ne0, le) > max(ns0, ls) and abs(lm - cn.midi) <= 1 for ls, le, lm in lead_spans_used):
            continue
        lead_spans_used.append((ns0, ne0, cn.midi))
        tracks["rotary_tpt_sustacc"].append(GateNote(ns0, ne0, cn.midi, max(64, cn.velocity - 3), "sustained"))

    # 3b) Continuous Accompaniment Continuity Cushion: prevent artificial >0.4s pitched dropouts in soft vocal-verse bars
    # (`H2_VOCAL_SUPPORT_PAD`, e.g. `other.wav >= -36.0 dB` under lead vocals) and active tutti/chorus bars (`other.wav >= -30.5 dB`)
    # where individual NMF ridges dipped below threshold while the accompaniment stem is physically playing!
    mid_check_tracks = (
        "berlin_violas_a5", "berlin_horns", "rotary_brass_sustacc",
        "rotary_tpt_sustacc", "rotary_tpt_mute_sustacc", "berlin_trumpets_a3",
    )
    for b_idx_g, bs_g, max_e_g, is_vpad in groove_bar_spans:
        arch_pad = bar_archetypes[b_idx_g]
        if arch_pad in (BarTextureArchetype.H5_STOP_TIME_STINGER, BarTextureArchetype.H3_UNISON_RIFF):
            continue
        be_g = min(max_e_g, clock_rep.bar_windows_s[b_idx_g][1])
        bdur_g = be_g - bs_g
        if bdur_g < 0.70:
            continue
        voc_g = vocal_active_by_bar[b_idx_g]
        o_bar_here = _local_window_rms_db(harm_slice, sr, 0.5 * (bs_g + be_g), half_win_s=0.44 * bdur_g)
        min_req_o = -36.2 if voc_g else -28.5
        if o_bar_here < min_req_o:
            continue

        # Measure existing mid/upper harmonic coverage fraction inside `[bs_g, be_g]`
        cov_bins = np.zeros(16, dtype=bool)
        for tk_c in mid_check_tracks:
            for gn in tracks[tk_c]:
                if gn.end_s > bs_g + 0.04 and gn.start_s < be_g - 0.04:
                    i_a = max(0, int(math.floor(16.0 * (gn.start_s - bs_g) / bdur_g)))
                    i_b = min(16, int(math.ceil(16.0 * (gn.end_s - bs_g) / bdur_g)))
                    cov_bins[i_a:i_b] = True
        if float(np.mean(cov_bins)) >= (0.62 if is_vpad else 0.35):
            continue

        c_h1 = np.mean(denoised_bar_chroma[b_idx_g][:, :2], axis=1)
        c_h2 = np.mean(denoised_bar_chroma[b_idx_g][:, 2:], axis=1)
        cos_12 = float(np.dot(c_h1, c_h2) / (np.linalg.norm(c_h1) * np.linalg.norm(c_h2) + 1e-12))
        mid_bg = round(bs_g + 0.5 * bdur_g, 4)
        pad_spans = [(round(bs_g, 4), round(be_g - 0.012, 4), c_h1 + c_h2)] if cos_12 >= 0.80 else [
            (round(bs_g, 4), round(mid_bg - 0.010, 4), c_h1),
            (mid_bg, round(be_g - 0.012, 4), c_h2),
        ]
        act_bass_p = next(
            (bn_k.midi % 12 for bn_k in all_bass_notes if bn_k.end_s > bs_g + 0.15 and bn_k.start_s < be_g - 0.15),
            None,
        )
        for pa, pb, c_vec_p in pad_spans:
            if pb - pa < 0.30:
                continue
            loc_op = _local_window_rms_db(harm_slice, sr, 0.5 * (pa + pb), half_win_s=0.22)
            if loc_op < (min_req_o - 1.5):
                continue
            cn_p = c_vec_p / (float(np.max(c_vec_p)) + 1e-12)
            voic_p = _select_clean_chord_voicing(
                cn_p,
                _chord_pcs_at(pa + 0.08, b_idx_g),
                act_bass_p,
                lead_midi_hint=64 if voc_g else 69,
                max_voices=3,
                allow_chromatic_planing=not voc_g,
            )
            if voc_g:
                vel_vp = int(round(max(48, min(72, 60 + (loc_op + 33.0) * 1.5))))
                tracks["berlin_violas_a5"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[0], 55, 67), vel_vp, "sustained"))
                if len(voic_p) >= 2:
                    tracks["berlin_horns"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[1], 49, 63), max(46, vel_vp - 4), "sustained"))
                tracks["berlin_celli_a5"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[-1], 43, 56), max(46, vel_vp - 3), "sustained"))
            else:
                vel_ip = int(round(max(62, min(104, 78 + (loc_op + 27.0) * 2.0))))
                tracks["rotary_brass_sustacc"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[0], 60, 75), vel_ip, "sustained"))
                tracks["berlin_horns"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[min(1, len(voic_p) - 1)], 50, 68), max(58, vel_ip - 3), "sustained"))
                tracks["berlin_trombones_a3"].append(GateNote(pa, pb, _preserve_pc_fold(voic_p[-1], 46, 59), max(56, vel_ip - 4), "sustained"))

    # 4) Route Stream `V4_UPPER_WOODWIND` (`stream_dec.woodwind_notes` — post-`V1..V3` + muted-formant residual runs!)
    swirl_notes = [
        sw for sw in stream_dec.woodwind_notes
        if _active_groove_bar(0.5 * (sw.start_s + sw.end_s), sw.start_s) is not None
        and not _active_groove_bar(0.5 * (sw.start_s + sw.end_s), sw.start_s)[3]  # type: ignore[index]
    ]

    for idx_sw, sw in enumerate(swirl_notes):
        if _local_window_rms_db(harm_slice, sr, 0.5 * (sw.start_s + sw.end_s), half_win_s=0.05) < -36.5:
            continue
        next_gap = (swirl_notes[idx_sw + 1].start_s - sw.end_s) if (idx_sw + 1 < len(swirl_notes)) else 1.0
        is_phrase_landing = next_gap > 0.18
        m_fl = _preserve_pc_fold(sw.midi, 69, 86)  # Written 8va concert flute register (A4..D6, zero fife!)
        m_cl = _preserve_pc_fold(sw.midi, 68, 84)  # Concert clarion clarinet unison (Ab4..C6, zero -12 chalumeau octave ghost!)
        v_sw = max(48, min(94, sw.velocity - 6))
        if is_phrase_landing:
            tracks["berlin_flute_short"].append(GateNote(sw.start_s, sw.end_s, m_fl, v_sw, "staccato"))
            tracks["berlin_clarinet_short"].append(GateNote(sw.start_s, sw.end_s, m_cl, max(46, v_sw - 4), "staccato"))
        else:
            tracks["berlin_flute_sust"].append(GateNote(sw.start_s, sw.end_s, m_fl, v_sw, "slurred"))
            tracks["berlin_clarinet_sust"].append(GateNote(sw.start_s, sw.end_s, m_cl, max(46, v_sw - 5), "slurred"))
        # Phrase-head string unison/octave shimmer (strictly unison + octave, ZERO fifths clashing with chromatic turns!)
        if idx_sw == 0 or (sw.start_s - swirl_notes[idx_sw - 1].start_s) > 0.28:
            slur_end = round(min(dur_s - 0.01, sw.start_s + 0.30), 4)
            if _local_window_rms_db(harm_slice, sr, 0.5 * (sw.start_s + slur_end), half_win_s=0.08) >= -35.5:
                tracks["berlin_violins_a8"].append(GateNote(sw.start_s, slur_end, _preserve_pc_fold(sw.midi, 67, 84), max(50, v_sw - 4), "sustained"))
                tracks["berlin_violas_a5"].append(GateNote(sw.start_s, slur_end, _preserve_pc_fold(sw.midi, 55, 72), max(48, v_sw - 6), "sustained"))

    # =========================================================================
    # MEASURE GROOVE SUBDIVISION FEEL (`straight_16` vs `triplet_12` Swing)
    # =========================================================================
    rhy_probe = sl["drums"] + 0.8 * gtr + 0.8 * pno + 0.5 * sl["other"]
    hop_fl = max(1, int(round(0.010 * sr)))
    nf_fl = len(rhy_probe) // hop_fl
    is_even_eighths_groove = False
    if nf_fl >= 20:
        env_fl = np.sqrt(np.mean(rhy_probe[: nf_fl * hop_fl].reshape(nf_fl, hop_fl) ** 2, axis=1) + 1e-18)
        flux_fl = np.maximum(0.0, np.diff(np.log1p(80.0 * env_fl), prepend=0.0))
        e_str8: list[float] = []
        e_trip: list[float] = []
        for (bs_f, be_f), reg_f in zip(clock_rep.bar_windows_s, bar_regimes):
            bd_f = be_f - bs_f
            if reg_f != AcousticRegime.GROOVE_PULSE or not (1.0 <= bd_f <= 2.4):
                continue
            for f_s in (2.0 / 16.0, 6.0 / 16.0, 10.0 / 16.0, 14.0 / 16.0):
                fi_s = int(round((bs_f + f_s * bd_f) / 0.010))
                if 1 <= fi_s < len(flux_fl) - 1:
                    e_str8.append(float(np.max(flux_fl[fi_s - 1 : fi_s + 2])))
            for f_t in (2.0 / 12.0, 5.0 / 12.0, 8.0 / 12.0, 11.0 / 12.0):
                fi_t = int(round((bs_f + f_t * bd_f) / 0.010))
                if 1 <= fi_t < len(flux_fl) - 1:
                    e_trip.append(float(np.max(flux_fl[fi_t - 1 : fi_t + 2])))
        if len(e_str8) >= 8 and len(e_trip) >= 8:
            is_even_eighths_groove = (float(np.mean(e_str8)) / (float(np.mean(e_trip)) + 1e-9)) >= 0.72

    # =========================================================================
    # OPTIONAL GRID-LOCKED GUITAR / PIANO STEMS (Preserving True 16th/8th Strums & Swing!)
    # =========================================================================
    gp_divs = (16, 12) if is_even_eighths_groove else (12, 16)
    for stem_key, preset_key, lo_r, hi_r in (
        ("guitar", "strand_steel_guitar_long", 48, 76),
        ("piano", "roads_rhodes", 48, 79),
    ):
        st_arr = sl.get(stem_key, np.zeros(0))
        if len(st_arr) > 0 and float(np.max(np.abs(st_arr))) > 2e-3:
            raw_gp = run_basic_pitch_onnx(st_arr, sr, onset_thresh=0.46, frame_thresh=0.32, min_note_dur_s=0.090)
            clean_gp = _trim_and_stitch_stem_notes(raw_gp, st_arr, sr, key_root=key_root, key_mode=key_mode, silence_db=-34.5)
            for s0, e0, m_gp, _ in clean_gp:
                mt_g = 0.5 * (s0 + e0)
                gdb = _local_window_rms_db(st_arr, sr, mt_g)
                if gdb < -34.5:
                    continue
                # Snap guitar/piano onto active bar's 16th/12th lattice (<= 34 ms snap, zero 71 ms offbeat distortion!)
                b_hit = next((bi for bi, (bs, be) in enumerate(clock_rep.bar_windows_s) if bs <= s0 < be), None)
                if b_hit is not None:
                    bs_g, be_g = clock_rep.bar_windows_s[b_hit]
                    if (m_gp % 12) not in allowed_chord_pcs_by_bar[b_hit]:
                        continue
                    s0 = _snap_to_bar_lattice(s0, clock_rep.bar_windows_s, bar_regimes, allowed_divs=gp_divs, max_snap_s=0.034)
                    e0 = _snap_to_bar_lattice(e0, clock_rep.bar_windows_s, bar_regimes, allowed_divs=gp_divs, max_snap_s=0.034)
                    e0 = round(max(s0 + 0.095, min(be_g - 0.01, e0)), 4)
                if e0 - s0 >= 0.08:
                    tracks[preset_key].append(
                        GateNote(
                            s0,
                            e0,
                            _preserve_pc_fold(m_gp, lo_r, hi_r),
                            int(round(max(52, min(104, 66 + (gdb + 32.0) * 1.9)))),
                            "sustained",
                        )
                    )

    # =========================================================================
    # LAYER D: NON-MARCH STUDIO BIG-BAND RIDE GROOVE + DCI BATTERY PERCUSSION
    # =========================================================================
    downbeat_times = [bs for bs, _ in clock_rep.bar_windows_s]
    sos_drm_lo = butter(3, min(200.0, 0.40 * sr), btype="lowpass", fs=sr, output="sos")
    drm_lo_body = sosfiltfilt(sos_drm_lo, sl["drums"]) if len(sl["drums"]) >= 64 else sl["drums"]

    for n in drum_rep.parts["kick"]:
        tracks["dynamo_kick_ens"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))
        if n.velocity >= 114:
            tracks["gearbox_bassdrums"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.18), 4), 60, max(68, n.velocity - 12), n.articulation))

        near_db = any(abs(n.start_s - dbt) <= 0.085 for dbt in downbeat_times)
        b_smash = next((bi for bi, (bs, be) in enumerate(clock_rep.bar_windows_s) if bs - 0.1 <= n.start_s <= be), 0)
        voc_bar_sm = vocal_active_by_bar[b_smash] if b_smash < len(vocal_active_by_bar) else False
        pre_o = _local_window_rms_db(harm_slice, sr, max(0.05, n.start_s - 0.30), half_win_s=0.15)
        now_o = _local_window_rms_db(harm_slice, sr, min(dur_s - 0.05, n.start_s + 0.10), half_win_s=0.10)
        now_v = _local_window_rms_db(voc, sr, min(dur_s - 0.05, n.start_s + 0.10), half_win_s=0.10)
        is_major_smash = (
            near_db
            and (not voc_bar_sm)
            and (now_o >= -24.5)
            and (now_v < -25.0)
            and ((now_o - pre_o >= 5.5) or (n.velocity >= 122 and pre_o < -32.0))
        )
        max_gc = max(5, int(round(dur_s / 8.0)))
        if is_major_smash and len(tracks["dynamo_gran_cassa"]) < max_gc:
            if not tracks["dynamo_gran_cassa"] or (n.start_s - tracks["dynamo_gran_cassa"][-1].start_s) >= 2.8:
                kr_sm = key_by_bar[b_smash][0] if b_smash < len(key_by_bar) else key_root
                tracks["dynamo_gran_cassa"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.28), 4), 60, min(112, n.velocity - 6), "marcato"))
                tracks["berlin_tubular_bells"].append(
                    GateNote(n.start_s, round(min(dur_s, n.start_s + 0.65), 4), _preserve_pc_fold(kr_sm, 55, 72), 84, "sustained")
                )

    all_snares = drum_rep.parts["snare"]
    for n in all_snares:
        cluster_cnt = sum(1 for m_s in all_snares if abs(m_s.start_s - n.start_s) <= 0.18)
        if cluster_cnt >= 4:
            tracks["dynamo_snare_ens"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, n.articulation))
        else:
            tracks["dynamo_snare_solo"].append(GateNote(n.start_s, n.end_s, 60, min(118, n.velocity), "marcato"))

    for n in drum_rep.parts.get("snare_rolls", []):
        tracks["dynamo_snare_ens_rolls"].append(GateNote(n.start_s, n.end_s, 62, n.velocity, "roll"))

    for tk, pn in (("high_tom", "dynamo_high_tom"), ("mid_tom", "dynamo_mid_tom"), ("low_tom", "dynamo_low_tom")):
        for n in drum_rep.parts[tk]:
            valid_m = n.midi if n.midi in (60, 62, 64) else 60
            tracks[pn].append(GateNote(n.start_s, n.end_s, valid_m, n.velocity, n.articulation))

    for idx_h, n in enumerate(drum_rep.parts["hihat"]):
        tracks["dynamo_hihat"].append(GateNote(n.start_s, n.end_s, 60, n.velocity, "staccato"))
        if _local_window_rms_db(harm_slice, sr, n.start_s, half_win_s=0.12) >= -30.0:
            tracks["gearbox_tambourine"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.10), 4), 60 + (idx_h % 2), max(54, min(100, n.velocity)), "staccato"))

    max_piatti = max(4, int(round(dur_s / 10.0)))
    for idx_c, n in enumerate(drum_rep.parts["cymbals"]):
        if len(tracks["dynamo_piatti1"]) < max_piatti and (not tracks["dynamo_piatti1"] or (n.start_s - tracks["dynamo_piatti1"][-1].start_s) >= 2.5):
            tracks["dynamo_piatti1"].append(GateNote(n.start_s, n.end_s, 60, min(108, n.velocity), "marcato"))
        tracks["dynamo_crash1"].append(GateNote(n.start_s, round(min(dur_s, n.start_s + 0.55), 4), 60 + (idx_c % 2), min(114, n.velocity - 2), "marcato"))

    drum_track_set = {
        "dynamo_kick_ens", "gearbox_bassdrums", "dynamo_gran_cassa", "dynamo_snare_solo",
        "dynamo_snare_ens", "dynamo_snare_ens_rolls", "dynamo_high_tom", "dynamo_mid_tom",
        "dynamo_low_tom", "dynamo_hihat", "gearbox_tambourine", "dynamo_piatti1", "dynamo_crash1",
        "berlin_timpani",
    }

    # Sub-bar full-band pitched-tacet choke: detect contiguous >= 0.20 s voids where BOTH `harm_slice` AND `bass`
    # drop below -45.5 dBFS simultaneously (e.g. dramatic stop-time vocal breaks or stage speech/applause framing)
    # so pitched chords cut razor-sharp at the stop-time boundary instead of smearing across the break!
    harm_fast_db, void_dt = _compute_fast_db_curve(harm_slice, sr, hop_s=0.020)
    bass_fast_db, _ = _compute_fast_db_curve(sl["bass"], sr, hop_s=0.020)
    n_vf = min(len(harm_fast_db), len(bass_fast_db))
    void_mask = (harm_fast_db[:n_vf] < -45.5) & (bass_fast_db[:n_vf] < -45.5)
    pitched_tacet_voids: list[tuple[float, float]] = []
    min_void_f = max(4, int(round(0.20 / max(1e-4, void_dt))))
    vf_i = 0
    while vf_i < n_vf:
        if not void_mask[vf_i]:
            vf_i += 1
            continue
        vf_j = vf_i + 1
        while vf_j < n_vf and void_mask[vf_j]:
            vf_j += 1
        if vf_j - vf_i >= min_void_f:
            pitched_tacet_voids.append((round(vf_i * void_dt, 4), round(min(dur_s, vf_j * void_dt), 4)))
        vf_i = vf_j

    for tname, ns in tracks.items():
        if not ns:
            continue
        is_dr = tname in drum_track_set
        if not is_dr and pitched_tacet_voids:
            trimmed_void: list[GateNote] = []
            for gn in ns:
                s_cur, e_cur = gn.start_s, gn.end_s
                drop_n = False
                for va, vb in pitched_tacet_voids:
                    if va + 0.015 <= s_cur < vb - 0.015:
                        drop_n = True
                        break
                    if s_cur < va + 0.015 and e_cur > va + 0.025:
                        e_cur = round(va + 0.015, 4)
                if not drop_n and (e_cur - s_cur) >= 0.048:
                    trimmed_void.append(GateNote(s_cur, e_cur, gn.midi, gn.velocity, gn.articulation))
            ns = trimmed_void
        ns.sort(key=lambda x: (x.start_s, x.midi))
        by_m: dict[int, list[GateNote]] = {}
        for x in ns:
            by_m.setdefault(x.midi, []).append(x)
        cleaned_t: list[GateNote] = []
        gap_pad = 0.004 if is_dr else 0.008
        min_d = 0.014 if is_dr else 0.048
        for m_val, m_list in by_m.items():
            m_list.sort(key=lambda x: x.start_s)
            for k_i, cur in enumerate(m_list):
                et = cur.end_s
                if k_i + 1 < len(m_list) and et > m_list[k_i + 1].start_s - gap_pad:
                    et = round(m_list[k_i + 1].start_s - gap_pad, 4)
                if et - cur.start_s >= min_d:
                    cleaned_t.append(GateNote(cur.start_s, et, m_val, cur.velocity, cur.articulation))
        cleaned_t.sort(key=lambda x: (x.start_s, x.midi))
        tracks[tname] = cleaned_t

    # Studio Big-Band (`Virtuosity Drums` Ride + Pocket Snare + Ghosts) + DCI Battery `DrumHit` stream!
    studio_dci_hits: list[DrumHit] = []
    for n_k in drum_rep.parts["kick"]:
        v01 = round(max(0.18, min(0.98, n_k.velocity / 127.0)), 3)
        studio_dci_hits.append(DrumHit(round(n_k.start_s, 4), "kick", v01, "F", 0, 0.0))
    for n_gc in tracks["dynamo_gran_cassa"]:
        studio_dci_hits.append(DrumHit(round(n_gc.start_s, 4), "concert_bd", 0.84, "E", 0, 0.0))
        studio_dci_hits.append(DrumHit(round(n_gc.start_s, 4), "piatti", 0.78, "E", 0, 0.0))
    for n_s in all_snares:
        cluster_cnt = sum(1 for m_s in all_snares if abs(m_s.start_s - n_s.start_s) <= 0.18)
        o_here = _local_window_rms_db(harm_slice, sr, n_s.start_s, half_win_s=0.14)
        b_here = _local_window_rms_db(sl["bass"], sr, n_s.start_s, half_win_s=0.14)
        d_here = _local_window_rms_db(sl["drums"], sr, n_s.start_s, half_win_s=0.10)
        d_lo_here = _local_window_rms_db(drm_lo_body, sr, n_s.start_s, half_win_s=0.10)
        v01 = round(max(0.16, min(0.98, n_s.velocity / 127.0)), 3)
        # DCI battery snares ONLY on dense >=4 16th/32nd rudiment bursts or true solo-battery pickup (both bass & harm silent + real drum shell!)
        if cluster_cnt >= 4 or (o_here < -38.5 and b_here < -38.5 and d_lo_here >= d_here - 12.0):
            v_name = "marching_rim" if v01 >= 0.86 else "marching_snare"
            studio_dci_hits.append(DrumHit(round(n_s.start_s, 4), v_name, v01, "R", 0, 0.0))
        else:
            v_name = "snare_rim" if v01 >= 0.78 else ("snare_center" if v01 >= 0.50 else "snare_ghost")
            t_sn = min(dur_s - 0.01, n_s.start_s + (0.007 if v01 >= 0.65 else 0.0))
            studio_dci_hits.append(DrumHit(round(t_sn, 4), v_name, v01, "L", 0, 0.0))
    for n_r in drum_rep.parts.get("snare_rolls", []):
        studio_dci_hits.append(DrumHit(round(n_r.start_s, 4), "marching_roll", round(max(0.45, min(0.94, n_r.velocity / 127.0)), 3), "E", 0, 0.0))
    for tk, sfz_v in (("high_tom", "quad_1"), ("mid_tom", "tom_2"), ("low_tom", "tom_3")):
        for n_t in drum_rep.parts[tk]:
            studio_dci_hits.append(DrumHit(round(n_t.start_s, 4), sfz_v, round(max(0.28, min(0.95, n_t.velocity / 127.0)), 3), "R", 0, 0.0))
    for n_c in drum_rep.parts["cymbals"]:
        studio_dci_hits.append(DrumHit(round(n_c.start_s, 4), "crash", round(max(0.40, min(0.92, n_c.velocity / 127.0)), 3), "R", 0, 0.0))

    # Continuous Swinging Big-Band Ride + Beat 2/4 `hh_chik` across ALL active groove bars (incl. softer Verse 1/2 —
    # strictly continuous through dynamics `pp..ff` without per-beat on/off dropouts, per CONSTRAINTS.md!)
    def _in_full_band_stop_void(t_q: float) -> bool:
        return any(va + 0.02 <= t_q <= vb - 0.02 for va, vb in pitched_tacet_voids)

    for b_i, (bs, be) in enumerate(clock_rep.bar_windows_s):
        bdur = be - bs
        if bar_regimes[b_i] != AcousticRegime.GROOVE_PULSE or bdur < 1.05 or bdur > 2.35:
            continue
        mid_b = 0.5 * (bs + be)
        d_bar_db = _local_window_rms_db(sl["drums"], sr, mid_b, half_win_s=0.45)
        b_bar_db = _local_window_rms_db(sl["bass"], sr, mid_b, half_win_s=0.45)
        o_bar_db = _local_window_rms_db(harm_slice, sr, mid_b, half_win_s=0.45)
        # Skip solo battery pickup (bass & harmony both silent), but NEVER drop out in soft vocal verses!
        if d_bar_db < -35.5 or (b_bar_db < -38.5 and o_bar_db < -37.5):
            continue
        base_dyn = 0.68 if (vocal_active_by_bar[b_i] and o_bar_db < -26.5) else 1.0
        sub_div = 16.0 if is_even_eighths_groove else 12.0
        tr = bdur / sub_div
        ride_pat = (
            ((0, 0.72), (2, 0.36), (4, 0.62), (6, 0.38), (8, 0.70), (10, 0.36), (12, 0.60), (14, 0.40))
            if is_even_eighths_groove
            else ((0, 0.74), (2, 0.30), (3, 0.62), (5, 0.44), (6, 0.70), (8, 0.28), (9, 0.60), (11, 0.46))
        )
        chik_slots = (4, 12) if is_even_eighths_groove else (3, 9)
        ghost_pat = ((9, 0.20), (14, 0.24)) if is_even_eighths_groove else ((7, 0.22), (11, 0.26))
        is_stop_stinger_bar = bar_archetypes[b_i] == BarTextureArchetype.H5_STOP_TIME_STINGER
        for r_sl, rv in ride_pat:
            ts_r = bs + r_sl * tr
            if ts_r < dur_s - 0.02:
                if is_stop_stinger_bar and r_sl > 0:
                    continue
                loc_d = _local_window_rms_db(sl["drums"], sr, ts_r, half_win_s=0.095)
                if loc_d >= -48.5 and not (is_stop_stinger_bar and _in_full_band_stop_void(ts_r)):
                    hit_scale = base_dyn * float(np.clip(0.55 + (loc_d + 37.0) * 0.042, 0.40, 1.08))
                    studio_dci_hits.append(DrumHit(round(ts_r, 4), "ride", round(max(0.14, rv * hit_scale), 3), "R", b_i, round(r_sl * 16.0 / sub_div, 2)))
        for ch_sl in chik_slots:
            ts_c = bs + ch_sl * tr
            if ts_c < dur_s - 0.02 and not is_stop_stinger_bar:
                loc_d = _local_window_rms_db(sl["drums"], sr, ts_c, half_win_s=0.095)
                if loc_d >= -49.0:
                    hit_scale = base_dyn * float(np.clip(0.58 + (loc_d + 37.0) * 0.042, 0.42, 1.05))
                    studio_dci_hits.append(DrumHit(round(ts_c, 4), "hh_chik", round(max(0.16, 0.58 * hit_scale), 3), "F", b_i, round(ch_sl * 16.0 / sub_div, 2)))
        for gh_sl, gh_v in ghost_pat:
            ts_g = bs + gh_sl * tr
            if ts_g < dur_s - 0.02 and _local_window_rms_db(sl["drums"], sr, ts_g, half_win_s=0.075) >= -38.5 and not _in_full_band_stop_void(ts_g):
                if not any(abs(h.time_s - ts_g) <= 0.045 for h in studio_dci_hits if "snare" in h.voice):
                    studio_dci_hits.append(DrumHit(round(ts_g, 4), "snare_ghost", round(gh_v * base_dyn, 3), "L", b_i, round(gh_sl * 16.0 / sub_div, 2)))

    # Also route detected `drum_rep.parts["hihat"]` (crucial for solo stop-time hi-hat/stick pickups where ride rests!)
    cym_ride_times = [h.time_s for h in studio_dci_hits if h.voice in ("ride", "hh_chik", "crash")]
    for n_h in drum_rep.parts["hihat"]:
        if not any(abs(t_cr - n_h.start_s) <= 0.038 for t_cr in cym_ride_times):
            vh_val = round(max(0.22, min(0.86, (n_h.velocity / 127.0) * 0.85)), 3)
            studio_dci_hits.append(DrumHit(round(n_h.start_s, 4), "hh_cl", vh_val, "R", 0, 0.0))
    studio_dci_hits.sort(key=lambda h: h.time_s)

    # Dynamic conductor role map: when `guitar + piano` physically dominates `other` by >= +4.5 dB in the input
    # recording (guitar/keys-driven song), promote `strand_steel_guitar_long` and `roads_rhodes` to `BRASS_CHOIR`
    # so rhythmic guitar/Rhodes comping is never ducked -18 dB as background pad under sustained brass!
    gp_rms = float(np.sqrt(np.mean((gtr + pno) ** 2))) + 1e-12
    oth_only_rms = float(np.sqrt(np.mean(sl["other"] ** 2))) + 1e-12
    is_guitar_keys_driven = (20.0 * math.log10(gp_rms / oth_only_rms)) >= 4.5
    role_map_out = dict(BLIND_TRACK_CONDUCTOR_ROLES)
    if is_guitar_keys_driven:
        role_map_out["strand_steel_guitar_long"] = ConductorRole.BRASS_CHOIR
        role_map_out["roads_rhodes"] = ConductorRole.BRASS_CHOIR

    # Pass 1 of ConductorEngine: legato overlap (+20 ms), 4-beat tenuto-marcato contour, section micro-pocket!
    conducted_only = conduct_symbolic_tracks(
        tracks,
        role_map_out,
        bar_windows_s=list(clock_rep.bar_windows_s),
        apply_pocket=True,
    )
    tracks = {k: conducted_only.get(k, []) for k in tracks}

    # Re-enforce sharp stop-time void cuts AFTER ConductorEngine +20ms legato overlap so stop-time breaks stay 100% clean!
    if pitched_tacet_voids:
        for tname, ns in tracks.items():
            if not ns or tname in drum_track_set:
                continue
            post_void: list[GateNote] = []
            for gn in ns:
                s_cur, e_cur = gn.start_s, gn.end_s
                drop_n = False
                for va, vb in pitched_tacet_voids:
                    if va + 0.015 <= s_cur < vb - 0.015:
                        drop_n = True
                        break
                    if s_cur < va + 0.015 and e_cur > va + 0.020:
                        e_cur = round(va + 0.015, 4)
                if not drop_n and (e_cur - s_cur) >= 0.048:
                    post_void.append(GateNote(s_cur, e_cur, gn.midi, gn.velocity, gn.articulation))
            tracks[tname] = post_void

    expr_ccs = build_expression_cc_from_stem(harm_slice, sr, t_offset_s=0.0)
    ww_kf: list[tuple[float, int, int]] = []
    for k_t in np.arange(0.0, dur_s, 0.18):
        m_db = _local_window_rms_db(ot_mid, sr, float(k_t), half_win_s=0.10)
        o_db = _local_window_rms_db(harm_slice, sr, float(k_t), half_win_s=0.10)
        cc_val = int(round(np.clip(86.0 - max(0.0, m_db + 26.0) * 1.6 + max(0.0, o_db - m_db) * 1.2, 52.0, 100.0)))
        ww_kf.append((round(float(k_t), 3), cc_val, cc_val))
    ww_ccs = compile_hermite_cc_arc(ww_kf, step_s=0.045)
    plunger_wah_ccs.sort(key=lambda c: (c.time_s, c.cc))

    upper_count = sum(
        len(tracks[k])
        for k in (
            "berlin_piccolo_short", "berlin_flute_sust", "berlin_flute_short",
            "berlin_clarinet_sust", "berlin_clarinet_short", "berlin_oboe_sust",
            "berlin_violins_a8", "berlin_violas_a5", "berlin_strings_spicc",
        )
    )
    arch_counts: dict[str, int] = {}
    for a in bar_archetypes:
        arch_counts[a.value] = arch_counts.get(a.value, 0) + 1

    return MultiLayerOrchestrationResult(
        preset_tracks=tracks,
        expression_ccs=expr_ccs,
        plunger_wah_ccs=plunger_wah_ccs,
        clock_report=clock_rep,
        key_root=key_root,
        key_mode=key_mode,
        drum_report=drum_rep,
        woodwind_ccs=ww_ccs,
        studio_dci_drum_hits=studio_dci_hits,
        track_conductor_roles=role_map_out,
        bar_archetypes=[a.value for a in bar_archetypes],
        vocal_active_by_bar=vocal_active_by_bar,
        allowed_chord_pcs_by_bar=allowed_chord_pcs_by_bar,
        shout_windows_s=shout_windows_s,
        dialogue_windows_s=dialogue_windows_s,
        layer_stats={
            "engine": "cryo_voice_stream_v8",
            "device_used": stream_dec.device_used,
            "groove_feel": "straight_16" if is_even_eighths_groove else "swing_triplet_12",
            "guitar_keys_driven": is_guitar_keys_driven,
            "forward_residual_db_gain": stream_dec.forward_residual_db_gain,
            "clock_source": clock_rep.clock_source,
            "fast_tempo_bpm": clock_rep.fast_tempo_bpm,
            "total_bars": n_bars,
            "symmetry_clusters": len(set(symmetry_clusters)),
            "pedal_bars": pedal_bars_detected,
            "riff_bars": riff_bars_detected,
            "upper_swirl_notes": len(swirl_notes),
            "upper_routed_events": upper_count,
            "plunger_events": plunger_events_count,
            "fall_events": fall_events_count,
            "chromatic_brass_pcs": sorted(chromatic_brass_pcs_emitted),
            "gran_cassa_hits": len(tracks["dynamo_gran_cassa"]),
            "tambourine_hits": len(tracks["gearbox_tambourine"]),
            "studio_dci_drum_hits": len(studio_dci_hits),
            "archetype_counts": arch_counts,
        },
    )


transcribe_and_orchestrate_cryo_v7 = transcribe_and_orchestrate_multilayer_v5
transcribe_and_orchestrate_cryo_v8 = transcribe_and_orchestrate_multilayer_v5
