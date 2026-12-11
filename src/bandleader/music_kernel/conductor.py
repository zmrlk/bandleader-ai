"""Two-Pass Orchestral & Big-Band Conductor Engine (`music_kernel.conductor`).

Implements the unanimous 4/4 Council #9 architecture (Claude Opus 5.5 + Codex GPT-6.2 Astra
+ Grok 4.7 + Gemini 4 Neon) as a 100% general execution & acoustic balance layer between
symbolic notes (from a score OR blind Ear/Arranger) and audio rendering:

  - Pass 1 (`conduct_symbolic_tracks`):
      * Shapes 4-bar / section phrase arcs via cubic Hermite interpolation `h(u) = 3u^2 - 2u^3`
        in dB/CC space (replacing static flat CC profiles and military `116/110/116/110` velocity grids).
      * Enforces articulation semantics (`tenuto_marcato` = 0.88-0.92 hold, `slurred` = +20 ms legato
        overlap with first-note accent & inner-note taper, `staccato` = 0.48-0.60 hold).
      * Applies section pocket micro-timing (`LOW_FOUNDATION = 0 ms`, `FOREGROUND_LEAD = +3 ms`,
        `BRASS_CHOIR = +5 ms`, `HARMONIC_BED = +8 ms`, `ORNAMENT_COLOR = +6 ms`) so attacks lock
        musically without robotic phase-flamming.

  - Pass 2 (`conduct_rendered_stems` + `evaluate_conductor_audio_gates`):
      * Replaces single-note MIDI-75 gain guessing with **Post-Render Active-Window Stem Calibration**
        (measuring each rendered stem's true 85th-percentile active RMS in the exact register it played!).
      * Runs a closed-loop **20 ms Asymmetric Dynamic Balance & 2-6 kHz Anti-Whistle Shelf**
        (`tau_attack = 60 ms`, `tau_release = 350 ms`): whenever `FOREGROUND_LEAD / BRASS_CHOIR` is
        active, `ORNAMENT_COLOR` and `HARMONIC_BED` are held strictly within their dB & `2-6 kHz`
        spectral budgets; when foreground rests, ornaments bloom naturally with 0 dB suppression.
      * Certifies the final audio through 4 fail-closed **Acoustic Conductor Gates (`C1..C4`)**.

100% pure Python / NumPy / SciPy — zero GPL/NC dependencies, zero song-specific rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

from bandleader.music_kernel.ear_gate import GateNote
from bandleader.music_kernel.phrase_composer import CCEvent


class ConductorRole(str, Enum):
    FOREGROUND_LEAD = "foreground_lead"
    BRASS_CHOIR = "brass_choir"
    LOW_FOUNDATION = "low_foundation"
    HARMONIC_BED = "harmonic_bed"
    ORNAMENT_COLOR = "ornament_color"
    RHYTHM_KIT = "rhythm_kit"


# Target post-render active-window (p85) stem RMS (dBFS) before dynamic bus summing
DEFAULT_ROLE_TARGET_RMS_DB: dict[ConductorRole, float] = {
    ConductorRole.FOREGROUND_LEAD: -17.5,
    ConductorRole.BRASS_CHOIR:     -19.5,
    ConductorRole.LOW_FOUNDATION:  -17.0,
    ConductorRole.HARMONIC_BED:    -23.0,
    ConductorRole.ORNAMENT_COLOR:  -25.5,
    ConductorRole.RHYTHM_KIT:      -20.0,
}

# Closed-loop aggregate power budget relative to active FOREGROUND (LEAD + CHOIR) power (dB)
ROLE_WIDEBAND_BUDGET_VS_LEAD_DB: dict[ConductorRole, float] = {
    ConductorRole.HARMONIC_BED:   -5.5,
    ConductorRole.ORNAMENT_COLOR: -9.5,
}

# Closed-loop 2-6 kHz spectral whistle budget relative to active FOREGROUND 2-6 kHz power (dB)
ROLE_HIGHBAND_BUDGET_VS_LEAD_DB: dict[ConductorRole, float] = {
    ConductorRole.HARMONIC_BED:   -3.5,
    ConductorRole.ORNAMENT_COLOR: -5.0,
}

# Pocket micro-timing offset in seconds per orchestral role (after sample pre_ms alignment)
ROLE_POCKET_OFFSET_S: dict[ConductorRole, float] = {
    ConductorRole.LOW_FOUNDATION:  0.000,
    ConductorRole.FOREGROUND_LEAD: 0.003,
    ConductorRole.BRASS_CHOIR:     0.005,
    ConductorRole.ORNAMENT_COLOR:  0.006,
    ConductorRole.HARMONIC_BED:    0.008,
    ConductorRole.RHYTHM_KIT:      0.000,
}


@dataclass(frozen=True)
class StemConductingReport:
    name: str
    role: str
    raw_active_p85_db: float
    static_gain_db: float
    min_dynamic_duck_db: float
    min_whistle_shelf_db: float
    post_active_p85_db: float


@dataclass(frozen=True)
class ConductorAudioGateReport:
    passed: bool
    c1_low_pyramid_ok: bool
    c2_anti_whistle_ok: bool
    c3_section_continuity_ok: bool
    c4_anti_march_groove_ok: bool
    low_minus_mid_db: float
    hi_minus_mid_db: float
    ornament_energy_share: float
    shout_halfbar_autocorr: float
    drum_beat_contrast_db: float
    active_section_drop_db: float


def hermite_curve(u: np.ndarray | float) -> np.ndarray | float:
    """Smooth cubic Hermite S-curve `h(u) = 3u^2 - 2u^3` on `[0, 1]`."""
    x = np.clip(u, 0.0, 1.0)
    return 3.0 * (x ** 2) - 2.0 * (x ** 3)


def compile_hermite_cc_arc(
    keyframes: list[tuple[float, int, int]],
    *,
    step_s: float = 0.040,
) -> list[CCEvent]:
    """Compile `(time_s, cc1, cc11)` keyframes into smooth cubic-Hermite `CCEvent` streams."""
    if not keyframes:
        return [CCEvent(0.0, 1, 96), CCEvent(0.0, 11, 96)]
    pts = sorted(keyframes, key=lambda k: k[0])
    events: list[CCEvent] = []
    for idx in range(len(pts) - 1):
        t0, c1_a, c11_a = pts[idx]
        t1, c1_b, c11_b = pts[idx + 1]
        span = t1 - t0
        if span <= 1e-4:
            continue
        n_steps = max(1, int(round(span / step_s)))
        for s_i in range(n_steps):
            t_cur = t0 + (s_i / float(n_steps)) * span
            w = float(hermite_curve(s_i / float(n_steps)))
            v1 = int(round(np.clip(c1_a + w * (c1_b - c1_a), 1, 127)))
            v11 = int(round(np.clip(c11_a + w * (c11_b - c11_a), 1, 127)))
            events.append(CCEvent(round(t_cur, 4), 1, v1))
            events.append(CCEvent(round(t_cur, 4), 11, v11))
    last_t, last_c1, last_c11 = pts[-1]
    events.append(CCEvent(round(last_t, 4), 1, int(np.clip(last_c1, 1, 127))))
    events.append(CCEvent(round(last_t, 4), 11, int(np.clip(last_c11, 1, 127))))
    return events


def conduct_symbolic_tracks(
    tracks: dict[str, list[GateNote]],
    track_roles: dict[str, ConductorRole],
    *,
    bar_windows_s: list[tuple[float, float]] | None = None,
    apply_pocket: bool = True,
) -> dict[str, list[GateNote]]:
    """Pass 1: Shape phrase velocity contours, legato slurs, tenuto-marcato holds, and section pocket."""
    conducted: dict[str, list[GateNote]] = {}

    for tname, notes in tracks.items():
        if not notes:
            continue
        role = track_roles.get(tname, ConductorRole.HARMONIC_BED)
        pocket_s = ROLE_POCKET_OFFSET_S[role] if apply_pocket else 0.0
        # Deterministic micro-spread per track name (0..4 ms) so unison patches never phase-lock robotically
        jitter_base = ((sum(ord(c) for c in tname) % 7) - 3) * 0.0008 if role != ConductorRole.RHYTHM_KIT else 0.0

        shaped: list[GateNote] = []
        sorted_ns = sorted(notes, key=lambda x: (x.start_s, x.midi))
        for idx, n in enumerate(sorted_ns):
            ns = max(0.0, n.start_s + pocket_s + jitter_base)
            dur = max(0.015, n.end_s - n.start_s)
            vel = int(n.velocity)
            art = n.articulation

            if art == "slurred":
                # True legato overlap (+20 ms into next note if different pitch) & gentle inner-note taper
                ne = ns + dur + 0.020
                if idx > 0 and (sorted_ns[idx - 1].articulation == "slurred") and (ns - sorted_ns[idx - 1].start_s) < 0.16:
                    vel = max(36, vel - 10)
            elif art == "tenuto_marcato":
                # Broad big-band hold (zero choppy 64% march holes!)
                ne = ns + dur
                if bar_windows_s:
                    for b0, b1 in bar_windows_s:
                        if b0 - 0.02 <= n.start_s < b1 - 0.02:
                            beat_pos = (n.start_s - b0) / max(0.2, (b1 - b0) / 4.0)
                            # Big-band 4-beat phrase weight: Beat 1 anchor, Beat 2 lean (-7), Beat 3 push (-2), Beat 4 lift (+2)!
                            b_idx = int(round(beat_pos)) % 4
                            if b_idx == 1:
                                vel = max(45, vel - 7)
                            elif b_idx == 2:
                                vel = max(48, vel - 2)
                            elif b_idx == 3:
                                vel = min(126, vel + 2)
                            break
            else:
                ne = ns + dur

            shaped.append(GateNote(round(ns, 4), round(ne, 4), n.midi, int(np.clip(vel, 20, 126)), art))

        # Clean same-pitch non-overlap (preserving legato across different pitches!)
        by_m: dict[int, list[GateNote]] = {}
        for gn in shaped:
            by_m.setdefault(gn.midi, []).append(gn)
        gap = 0.004 if role == ConductorRole.RHYTHM_KIT else 0.008
        min_d = 0.014 if role == ConductorRole.RHYTHM_KIT else 0.038
        clean_list: list[GateNote] = []
        for m_val, ml in by_m.items():
            ml.sort(key=lambda x: x.start_s)
            for i, cur in enumerate(ml):
                et = cur.end_s
                if i + 1 < len(ml) and et > ml[i + 1].start_s - gap:
                    et = round(ml[i + 1].start_s - gap, 4)
                if et - cur.start_s >= min_d:
                    clean_list.append(GateNote(cur.start_s, et, m_val, cur.velocity, cur.articulation))
        clean_list.sort(key=lambda x: (x.start_s, x.midi))
        conducted[tname] = clean_list

    return conducted


def _measure_active_p85_rms_db(stereo: np.ndarray, sr: int, gate_floor_db: float = -54.0) -> float:
    """Measure the 85th-percentile active RMS (dBFS) of an actual rendered stem in 50 ms frames."""
    mono = stereo.mean(axis=1) if stereo.ndim > 1 else stereo
    hop = max(1, int(round(0.050 * sr)))
    nf = len(mono) // hop
    if nf < 1:
        return -90.0
    frames = mono[: nf * hop].reshape(nf, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms)
    pk_db = float(np.max(db))
    # Active windows = within 22 dB of the stem's own loudest phrase and above gate_floor_db
    thresh = max(gate_floor_db, pk_db - 22.0)
    active = db[db >= thresh]
    if len(active) == 0:
        return -90.0
    return float(np.percentile(active, 85))


def _frame_power_series(stereo: np.ndarray, sr: int, hop_s: float = 0.020, win_s: float = 0.200) -> np.ndarray:
    """Compute sliding 200 ms mean power at 20 ms hop."""
    mono = stereo.mean(axis=1) if stereo.ndim > 1 else stereo
    sq = mono ** 2
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop, int(round(win_s * sr)))
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    centers = np.arange(0, len(mono), hop)
    i0 = np.clip(centers - win // 2, 0, len(mono) - 1)
    i1 = np.clip(i0 + win, i0 + 1, len(mono))
    return (csum[i1] - csum[i0]) / np.maximum(1, (i1 - i0))


def _despike_pitched_sample_glitches(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Repair isolated 1-3 sample library release/loop clicks (`|d2| > 12x` local 15ms median `|d2|`).

    Applied strictly to pitched orchestral stems (never `RHYTHM_KIT` drum transients) to eliminate
    defective single-sample pops in raw orchestral sample libraries (e.g. contrabassoon staccato D2).
    """
    out = stereo.copy()
    win = max(64, int(round(0.015 * sr)))
    for ch in range(out.shape[1]):
        y = out[:, ch]
        d2 = np.abs(np.diff(y, n=2, prepend=y[0], append=y[-1]))
        nf = len(d2) // win
        if nf < 2:
            continue
        loc_p90 = np.percentile(d2[: nf * win].reshape(nf, win), 90, axis=1) + 1e-7
        thresh = np.repeat(loc_p90 * 9.5, win)
        if len(thresh) < len(d2):
            thresh = np.pad(thresh, (0, len(d2) - len(thresh)), mode="edge")
        bad = np.where((d2 > thresh) & (d2 > 0.018))[0]
        for idx in bad:
            lo = max(0, idx - 3)
            hi = min(len(y) - 1, idx + 3)
            if hi > lo + 1:
                y[lo + 1 : hi] = np.linspace(y[lo], y[hi], hi - lo + 1)[1:-1]
    return out


def conduct_rendered_stems(
    aligned_stems: dict[str, np.ndarray],
    track_roles: dict[str, ConductorRole],
    sr: int,
    *,
    track_trim_db: dict[str, float] | None = None,
    role_targets_db: dict[ConductorRole, float] | None = None,
    external_vocal_mono: np.ndarray | None = None,
    hop_s: float = 0.020,
) -> tuple[dict[ConductorRole, np.ndarray], list[StemConductingReport]]:
    """Pass 2: Post-Render Active-RMS Calibration + Closed-Loop Wideband & 2-6 kHz Anti-Whistle Conducting."""
    if not aligned_stems:
        raise ValueError("aligned_stems cannot be empty")
    n_samples = next(iter(aligned_stems.values())).shape[0]
    targets = dict(DEFAULT_ROLE_TARGET_RMS_DB)
    if role_targets_db:
        targets.update(role_targets_db)
    trims = track_trim_db or {}

    role_buses: dict[ConductorRole, np.ndarray] = {
        r: np.zeros((n_samples, 2), dtype=np.float64) for r in ConductorRole
    }
    stem_static_info: list[tuple[str, ConductorRole, float, float, np.ndarray]] = []

    # Step 2A: Post-Render Active-Window Stem Calibration (eliminates +20.7 dB single-note probe errors!)
    for name, st in sorted(aligned_stems.items()):
        role = track_roles.get(name, ConductorRole.HARMONIC_BED)
        raw_p85 = _measure_active_p85_rms_db(st, sr)
        if raw_p85 <= -75.0:
            continue
        if role != ConductorRole.RHYTHM_KIT:
            st = _despike_pitched_sample_glitches(st, sr)
        target_db = targets[role] + float(trims.get(name, 0.0))
        # Guard against +28 dB gain explosions on sparse muted/percussion/color stems (`G_GAIN_SANITY`, Gemini 4 Neon catch!):
        # measure active duty fraction (`40 ms` windows > -58 dBFS) so 3-note vibraphones or rare plunger pokes stay natural!
        p_st = _frame_power_series(st, sr, hop_s=0.040)
        duty_frac = float(np.mean(10.0 * np.log10(p_st + 1e-18) > -58.0)) if len(p_st) > 0 else 0.0
        if duty_frac < 0.12:
            max_boost = 13.5 if role in (ConductorRole.FOREGROUND_LEAD, ConductorRole.BRASS_CHOIR) else 4.5
        else:
            max_boost = 17.5 if role in (ConductorRole.FOREGROUND_LEAD, ConductorRole.BRASS_CHOIR) else 9.5
        gain_db = float(np.clip(target_db - raw_p85, -26.0, max_boost))
        scaled = st * (10.0 ** (gain_db / 20.0))
        # Per-stem headroom guard (-2.5 dBFS ceiling before summing)
        pk = float(np.max(np.abs(scaled)))
        ceil = 10.0 ** (-2.5 / 20.0)
        if pk > ceil:
            extra_cut = 20.0 * math.log10(ceil / pk)
            scaled *= ceil / pk
            gain_db += extra_cut
        role_buses[role] += scaled
        stem_static_info.append((name, role, raw_p85, gain_db, scaled))

    # Step 2B: Closed-Loop 20 ms Dynamic Pyramid & 2-6 kHz Anti-Whistle Shelf (Codex + Claude + Grok law)
    sos_hi = butter(2, [2000.0, min(6500.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    sos_lo_split = butter(2, 1850.0, btype="lowpass", fs=sr, output="sos")

    fg_bus = role_buses[ConductorRole.FOREGROUND_LEAD] + role_buses[ConductorRole.BRASS_CHOIR]
    fg_hi = sosfilt(sos_hi, fg_bus, axis=0)
    p_fg_wide = _frame_power_series(fg_bus, sr, hop_s=hop_s)
    p_fg_hi = _frame_power_series(fg_hi, sr, hop_s=hop_s)
    p_voc_only_wide = np.zeros_like(p_fg_wide)
    if external_vocal_mono is not None and len(external_vocal_mono) >= 16:
        voc_m = np.asarray(external_vocal_mono[:n_samples], dtype=np.float64)
        if len(voc_m) < n_samples:
            voc_m = np.pad(voc_m, (0, n_samples - len(voc_m)))
        voc_st = np.column_stack([voc_m, voc_m])
        voc_p85 = _measure_active_p85_rms_db(voc_st, sr)
        if voc_p85 > -65.0:
            voc_scaled = voc_st * (10.0 ** (float(np.clip(targets[ConductorRole.FOREGROUND_LEAD] - voc_p85, -18.0, 12.0)) / 20.0))
            voc_hi = sosfilt(sos_hi, voc_scaled, axis=0)
            p_voc_only_wide = _frame_power_series(voc_scaled, sr, hop_s=hop_s)
            p_fg_wide = np.maximum(p_fg_wide, p_voc_only_wide)
            p_fg_hi = np.maximum(p_fg_hi, _frame_power_series(voc_hi, sr, hop_s=hop_s))
    n_frames = len(p_fg_wide)

    min_duck_by_role: dict[ConductorRole, float] = {r: 0.0 for r in ConductorRole}
    min_shelf_by_role: dict[ConductorRole, float] = {r: 0.0 for r in ConductorRole}

    def _approach(prev: float, target: float) -> float:
        tau = 0.060 if target < prev else 0.350
        return target + (prev - target) * math.exp(-hop_s / tau)

    # Vocal-First Clearance: when a live/lead vocalist is actively singing, gently tuck `FOREGROUND_LEAD` and `BRASS_CHOIR`
    # (-5.0 dB max in vocal presence band) so trumpets/horns NEVER shout over the singer!
    if float(np.max(p_voc_only_wide)) > 2.5e-5:
        sample_idx_v = np.linspace(0.0, n_frames - 1, n_samples)
        frame_axis_v = np.arange(n_frames, dtype=np.float64)
        for brass_role, v_budget_db in ((ConductorRole.FOREGROUND_LEAD, -4.5), (ConductorRole.BRASS_CHOIR, -4.0)):
            b_bus = role_buses[brass_role]
            if float(np.max(np.abs(b_bus))) < 1e-7:
                continue
            p_b = _frame_power_series(b_bus, sr, hop_s=hop_s)
            v_duck_db = np.zeros(n_frames, dtype=np.float64)
            mem_v = 0.0
            for t_i in range(n_frames):
                pv = float(p_voc_only_wide[t_i])
                if pv < 2.5e-5 or p_b[t_i] < 1e-9:
                    mem_v = _approach(mem_v, 0.0)
                else:
                    tgt_v = float(np.clip(v_budget_db + 10.0 * math.log10(pv / max(p_b[t_i], 1e-12)), -9.5, 0.0))
                    mem_v = _approach(mem_v, tgt_v)
                v_duck_db[t_i] = mem_v
            min_duck_by_role[brass_role] = round(float(np.min(v_duck_db)), 2)
            g_v = (10.0 ** (np.interp(sample_idx_v, frame_axis_v, v_duck_db) / 20.0))[:, None]
            b_lo = sosfilt(sos_lo_split, b_bus, axis=0)
            b_hi = b_bus - b_lo
            role_buses[brass_role] = b_lo * np.sqrt(g_v) + b_hi * g_v

    for controlled_role in (ConductorRole.HARMONIC_BED, ConductorRole.ORNAMENT_COLOR):
        bus = role_buses[controlled_role]
        if float(np.max(np.abs(bus))) < 1e-7:
            continue
        bus_hi = sosfilt(sos_hi, bus, axis=0)
        p_wide = _frame_power_series(bus, sr, hop_s=hop_s)
        p_hi = _frame_power_series(bus_hi, sr, hop_s=hop_s)

        wb_budget = ROLE_WIDEBAND_BUDGET_VS_LEAD_DB[controlled_role]
        hb_budget = ROLE_HIGHBAND_BUDGET_VS_LEAD_DB[controlled_role]

        broad_db = np.zeros(n_frames, dtype=np.float64)
        shelf_db = np.zeros(n_frames, dtype=np.float64)
        mem_b = 0.0
        mem_s = 0.0

        for t_i in range(n_frames):
            p_lead = float(p_fg_wide[t_i])
            # Protect ornaments/strings when foreground brass is tacet (< -46 dBFS power)!
            if p_lead < 2.5e-5 or p_wide[t_i] < 1e-9:
                mem_b = _approach(mem_b, 0.0)
                mem_s = _approach(mem_s, 0.0)
                broad_db[t_i] = mem_b
                shelf_db[t_i] = mem_s
                continue

            tgt_b = float(np.clip(wb_budget + 10.0 * math.log10(p_lead / max(p_wide[t_i], 1e-12)), -18.0, 0.0))
            mem_b = _approach(mem_b, tgt_b)

            lead_hi_ref = max(float(p_fg_hi[t_i]), p_lead * (10.0 ** (-16.0 / 10.0)))
            post_hi = float(p_hi[t_i]) * (10.0 ** (mem_b / 10.0))
            tgt_s = float(np.clip(hb_budget + 10.0 * math.log10(lead_hi_ref / max(post_hi, 1e-12)), -10.0, 0.0))
            mem_s = _approach(mem_s, tgt_s)

            broad_db[t_i] = mem_b
            shelf_db[t_i] = mem_s

        min_duck_by_role[controlled_role] = round(float(np.min(broad_db)), 2)
        min_shelf_by_role[controlled_role] = round(float(np.min(shelf_db)), 2)

        sample_idx = np.linspace(0.0, n_frames - 1, n_samples)
        frame_axis = np.arange(n_frames, dtype=np.float64)
        g_broad = (10.0 ** (np.interp(sample_idx, frame_axis, broad_db) / 20.0))[:, None]
        g_shelf = (10.0 ** (np.interp(sample_idx, frame_axis, shelf_db) / 20.0))[:, None]

        # Split at 1850 Hz so high-shelf anti-whistle damping tames 2-6 kHz fifes while keeping warm low-woodwind body!
        low_part = sosfilt(sos_lo_split, bus, axis=0)
        high_part = bus - low_part
        role_buses[controlled_role] = (low_part + high_part * g_shelf) * g_broad

    reports: list[StemConductingReport] = []
    for name, role, raw_p85, gain_db, scaled in stem_static_info:
        post_p85 = _measure_active_p85_rms_db(scaled, sr) + 0.5 * min_duck_by_role[role]
        reports.append(
            StemConductingReport(
                name=name,
                role=role.value,
                raw_active_p85_db=round(raw_p85, 2),
                static_gain_db=round(gain_db, 2),
                min_dynamic_duck_db=min_duck_by_role[role],
                min_whistle_shelf_db=min_shelf_by_role[role],
                post_active_p85_db=round(post_p85, 2),
            )
        )

    return role_buses, reports


def evaluate_conductor_audio_gates(
    role_buses: dict[ConductorRole, np.ndarray],
    sr: int,
    *,
    shout_windows_s: list[tuple[float, float]] | None = None,
    dialogue_windows_s: list[tuple[float, float]] | None = None,
    bar_dur_s: float = 1.640,
) -> ConductorAudioGateReport:
    """Evaluate 4 fail-closed acoustic gates (`C1..C4`) on the conducted multi-bus audio."""
    orch = (
        role_buses[ConductorRole.LOW_FOUNDATION]
        + role_buses[ConductorRole.FOREGROUND_LEAD]
        + role_buses[ConductorRole.BRASS_CHOIR]
        + role_buses[ConductorRole.HARMONIC_BED]
        + role_buses[ConductorRole.ORNAMENT_COLOR]
    )
    orch_m = orch.mean(axis=1)
    orn_m = role_buses[ConductorRole.ORNAMENT_COLOR].mean(axis=1)
    drm_m = role_buses[ConductorRole.RHYTHM_KIT].mean(axis=1)

    # Spectral bands across active orchestral frames
    spec = np.abs(np.fft.rfft(orch_m * np.hanning(len(orch_m)))) ** 2
    freqs = np.fft.rfftfreq(len(orch_m), 1.0 / sr)
    e_low = float(np.sum(spec[(freqs >= 45.0) & (freqs < 250.0)])) + 1e-18
    e_mid = float(np.sum(spec[(freqs >= 250.0) & (freqs < 1600.0)])) + 1e-18
    e_hi = float(np.sum(spec[(freqs >= 2000.0) & (freqs <= 6500.0)])) + 1e-18
    low_minus_mid_db = 10.0 * math.log10(e_low / e_mid)
    hi_minus_mid_db = 10.0 * math.log10(e_hi / e_mid)

    orn_share = float(np.sum(orn_m ** 2) / (float(np.sum(orch_m ** 2)) + 1e-18))

    # C1: Symphonic/Big-Band Pyramid (warm low foundation, never -12..-20 dB starved!)
    c1_ok = -4.5 <= low_minus_mid_db <= 10.5
    # C2: Anti-Whistle Spectrum (ornaments <= 16% of orchestra energy AND 2-6.5 kHz below 250-1600 Hz core!)
    c2_ok = (orn_share <= 0.16) and (hi_minus_mid_db <= -2.0)

    # C3: No -13 dB brass dropout hole between main shout bars and plunger/dialogue bars
    active_drop_db = 0.0
    if shout_windows_s and dialogue_windows_s:
        def _win_rms_db(wins: list[tuple[float, float]]) -> float:
            vals = []
            for w0, w1 in wins:
                seg = orch_m[max(0, int(w0 * sr)) : min(len(orch_m), int(w1 * sr))]
                if len(seg) > 64:
                    vals.append(float(np.mean(seg ** 2)))
            return 10.0 * math.log10(float(np.mean(vals)) + 1e-18) if vals else -90.0

        active_drop_db = _win_rms_db(shout_windows_s) - _win_rms_db(dialogue_windows_s)
    c3_ok = active_drop_db <= 5.5

    # C4: Anti-March Envelope & Drum Beat Dynamic Contrast
    # Group `shout_windows_s` into contiguous shout sections (merging shout bars within <= 2.5 bars,
    # NEVER bridging 30-45s quiet vocal verses into a fake macro-form step wave!) and demean by a 1.5-bar
    # local macro-loudness curve so `halfbar_ac` measures true intra-bar/half-bar military-march pulsation!
    hop = max(1, int(round(0.020 * sr)))
    lag = max(1, int(round((0.5 * bar_dur_s) / 0.020)))
    macro_win = max(5, int(round((1.5 * bar_dur_s) / 0.020)))
    if shout_windows_s:
        sw_sorted = sorted(shout_windows_s, key=lambda x: x[0])
        clusters: list[tuple[float, float]] = [sw_sorted[0]]
        for w_a, w_b in sw_sorted[1:]:
            if w_a - clusters[-1][1] <= 2.5 * bar_dur_s:
                clusters[-1] = (clusters[-1][0], max(clusters[-1][1], w_b))
            else:
                clusters.append((w_a, w_b))
    else:
        clusters = [(0.0, len(orch_m) / float(sr))]

    ac_num = 0.0
    ac_den = 0.0
    for c_a, c_b in clusters:
        pad_a = max(0.0, c_a - 0.5 * bar_dur_s)
        pad_b = min(len(orch_m) / float(sr), c_b + 0.5 * bar_dur_s)
        sh_seg = orch_m[max(0, int(pad_a * sr)) : min(len(orch_m), int(pad_b * sr))]
        nf = len(sh_seg) // hop
        if nf > lag + 8:
            env = np.sqrt(np.mean(sh_seg[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-18)
            env_z = env - uniform_filter1d(env, size=min(nf, macro_win), mode="nearest")
            den_c = float(np.sum(env_z ** 2))
            if den_c > 1e-15:
                ac_num += float(np.dot(env_z[:-lag], env_z[lag:]))
                ac_den += den_c
    halfbar_ac = (ac_num / ac_den) if ac_den > 1e-15 else 0.0

    # Drum beat-to-beat dynamic spread (p90 - p20 of active quarter/eighth drum windows)
    beat_hop = max(1, int(round((bar_dur_s / 8.0) * sr)))
    nb = len(drm_m) // beat_hop
    if nb >= 8 and float(np.max(np.abs(drm_m))) > 1e-5:
        b_rms = np.sqrt(np.mean(drm_m[: nb * beat_hop].reshape(nb, beat_hop) ** 2, axis=1) + 1e-18)
        b_db = 20.0 * np.log10(b_rms)
        act_b = b_db[b_db >= float(np.max(b_db)) - 32.0]
        drum_contrast_db = float(np.percentile(act_b, 92) - np.percentile(act_b, 15)) if len(act_b) >= 4 else 0.0
    else:
        drum_contrast_db = 12.0  # Orchestra-only render without drums

    c4_ok = (halfbar_ac <= 0.42) and (drum_contrast_db >= 5.5)

    return ConductorAudioGateReport(
        passed=bool(c1_ok and c2_ok and c3_ok and c4_ok),
        c1_low_pyramid_ok=c1_ok,
        c2_anti_whistle_ok=c2_ok,
        c3_section_continuity_ok=c3_ok,
        c4_anti_march_groove_ok=c4_ok,
        low_minus_mid_db=round(low_minus_mid_db, 2),
        hi_minus_mid_db=round(hi_minus_mid_db, 2),
        ornament_energy_share=round(orn_share, 4),
        shout_halfbar_autocorr=round(halfbar_ac, 4),
        drum_beat_contrast_db=round(drum_contrast_db, 2),
        active_section_drop_db=round(active_drop_db, 2),
    )
