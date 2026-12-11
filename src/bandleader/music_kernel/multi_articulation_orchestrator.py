"""8-Family Multi-Articulation Orchestrator consuming `arranger_s1.EnsembleIntent` + Global Functional Ear.

Realizes distinct, idiomatic orchestral parts (zero `CASIO_CLONE`, real dynamic velocities,
real short/staccato/spiccato/marcato/fall/sustain SINE preset routing) across:
  1. `drums`         — NMF-decomposed DCI & kit drums (with Hi-Hat, pitched Tenors/Toms, FALSE_KICK==0)
  2. `bass_low`      — Berlin Basses (sust/spicc) + Berlin Tuba (sust/short) + Rotary Bari Sax
  3. `guitar_keys`   — Strand Steel Guitar + Berlin Harp + Roads Rhodes
  4. `brass_lead`    — Berlin Trumpets a3 (sust/short) + Rotary Lead (sustacc/marc/stacc/fall)
  5. `brass_harm`    — Berlin Horns a4 (sust/short) + Berlin Trombones a3 (sust/short) + Rotary Brass Stacc
  6. `strings_high`  — Berlin Violins a8 + Violas a5 + Berlin Strings Spiccato
  7. `strings_low`   — Berlin Celli a5 + Berlin Basses (sust/spicc)
  8. `woodwinds_sax` — Berlin Flute (sust/short) + Clarinet (sust/short) + Woodwinds + Rotary Sax (marc/stacc)

Pure Python/NumPy — zero librosa, zero soxr.
"""

from __future__ import annotations

from dataclasses import dataclass

from bandleader.arranger_s1.schema import BarEarContext, EnsembleIntent
from bandleader.music_kernel.ear_gate import INSTRUMENT_RANGES, GateNote, scale_pitch_classes


def _fold(midi: int, lo: int, hi: int) -> int:
    """Fold `midi` by octaves toward `[lo, hi]` while STRICTLY preserving `midi % 12`."""
    pc = int(midi) % 12
    cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
    mid = 0.5 * (lo + hi)
    if cands:
        return min(cands, key=lambda m: abs(m - mid))
    best_oct = int(round((mid - pc) / 12.0))
    return best_oct * 12 + pc


def _slot_time(bar_start: float, bar_end: float, slot: int) -> float:
    return bar_start + (bar_end - bar_start) * (max(0, min(16, slot)) / 16.0)


def _bar_dynamic_vel(ctx: BarEarContext, base: int, slot: int) -> int:
    # Derive musical dynamic velocity from acoustic brass/bass energy + downbeat/backbeat metric accent
    energy_norm = max(0.0, min(1.0, (ctx.brass_band_rms_db + 38.0) / 24.0))
    accent = 8 if slot in (0, 8) else (4 if slot in (4, 12, 14) else -4)
    v = int(round(base - 14 + 28 * energy_norm + accent))
    return max(44, min(122, v))


def _triad_in_range(chord_pcs: tuple[int, ...], root_pc: int, lo: int, hi: int, center: int) -> list[int]:
    pcs = list(chord_pcs) if len(chord_pcs) >= 3 else [root_pc, (root_pc + 3) % 12, (root_pc + 7) % 12]
    base = _fold(60 + root_pc, max(lo, center - 7), min(hi - 6, center + 3))
    out = [base]
    for pc in pcs[1:3]:
        cands = [m for m in range(lo, hi + 1) if m % 12 == pc and m > base]
        if not cands:
            cands = [m for m in range(lo, hi + 1) if m % 12 == pc]
        if cands:
            chosen = min(cands, key=lambda m: abs(m - (base + 5)))
            if all(abs(chosen - x) > 1 for x in out):
                out.append(chosen)
    return sorted(set(out))


@dataclass
class MultiArticulationScore:
    """Per-SINE-preset note streams + family summary for `evaluate_ensemble_arrangement_gate`."""

    preset_tracks: dict[str, list[GateNote]]
    family_notes: dict[str, list[GateNote]]


def orchestrate_8_families(
    contexts: list[BarEarContext],
    intents: list[EnsembleIntent],
    global_bass_notes: list[GateNote],
    global_lead_notes: list[GateNote],
    nmf_drum_parts: dict[str, list[GateNote]],
) -> MultiArticulationScore:
    """Realize `EnsembleIntent` across 26 multi-articulation SINE tracks with zero Casio cloning."""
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
        "rotary_tpt_stacc": [],
        "rotary_brass_fall": [],
        # Brass Harm
        "berlin_horns": [],
        "berlin_horns_short": [],
        "berlin_trombones_a3": [],
        "berlin_trombones_a3_short": [],
        "rotary_brass_stacc": [],
        # Strings High & Low
        "berlin_violins_a8": [],
        "berlin_violas_a5": [],
        "berlin_celli_a5": [],
        "berlin_strings_spicc": [],
        # Woodwinds & Sax
        "berlin_flute_sust": [],
        "berlin_clarinet_sust": [],
        "berlin_clarinet_short": [],
        "berlin_woodwinds_sust": [],
        "rotary_sax_marc": [],
        "rotary_sax_stacc": [],
        # Drums (11 Dynamo/Gearbox presets incl. Hi-Hat!)
        "dynamo_snare_ens": [],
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
    fam_notes: dict[str, list[GateNote]] = {
        "drums": [],
        "bass_low": [],
        "guitar_keys": [],
        "brass_lead": [],
        "brass_harm": [],
        "strings_high": [],
        "strings_low": [],
        "woodwinds_sax": [],
    }

    def _emit(fam: str, preset_names: tuple[str, ...], note: GateNote) -> None:
        fam_notes[fam].append(note)
        for pn in preset_names:
            tracks[pn].append(note)

    for idx, (ctx, intent) in enumerate(zip(contexts, intents)):
        b0, b1 = ctx.start_s, ctx.end_s
        bar_dur = max(0.30, b1 - b0)
        slot_dur = bar_dur / 16.0
        roles = intent.family_roles
        scale_pcs = sorted(scale_pitch_classes(ctx.key_root, ctx.key_mode))
        cuts = set(ctx.cut_slots)

        def _not_cut(sl: int) -> bool:
            return sl not in cuts

        # --- 1. BASS LOW ---
        r_bass = roles.get("bass_low", "tacet")
        bar_bass = [n for n in global_bass_notes if b0 - 0.05 <= n.start_s < b1 - 0.05]
        root_tuba = _fold(36 + ctx.root_pc, 34, 52)
        if r_bass == "sub_pedal":
            src = bar_bass or [GateNote(round(b0, 4), round(b1 - 0.02, 4), root_tuba, _bar_dynamic_vel(ctx, 74, 0), "sustained")]
            for n in src:
                _emit("bass_low", ("berlin_basses", "berlin_tuba_sust"), n)
        elif r_bass in ("kick_lock_stacc", "brass_unison_riff"):
            slots = ctx.kick_slots or (0, 6, 8, 12)
            for sl in slots:
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                # Match concurrent extracted bass F0 if present, else chord root
                match = [n.midi for n in bar_bass if n.start_s - 0.08 <= ts <= n.end_s + 0.08]
                m = _fold(match[0] if match else root_tuba, 34, 54)
                dur = min(0.24, max(0.11, 2.2 * slot_dur))
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + dur), 4), m, _bar_dynamic_vel(ctx, 94, sl), "staccato")
                _emit("bass_low", ("berlin_basses_spicc", "berlin_tuba_short", "rotary_bari_marc"), gn)
        elif r_bass == "walking_line":
            next_root = contexts[idx + 1].root_pc if idx + 1 < len(contexts) else ctx.root_pc
            fifth_pc = (ctx.root_pc + 7) % 12
            third_pc = ctx.chord_pcs[1] if len(ctx.chord_pcs) > 1 else (ctx.root_pc + 3) % 12
            appr_pc = (next_root - 1) % 12 if ((next_root - 1) % 12) in scale_pcs else (next_root + 2) % 12
            walk_pcs = (ctx.root_pc, third_pc, fifth_pc, appr_pc)
            for bi_q, pc in enumerate(walk_pcs):
                sl = bi_q * 4
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                m = _fold(36 + pc, 34, 54)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 3.2 * slot_dur), 4), m, _bar_dynamic_vel(ctx, 84, sl), "spiccato")
                _emit("bass_low", ("berlin_basses_spicc",), gn)

        # --- 2. GUITAR / KEYS / HARP (gated by real acoustic guitar/ballad presence!) ---
        r_gk = roles.get("guitar_keys", "tacet")
        has_real_guitar = ctx.guitar_rms_db >= -38.0
        is_ballad_bar = (ctx.bass_rms_db < -48.0) and not (ctx.kick_slots or ctx.snare_slots)
        if r_gk == "drive_chops" and not has_real_guitar:
            # Never blast 8th-note guitar power-chops when guitar stem is silent (-80 dB)!
            r_gk = "arpeggio_pulse" if is_ballad_bar else ("offbeat_comp" if ctx.vocal_active else "tacet")
        gk_triad = _triad_in_range(ctx.chord_pcs, ctx.root_pc, 48, 76, 60)
        if r_gk == "arpeggio_pulse":
            # Flowing 8th-note harp + acoustic guitar arpeggio (up-down wave: 0,1,2,1,0,1,2,1)
            arp_seq = [gk_triad[i % len(gk_triad)] for i in (0, 1, 2, 1, 0, 1, 2, 1)]
            for step_i, m in enumerate(arp_seq):
                sl = step_i * 2
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 2.4 * slot_dur), 4), m, _bar_dynamic_vel(ctx, 72, sl), "sustained")
                _emit("guitar_keys", ("berlin_harp", "strand_steel_guitar_long"), gn)
        elif r_gk == "offbeat_comp":
            # Syncopated offbeat guitar/Rhodes comping on "&" of each beat (slots 2, 6, 10, 14)
            for sl in (2, 6, 10, 14):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 82, sl)
                for m in gk_triad:
                    gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 1.6 * slot_dur), 4), m, vel, "staccato")
                    _emit("guitar_keys", ("strand_steel_guitar_long", "roads_rhodes"), gn)
        elif r_gk == "drive_chops":
            # Chorus electric/steel guitar + Rhodes 8th-note power drive (root + 5th + octave!)
            r_m = _fold(48 + ctx.root_pc, 48, 64)
            power = [r_m, r_m + 7, r_m + 12]
            for sl in (0, 2, 4, 6, 8, 10, 12, 14):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 94 if sl in (0, 4, 8, 12) else 76, sl)
                for m in power:
                    gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 1.5 * slot_dur), 4), m, vel, "marcato")
                    _emit("guitar_keys", ("strand_steel_guitar_long", "roads_rhodes"), gn)
        elif r_gk == "swell_pad":
            for m in gk_triad:
                gn = GateNote(round(b0, 4), round(b1 - 0.02, 4), m, _bar_dynamic_vel(ctx, 68, 0), "sustained")
                _emit("guitar_keys", ("roads_rhodes",), gn)

        # --- 3. BRASS LEAD (Trumpets) ---
        r_bl = roles.get("brass_lead", "tacet")
        top_tpt = _fold(72 + (ctx.chord_pcs[-1] if ctx.chord_pcs else ctx.root_pc), 65, 81)
        bar_leads = [n for n in global_lead_notes if b0 - 0.04 <= n.start_s < b1 - 0.04]
        if r_bl == "melody_shout":
            if bar_leads:
                for n in bar_leads:
                    _emit("brass_lead", ("berlin_trumpets_a3", "rotary_tpt_sustacc"), n)
            else:
                # Rhythmic fanfare lead motif on chord tones (5th -> 3rd -> root/top)
                motif_pcs = list(reversed(ctx.chord_pcs))
                for k_i, sl in enumerate((0, 6, 8, 14)):
                    if not _not_cut(sl):
                        continue
                    ts = _slot_time(b0, b1, sl)
                    m = _fold(72 + motif_pcs[k_i % len(motif_pcs)], 65, 81)
                    dur = max(0.14, (3.2 if sl in (0, 8) else 1.8) * slot_dur)
                    gn = GateNote(round(ts, 4), round(min(b1 - 0.015, ts + dur), 4), m, _bar_dynamic_vel(ctx, 102, sl), "marcato")
                    _emit("brass_lead", ("berlin_trumpets_a3", "rotary_tpt_marc"), gn)
        elif r_bl == "staccato_hit":
            hit_sl = tuple(sorted(set((ctx.kick_slots[:2] if ctx.kick_slots else (0,)) + ((ctx.anticipation_slot,) if ctx.anticipation_slot is not None else (8,)))))
            for sl in hit_sl:
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.14), 4), top_tpt, _bar_dynamic_vel(ctx, 100, sl), "staccato")
                _emit("brass_lead", ("berlin_trumpets_a3_short", "rotary_tpt_stacc"), gn)
        elif r_bl == "call_answer_stab":
            breaths = [sl for sl in ctx.vocal_breath_slots if sl in (4, 6, 10, 12, 14) and _not_cut(sl)]
            for sl in breaths[:2]:
                ts = _slot_time(b0, b1, sl)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.22), 4), top_tpt, _bar_dynamic_vel(ctx, 92, sl), "marcato")
                _emit("brass_lead", ("rotary_tpt_marc", "berlin_trumpets_a3_short"), gn)
        elif r_bl == "fall_cut":
            cut_sl = min(cuts) if cuts else 8
            end_t = max(b0 + 0.22, _slot_time(b0, b1, max(2, cut_sl)))
            gn = GateNote(round(max(b0, end_t - 0.32), 4), round(end_t - 0.01, 4), top_tpt, _bar_dynamic_vel(ctx, 106, 0), "marcato")
            _emit("brass_lead", ("rotary_brass_fall", "berlin_trumpets_a3_short"), gn)

        # --- 4. BRASS HARM (French Horns + Trombones) ---
        r_bh = roles.get("brass_harm", "tacet")
        hrn_voic = _triad_in_range(ctx.chord_pcs, ctx.root_pc, 48, 72, 59)
        tbn_voic = _triad_in_range(ctx.chord_pcs, ctx.root_pc, 42, 65, 52)
        if r_bh == "warm_swell":
            end_w = _slot_time(b0, b1, min(cuts)) - 0.02 if cuts else (b1 - 0.02)
            if end_w - b0 >= 0.22:
                vel = _bar_dynamic_vel(ctx, 74, 0)
                for m in hrn_voic:
                    _emit("brass_harm", ("berlin_horns",), GateNote(round(b0, 4), round(end_w, 4), m, vel, "sustained"))
                for m in tbn_voic[:2]:
                    _emit("brass_harm", ("berlin_trombones_a3",), GateNote(round(b0, 4), round(end_w, 4), m, max(44, vel - 4), "sustained"))
        elif r_bh == "punch_shell":
            p_slots = (4, 12) if ctx.vocal_active else (0, 4, 8, 12, 14)
            for sl in p_slots:
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 94, sl)
                for m in hrn_voic:
                    _emit("brass_harm", ("berlin_horns_short",), GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.18), 4), m, vel, "staccato"))
                for m in tbn_voic[:2]:
                    _emit("brass_harm", ("berlin_trombones_a3_short",), GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.18), 4), m, vel, "staccato"))
        elif r_bh == "bass_counter":
            c_slots = (2, 6, 10, 14)
            for sl in c_slots:
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 86, sl)
                for m in tbn_voic[:2]:
                    _emit("brass_harm", ("berlin_trombones_a3_short",), GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.16), 4), m, vel, "staccato"))
        elif r_bh == "hard_cut":
            for sl in (0, 3, 6):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 104, sl)
                for m in hrn_voic:
                    _emit("brass_harm", ("rotary_brass_stacc", "berlin_horns_short"), GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.13), 4), m, vel, "staccato"))

        # --- 5. STRINGS HIGH (Violins I/II + Violas) ---
        r_sh = roles.get("strings_high", "tacet")
        str_hi_v = _triad_in_range(ctx.chord_pcs, ctx.root_pc, 60, 86, 73)
        if r_sh in ("legato_bed", "soaring_climax"):
            vel = _bar_dynamic_vel(ctx, 88 if r_sh == "soaring_climax" else 70, 0)
            for m in str_hi_v[1:]:
                _emit("strings_high", ("berlin_violins_a8",), GateNote(round(b0, 4), round(b1 - 0.02, 4), m, vel, "sustained"))
            _emit("strings_high", ("berlin_violas_a5",), GateNote(round(b0, 4), round(b1 - 0.02, 4), str_hi_v[0], max(44, vel - 4), "sustained"))
        elif r_sh == "spiccato_ostinato":
            # Cinematic 8th-note driving ostinato wave (root -> 5th -> octave -> 3rd -> ...)
            r_ost = _fold(60 + ctx.root_pc, 62, 74)
            third_iv = 4 if ctx.key_mode == "major" else 3
            ost_pattern = [r_ost, r_ost + 7, r_ost + 12, r_ost + third_iv, r_ost, r_ost + 7, r_ost + 12, r_ost + 7]
            for st_i, m in enumerate(ost_pattern):
                sl = st_i * 2
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.13), 4), m, _bar_dynamic_vel(ctx, 86, sl), "spiccato")
                _emit("strings_high", ("berlin_strings_spicc",), gn)
        elif r_sh == "counter_melody":
            # Lyrical violin counter-phrase strictly inside vocal breath window
            b_slots = [sl for sl in ctx.vocal_breath_slots if sl >= 6 and _not_cut(sl)]
            if len(b_slots) >= 2:
                s_a = b_slots[0]
                s_b = min(14, s_a + 4)
                ta = _slot_time(b0, b1, s_a)
                tb = _slot_time(b0, b1, s_b)
                m1 = str_hi_v[-1]
                # Stepwise diatonic neighbor in scale
                neigh = [m for m in range(m1 - 3, m1 + 4) if m != m1 and (m % 12) in scale_pcs]
                m2 = neigh[0] if neigh else m1
                if tb - ta >= 0.16:
                    _emit("strings_high", ("berlin_violins_a8",), GateNote(round(ta, 4), round(tb - 0.01, 4), m1, _bar_dynamic_vel(ctx, 78, s_a), "sustained"))
                if b1 - tb >= 0.16:
                    _emit("strings_high", ("berlin_violins_a8",), GateNote(round(tb, 4), round(b1 - 0.02, 4), m2, _bar_dynamic_vel(ctx, 82, s_b), "sustained"))

        # --- 6. STRINGS LOW (Celli + Contrabass) ---
        r_sl = roles.get("strings_low", "tacet")
        vc_root = _fold(48 + ctx.root_pc, 38, 55)
        if r_sl == "legato_pedal":
            gn = GateNote(round(b0, 4), round(b1 - 0.02, 4), vc_root, _bar_dynamic_vel(ctx, 72, 0), "sustained")
            _emit("strings_low", ("berlin_celli_a5", "berlin_basses"), gn)
        elif r_sl == "spiccato_drive":
            for sl in (0, 2, 4, 6, 8, 10, 12, 14):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                m = vc_root if (sl % 4 == 0) else _fold(vc_root + 7, 38, 58)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.13), 4), m, _bar_dynamic_vel(ctx, 84, sl), "spiccato")
                _emit("strings_low", ("berlin_strings_spicc", "berlin_basses_spicc"), gn)
        elif r_sl == "rhythmic_unison":
            for sl in (ctx.kick_slots or (0, 8)):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                gn = GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.16), 4), vc_root, _bar_dynamic_vel(ctx, 92, sl), "marcato")
                _emit("strings_low", ("berlin_basses_spicc", "berlin_celli_a5"), gn)

        # --- 7. WOODWINDS & SAX (Flute, Clarinet, Alto/Tenor Sax) ---
        r_ww = roles.get("woodwinds_sax", "tacet")
        ww_triad = _triad_in_range(ctx.chord_pcs, ctx.root_pc, 60, 84, 71)
        if r_ww == "vocal_counter_fill":
            # Flute + Clarinet duet in sixths/thirds answering inside vocal breath!
            b_slots = [sl for sl in ctx.vocal_breath_slots if sl >= 8 and _not_cut(sl)]
            if b_slots:
                ts = _slot_time(b0, b1, b_slots[0])
                if b1 - ts >= 0.22:
                    m_fl = _fold(ww_triad[-1] + 12, 68, 86)
                    m_cl = _fold(ww_triad[0], 58, 74)
                    vel = _bar_dynamic_vel(ctx, 76, b_slots[0])
                    _emit("woodwinds_sax", ("berlin_flute_sust",), GateNote(round(ts, 4), round(b1 - 0.02, 4), m_fl, vel, "sustained"))
                    _emit("woodwinds_sax", ("berlin_clarinet_sust",), GateNote(round(ts, 4), round(b1 - 0.02, 4), m_cl, max(44, vel - 4), "sustained"))
        elif r_ww == "staccato_riff":
            for sl in (3, 6, 11, 14):
                if not _not_cut(sl):
                    continue
                ts = _slot_time(b0, b1, sl)
                vel = _bar_dynamic_vel(ctx, 86, sl)
                for m in ww_triad[:2]:
                    _emit("woodwinds_sax", ("rotary_sax_stacc", "berlin_clarinet_short"), GateNote(round(ts, 4), round(min(b1 - 0.01, ts + 0.14), 4), m, vel, "staccato"))
        elif r_ww == "section_blend":
            vel = _bar_dynamic_vel(ctx, 70, 0)
            for m in ww_triad:
                _emit("woodwinds_sax", ("berlin_woodwinds_sust",), GateNote(round(b0, 4), round(b1 - 0.02, 4), m, vel, "sustained"))
        elif r_ww == "lead_solo":
            src = bar_leads or [GateNote(round(b0, 4), round(b1 - 0.04, 4), _fold(ww_triad[-1], 60, 76), _bar_dynamic_vel(ctx, 92, 0), "marcato")]
            for n in src:
                _emit("woodwinds_sax", ("rotary_sax_marc",), GateNote(n.start_s, n.end_s, _fold(n.midi, 56, 77), n.velocity, "marcato"))

        # --- 8. DRUMS (NMF-decomposed DCI & kit drums gated by arranger_s1 `drums` role!) ---
        r_dr = roles.get("drums", "tacet")
        if r_dr != "tacet":
            is_dci_heavy = r_dr in ("fanfare_hits", "dci_battery_feature", "fill_turnaround")
            v_scale = 1.04 if is_dci_heavy else (0.86 if r_dr == "halftime_pocket" else 0.94)

            def _bar_dr(key: str) -> list[GateNote]:
                return [
                    GateNote(n.start_s, n.end_s, n.midi, max(42, min(124, int(round(n.velocity * v_scale)))), n.articulation)
                    for n in nmf_drum_parts.get(key, [])
                    if b0 - 0.02 <= n.start_s < b1 - 0.02
                ]

            for n in _bar_dr("kick"):
                tracks["dynamo_kick_ens"].append(n)
                fam_notes["drums"].append(n)
                if is_dci_heavy and n.velocity >= 96:
                    tracks["dynamo_gran_cassa"].append(GateNote(n.start_s, round(n.start_s + 0.22, 4), 60, min(120, n.velocity), n.articulation))
                    tracks["gearbox_bassdrums"].append(GateNote(n.start_s, round(n.start_s + 0.20, 4), 60, min(116, n.velocity - 4), n.articulation))

            for idx_s, n in enumerate(_bar_dr("snare")):
                tracks["dynamo_snare_ens"].append(n)
                fam_notes["drums"].append(n)
                if is_dci_heavy or n.articulation == "flam":
                    tracks["dynamo_snare_solo"].append(GateNote(n.start_s, n.end_s, 60 + (idx_s % 2) * 2, min(122, n.velocity), n.articulation))

            for tk, pn in (("high_tom", "dynamo_high_tom"), ("mid_tom", "dynamo_mid_tom"), ("low_tom", "dynamo_low_tom")):
                for n in _bar_dr(tk):
                    tracks[pn].append(n)
                    fam_notes["drums"].append(n)

            for n in _bar_dr("hihat"):
                tracks["dynamo_hihat"].append(n)
                fam_notes["drums"].append(n)

            for idx_c, n in enumerate(_bar_dr("cymbals")):
                tracks["dynamo_piatti1"].append(n)
                fam_notes["drums"].append(n)
                if is_dci_heavy and n.velocity >= 102:
                    tracks["dynamo_crash1"].append(GateNote(n.start_s, round(n.start_s + 0.62, 4), 60 + (idx_c % 2), min(120, n.velocity), n.articulation))

    return MultiArticulationScore(preset_tracks=tracks, family_notes=fam_notes)
