"""Elastyczna mapa tempa (TempoMap): rubato, ritardando, accelerando, fermaty i konwersja z analizy audio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .schema import DirectedLeadSheet, TempoPointSpec, ValidationError

VALID_TEMPO_MODES = frozenset({"a_tempo", "rubato_free", "ritardando", "accelerando", "fermata_hold"})


@dataclass(frozen=True)
class TempoPoint:
    beat: float
    bpm: float
    mode: str = "a_tempo"
    hold_sec: float = 0.0


class TempoMap:
    """Ciągła krzywa tempa b -> BPM(b) z całką czasu fizycznego i eksportem do MIDI Tempo Track."""

    def __init__(self, points: list[TempoPoint] | tuple[TempoPoint, ...]) -> None:
        if not points:
            raise ValidationError("TempoMap wymaga co najmniej jednego punktu tempa.")
        ordered = sorted(points, key=lambda p: p.beat)
        if ordered[0].beat > 1e-6:
            ordered.insert(0, TempoPoint(beat=0.0, bpm=ordered[0].bpm, mode=ordered[0].mode))
        deduped: list[TempoPoint] = []
        for p in ordered:
            if p.bpm < 20.0 or p.bpm > 240.0:
                raise ValidationError(f"TempoMap: BPM {p.bpm} poza zakresem [20, 240]")
            if p.hold_sec < 0.0 or p.hold_sec > 10.0:
                raise ValidationError(f"TempoMap: hold_sec {p.hold_sec} poza zakresem [0, 10]")
            if p.mode not in VALID_TEMPO_MODES:
                raise ValidationError(f"TempoMap: niedozwolony mode {p.mode!r}")
            if deduped and abs(deduped[-1].beat - p.beat) < 1e-6:
                deduped[-1] = p
            else:
                deduped.append(p)
        self.points: tuple[TempoPoint, ...] = tuple(deduped)

    def bpm_at(self, beat: float) -> float:
        """Zwraca chwilowe tempo (BPM) w danym punkcie muzycznym (interpolacja liniowa)."""
        if beat <= self.points[0].beat:
            return self.points[0].bpm
        if beat >= self.points[-1].beat:
            return self.points[-1].bpm
        for i in range(len(self.points) - 1):
            p0, p1 = self.points[i], self.points[i + 1]
            if p0.beat <= beat <= p1.beat:
                span = p1.beat - p0.beat
                if span <= 1e-9:
                    return p1.bpm
                alpha = (beat - p0.beat) / span
                return p0.bpm + alpha * (p1.bpm - p0.bpm)
        return self.points[-1].bpm

    def beat_to_seconds(self, target_beat: float) -> float:
        """Całka czasu fizycznego t(b) = ∫ 60 / BPM(u) du + fizyczne pauzy fermat."""
        if target_beat <= 0.0:
            return 0.0
        total_sec = 0.0
        step = 0.125
        cur = 0.0
        # Najpierw dodaj fizyczne pauzy fermat przypadające przed target_beat
        for p in self.points:
            if p.hold_sec > 0.0 and p.beat < target_beat - 1e-6:
                total_sec += p.hold_sec
        while cur < target_beat - 1e-9:
            nxt = min(target_beat, cur + step)
            mid_bpm = self.bpm_at(0.5 * (cur + nxt))
            total_sec += (nxt - cur) * (60.0 / mid_bpm)
            cur = nxt
        return total_sec

    def to_midi_tempo_events(
        self,
        total_beats: float,
        ppq: int = 480,
        step_beats: float = 0.5,
    ) -> list[tuple[int, float]]:
        """Generuje gęstą listę (tick, bpm) dla ścieżki 0 SMF MIDI.

        Fermaty (hold_sec > 0) są kodowane dokładnie na krótkim oknie 0.25 beatu
        tuż po punkcie fermaty jako chwilowe spowolnienie tempa dające precyzyjnie
        hold_sec dodatkowych sekund wybrzmiewania.
        """
        events: list[tuple[int, float]] = []
        fermatas = {round(p.beat, 4): p.hold_sec for p in self.points if p.hold_sec > 0.0}

        cur = 0.0
        last_bpm: float | None = None
        while cur < total_beats:
            cur_r = round(cur, 4)
            bpm = round(self.bpm_at(cur), 2)
            tick = int(round(cur * ppq))

            # Sprawdź czy na tym punkcie lub w przedziale [cur, cur+step) jest fermata
            matching_fermata = None
            for fb, hold in fermatas.items():
                if cur - 1e-6 <= fb < cur + step_beats - 1e-6:
                    matching_fermata = (fb, hold)
                    break

            if matching_fermata is not None:
                fb, hold_sec = matching_fermata
                if fb > cur + 1e-6 and (last_bpm is None or abs(bpm - last_bpm) >= 0.25):
                    events.append((tick, bpm))
                    last_bpm = bpm
                # Rozkładamy fizyczną pauzę hold_sec na 0.25 beatu
                fermata_span = min(0.25, max(0.05, total_beats - fb))
                normal_sec = fermata_span * (60.0 / max(20.0, self.bpm_at(fb)))
                eff_bpm = max(8.0, round(60.0 * fermata_span / (normal_sec + hold_sec), 2))
                events.append((int(round(fb * ppq)), eff_bpm))
                after_beat = fb + fermata_span
                if after_beat < total_beats:
                    after_bpm = round(self.bpm_at(after_beat), 2)
                    events.append((int(round(after_beat * ppq)), after_bpm))
                    last_bpm = after_bpm
                cur = after_beat
                continue

            if last_bpm is None or abs(bpm - last_bpm) >= 0.25:
                events.append((tick, bpm))
                last_bpm = bpm
            cur += step_beats

        if not events:
            events.append((0, self.points[0].bpm))
        return events

    def summary_stats(self, total_beats: float) -> dict[str, Any]:
        """Zwraca mierzalne statystyki krzywej tempa (dowód, że nie jest płaska)."""
        samples = [self.bpm_at(b * 0.5) for b in range(max(1, int(total_beats * 2)))]
        return {
            "min_bpm": round(min(samples), 1),
            "max_bpm": round(max(samples), 1),
            "span_bpm": round(max(samples) - min(samples), 1),
            "total_duration_sec": round(self.beat_to_seconds(total_beats), 2),
            "fermata_count": sum(1 for p in self.points if p.hold_sec > 0.0),
            "rubato_points": sum(1 for p in self.points if p.mode in ("rubato_free", "ritardando", "accelerando")),
        }

    def scaled(self, factor: float) -> TempoMap:
        """Skaluje całą krzywą proporcjonalnie przy zmianie base_bpm, zachowując kształt rubato."""
        pts = [
            TempoPoint(
                beat=p.beat,
                bpm=max(20.0, min(240.0, round(p.bpm * factor, 2))),
                mode=p.mode,
                hold_sec=p.hold_sec,
            )
            for p in self.points
        ]
        return TempoMap(pts)

    @classmethod
    def from_spec(cls, specs: tuple[TempoPointSpec, ...]) -> TempoMap:
        return cls([
            TempoPoint(beat=s.beat, bpm=s.bpm, mode=s.mode, hold_sec=s.hold_sec)
            for s in specs
        ])

    @classmethod
    def from_measured_segments(
        cls,
        segments: list[dict[str, Any]],
        total_beats: float,
        default_bpm: float,
    ) -> TempoMap:
        """Buduje TempoMap na podstawie segmentów zmierzonych przez analizator audio.

        Każdy segment zawiera: start_sec, end_sec, bpm (lub None dla rubato_free),
        mode ('a_tempo' | 'rubato_free' | 'fermata_hold'), hold_sec (opcjonalnie).
        """
        if not segments:
            return cls([TempoPoint(beat=0.0, bpm=default_bpm, mode="a_tempo")])

        pts: list[TempoPoint] = []
        cur_beat = 0.0
        for seg in segments:
            dur_sec = max(0.05, float(seg["end_sec"]) - float(seg["start_sec"]))
            mode = str(seg.get("mode", "a_tempo"))
            seg_bpm = float(seg["bpm"]) if seg.get("bpm") is not None else max(38.0, default_bpm * 0.72)
            seg_bpm = max(24.0, min(220.0, seg_bpm))
            hold = float(seg.get("hold_sec", 0.0))

            pts.append(TempoPoint(beat=round(cur_beat, 3), bpm=round(seg_bpm, 2), mode=mode, hold_sec=hold))
            est_beats = dur_sec * (seg_bpm / 60.0)
            cur_beat += est_beats
            if cur_beat >= total_beats:
                break

        return cls(pts)


def build_tempo_map_for_sheet(sheet: DirectedLeadSheet, target_bpm: float) -> TempoMap:
    """Buduje aktywną mapę tempa dla utworu.

    1) Jeśli Lead Sheet ma jawną `tempo_map` (np. zmierzoną z nagrania albo wpisaną przez aranżera),
       używa jej i skaluje proporcjonalnie jeśli zmieniono `target_bpm`.
    2) W przeciwnym razie ożywia `window_mode` każdego taktu (`following_rubato`, `fermata_hold`,
       `leading`), żeby żadne pole w schemacie nie było martwe!
    """
    if sheet.tempo_map:
        base_map = TempoMap.from_spec(sheet.tempo_map)
        ratio = target_bpm / max(20.0, sheet.base_bpm)
        return base_map.scaled(ratio) if abs(ratio - 1.0) > 1e-3 else base_map

    bpb = float(sheet.beats_per_bar)
    pts: list[TempoPoint] = []

    for idx, bar in enumerate(sheet.bars):
        b0 = idx * bpb
        prev_mode = sheet.bars[idx - 1].window_mode if idx > 0 else None
        next_mode = sheet.bars[idx + 1].window_mode if idx + 1 < sheet.total_bars else None

        if bar.window_mode == "following_rubato":
            # Prawdziwy, swobodny łuk rubato (bez metronomu):
            # szerokie otwarcie -> lekkie pchnięcie w środku -> zwolnienie na końcu frazy
            is_last_rubato = next_mode != "following_rubato"
            pts.append(TempoPoint(beat=b0, bpm=round(target_bpm * 0.70, 2), mode="rubato_free"))
            pts.append(TempoPoint(beat=b0 + bpb * 0.45, bpm=round(target_bpm * 0.88, 2), mode="accelerando"))
            if is_last_rubato and next_mode is not None:
                # Wyraźne ritardando + oddech (caesura) tuż przed wejściem "a tempo"
                pts.append(TempoPoint(beat=b0 + bpb * 0.80, bpm=round(target_bpm * 0.56, 2), mode="ritardando"))
                pts.append(TempoPoint(beat=b0 + bpb - 0.25, bpm=round(target_bpm * 0.52, 2), mode="fermata_hold", hold_sec=0.85))
            else:
                pts.append(TempoPoint(beat=b0 + bpb * 0.85, bpm=round(target_bpm * 0.66, 2), mode="ritardando"))

        elif bar.window_mode == "fermata_hold":
            pts.append(TempoPoint(beat=b0, bpm=round(target_bpm * 0.92, 2), mode="ritardando"))
            pts.append(TempoPoint(beat=b0 + bpb * 0.60, bpm=round(target_bpm * 0.64, 2), mode="ritardando"))
            pts.append(TempoPoint(beat=b0 + bpb - 0.25, bpm=round(target_bpm * 0.55, 2), mode="fermata_hold", hold_sec=1.35))

        else:
            # Tryb 'leading' (a tempo): nadal żywe oddychanie fraz (±3.5%),
            # a jeśli poprzedni takt był rubato/fermatą — czysty powrót do target_bpm!
            phrase_phase = (idx % 4) / 4.0
            breath = 1.0 + 0.032 * math.sin(phrase_phase * math.pi)
            sec_lower = bar.section.lower()
            if "most" in sec_lower or "solo" in sec_lower or "refren" in sec_lower:
                breath += 0.03  # naturalne pchnięcie emocjonalne o ~3%
            elif "outro" in sec_lower:
                # Outro naturalnie zwalnia jak u żywego zespołu
                outro_pos = idx - next((i for i, b in enumerate(sheet.bars) if "outro" in b.section.lower()), idx)
                breath = max(0.62, 0.94 - 0.09 * outro_pos)
            if prev_mode in ("following_rubato", "fermata_hold"):
                pts.append(TempoPoint(beat=b0, bpm=round(target_bpm, 2), mode="a_tempo"))
            else:
                pts.append(TempoPoint(beat=b0, bpm=round(target_bpm * breath, 2), mode="a_tempo"))

    return TempoMap(pts)
