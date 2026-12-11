"""Recording protocol, dry-take quality auditor, and reference guide generator for Test B.

Produces a 3-5 minute Polish singing script tuned to a singer's measured tessitura,
renders clean headphone guide tracks (click + reference pitch cues) without external
dependencies, and audits recorded takes fail-closed for clipping, noise, and level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .modulator import _to_stereo_44k, write_stereo_flac
from .schema import VocalValidationError, assert_license_clean, midi_to_hz, midi_to_note_name


@dataclass(frozen=True)
class RecordingPrompt:
    """Single prompt item in a dry vocal recording session."""

    prompt_id: str
    section: str
    split: str
    lyrics: str
    notes: tuple[str, ...]
    bpm: float
    instruction: str


@dataclass(frozen=True)
class RecordingAuditResult:
    """Objective quality check for a dry singing take before training."""

    passed: bool
    duration_s: float
    sample_rate: int
    peak_linear: float
    rms_db: float
    noise_floor_db: float
    snr_db: float
    clipped_samples: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "duration_s": round(self.duration_s, 2),
            "sample_rate": self.sample_rate,
            "peak_linear": round(self.peak_linear, 4),
            "rms_db": round(self.rms_db, 1),
            "noise_floor_db": round(self.noise_floor_db, 1),
            "snr_db": round(self.snr_db, 1),
            "clipped_samples": self.clipped_samples,
            "issues": list(self.issues),
        }


def build_polish_test_b_prompts(base_midi: int = 48) -> tuple[RecordingPrompt, ...]:
    """Generate a compact 3-5 min Polish singing script anchored at base_midi (default C3=48)."""
    if base_midi < 36 or base_midi > 72:
        raise VocalValidationError(f"base_midi {base_midi} outside practical anchor range [36, 72].")

    def n(offset: int) -> str:
        return midi_to_note_name(base_midi + offset)

    return (
        RecordingPrompt(
            prompt_id="01_samogloski_a_e_i_o",
            section="Vowels",
            split="train",
            lyrics="aaa eee iii ooo",
            notes=(n(0), n(4), n(7), n(12)),
            bpm=80.0,
            instruction="Hold each vowel steadily for 2 beats (~1.5 s) with calm natural vibrato.",
        ),
        RecordingPrompt(
            prompt_id="02_samogloski_u_y_a_e_nosowe",
            section="Vowels",
            split="train",
            lyrics="uuu yyy ąąą ęęę",
            notes=(n(12), n(9), n(7), n(4)),
            bpm=80.0,
            instruction="Keep nasal vowels (ą, ę) open and sustained for 2 beats each.",
        ),
        RecordingPrompt(
            prompt_id="03_spolgloski_szumy",
            section="Consonants",
            split="train",
            lyrics="sza cza rza dża śa ća ńa ła ra",
            notes=(n(4), n(5), n(7), n(9), n(7), n(5), n(4), n(2), n(0)),
            bpm=92.0,
            instruction="Crisp consonant onsets right before the beat; sustain each 'a' evenly.",
        ),
        RecordingPrompt(
            prompt_id="04_fraza_treningowa_1",
            section="Phrases",
            split="train",
            lyrics="Było kiedyś w starym mieście, wieczór cichy na Kazimierzu.",
            notes=(n(4), n(5), n(7), n(9), n(7), n(5), n(4), n(2), n(4), n(7), n(9), n(7), n(5), n(4), n(2), n(0)),
            bpm=92.0,
            instruction="Sing legato, take one audible breath at the comma.",
        ),
        RecordingPrompt(
            prompt_id="05_fraza_treningowa_2",
            section="Phrases",
            split="train",
            lyrics="Nie uciekaj miła jeszcze, zaśpiewaj ze mną jeden raz.",
            notes=(n(7), n(9), n(10), n(9), n(7), n(5), n(4), n(5), n(7), n(9), n(12), n(10), n(9), n(7), n(4), n(0)),
            bpm=92.0,
            instruction="Full chest voice on the high note; clear Polish 'ć', 'ł', 'ś', 'ą'.",
        ),
        RecordingPrompt(
            prompt_id="06_fraza_treningowa_3",
            section="Phrases",
            split="train",
            lyrics="Ciepły wiatr nad rzeką niesie prostą melodię z dawnych lat.",
            notes=(n(0), n(2), n(4), n(7), n(9), n(7), n(5), n(4), n(2), n(4), n(5), n(7), n(5), n(4), n(2), n(0)),
            bpm=92.0,
            instruction="Relaxed storytelling delivery, steady pitch on long syllables.",
        ),
        RecordingPrompt(
            prompt_id="07_fraza_holdout_test",
            section="HoldOut",
            split="holdout",
            lyrics="Złote światła nad ulicą cicho gasną przed świtem.",
            notes=(n(4), n(7), n(9), n(7), n(5), n(4), n(2), n(4), n(7), n(5), n(4), n(2), n(0), n(0)),
            bpm=92.0,
            instruction="HOLD-OUT ONLY (never used in training) — blind A/B evaluation reference.",
        ),
    )


def render_guide_click_and_pitch(
    prompt: RecordingPrompt,
    *,
    beats_per_note: float = 2.0,
    count_in_beats: int = 4,
    sr: int = 44100,
) -> np.ndarray:
    """Render a soft headphone guide (count-in click + reference sine notes) at 44.1 kHz stereo."""
    assert_license_clean()
    from .schema import note_name_to_midi

    sec_per_beat = 60.0 / prompt.bpm
    total_beats = count_in_beats + len(prompt.notes) * beats_per_note
    total_samples = int(round(total_beats * sec_per_beat * sr))
    mono = np.zeros(total_samples, dtype=np.float64)

    # Soft woodblock-like click ticks on every beat.
    click_len = int(round(0.015 * sr))
    t_click = np.arange(click_len, dtype=np.float64) / float(sr)
    for beat_idx in range(int(math.ceil(total_beats))):
        pos = int(round(beat_idx * sec_per_beat * sr))
        if pos + click_len > total_samples:
            break
        freq = 1200.0 if (beat_idx % 4 == 0) else 850.0
        click = 0.16 * np.sin(2.0 * math.pi * freq * t_click) * np.exp(-t_click * 260.0)
        mono[pos : pos + click_len] += click

    # Gentle pure reference pitches after count-in so the singer locks into exact tuning.
    note_dur_s = beats_per_note * sec_per_beat
    note_samples = int(round(note_dur_s * sr))
    t_note = np.arange(note_samples, dtype=np.float64) / float(sr)
    env = np.ones(note_samples, dtype=np.float64)
    fade = min(int(0.025 * sr), note_samples // 4)
    if fade > 1:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)

    for idx, note_name in enumerate(prompt.notes):
        hz = midi_to_hz(float(note_name_to_midi(note_name)))
        pos = int(round((count_in_beats + idx * beats_per_note) * sec_per_beat * sr))
        end = min(total_samples, pos + note_samples)
        seg_len = end - pos
        if seg_len <= 0:
            continue
        tone = 0.12 * (0.8 * np.sin(2.0 * math.pi * hz * t_note[:seg_len]) + 0.2 * np.sin(4.0 * math.pi * hz * t_note[:seg_len]))
        mono[pos:end] += tone * env[:seg_len]

    return _to_stereo_44k(mono, sr, out_sr=sr)


def export_recording_kit(out_dir: str | Path, *, base_midi: int = 48) -> tuple[Path, list[Path]]:
    """Write the Markdown Polish recording script and headphone guide FLACs into out_dir."""
    root = Path(out_dir)
    guides_dir = root / "guides"
    guides_dir.mkdir(parents=True, exist_ok=True)
    prompts = build_polish_test_b_prompts(base_midi=base_midi)

    lines = [
        "# Skrypt nagraniowy Test B (3–5 min suchego polskiego śpiewu)",
        "",
        f"- **Zakres bazowy:** `{midi_to_note_name(base_midi)} – {midi_to_note_name(base_midi + 12)}` (dostosowany do Twojej tessitury).",
        "- **Warunki nagrania:** zamknięte słuchawki (bez Bluetooth), cichy pokój (blisko szafy/zasłony = mniej pogłosu), 44.1 kHz lub 48 kHz WAV/FLAC, bez efektów/pogłosu.",
        "- **Zasada:** nagraj każdy punkt jako osobny plik `takes/<prompt_id>.wav` (albo jeden ciągły plik — potniemy go automatycznie).",
        "",
        "| ID | Podział | BPM | Nuty prowadzące | Tekst do zaśpiewania | Wskazówka |",
        "| :--- | :--- | ---: | :--- | :--- | :--- |",
    ]
    guide_paths: list[Path] = []
    for p in prompts:
        notes_str = " ".join(p.notes)
        lines.append(f"| `{p.prompt_id}` | {p.split} | {int(p.bpm)} | `{notes_str}` | {p.lyrics} | {p.instruction} |")
        beats_per_note = 2.0 if p.section == "Vowels" else 1.0
        guide_wav = render_guide_click_and_pitch(p, beats_per_note=beats_per_note)
        guide_paths.append(write_stereo_flac(guides_dir / f"{p.prompt_id}_guide.flac", guide_wav, sr=44100))

    script_path = root / "skrypt_nagraniowy_pl.md"
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script_path, guide_paths


def audit_recording(path: str | Path) -> RecordingAuditResult:
    """Audit a vocal recording fail-closed for sample rate, clipping, loudness, and SNR."""
    assert_license_clean()
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Recording file not found: {audio_path}")

    audio, sr = sf.read(str(audio_path), dtype="float32")
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float64)
    duration_s = float(mono.size) / float(sr) if sr > 0 else 0.0

    issues: list[str] = []
    if sr < 44100:
        issues.append(f"sample_rate {sr} < 44100 Hz")
    if duration_s < 1.5:
        issues.append(f"duration {duration_s:.2f}s < 1.5s")

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    clipped = int(np.sum(np.abs(mono) >= 0.995))
    if clipped > 5:
        issues.append(f"clipping detected ({clipped} samples >= 0.995)")

    # Frame RMS distribution (50 ms frames) separates singing level from room noise floor.
    win = max(64, int(round(0.050 * sr)))
    n_fr = max(1, mono.size // win)
    frame_rms = np.array(
        [math.sqrt(float(np.mean(mono[i * win : (i + 1) * win] ** 2)) + 1e-12) for i in range(n_fr)],
        dtype=np.float64,
    )
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    active_rms_db = float(np.percentile(frame_db, 85))
    noise_floor_db = float(np.percentile(frame_db, 10))
    snr_db = active_rms_db - noise_floor_db

    if active_rms_db < -34.0:
        issues.append(f"vocal level too quiet ({active_rms_db:.1f} dB < -34 dB)")
    if noise_floor_db > -36.0 and snr_db < 18.0:
        issues.append(f"room noise or reverb floor too high (floor={noise_floor_db:.1f} dB, SNR={snr_db:.1f} dB)")

    return RecordingAuditResult(
        passed=(len(issues) == 0),
        duration_s=duration_s,
        sample_rate=int(sr),
        peak_linear=peak,
        rms_db=active_rms_db,
        noise_floor_db=noise_floor_db,
        snr_db=snr_db,
        clipped_samples=clipped,
        issues=tuple(issues),
    )
