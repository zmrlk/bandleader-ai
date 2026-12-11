"""Self-contained offline demo of Bandleader AI's Ear, VocalScore, and Formal Music Kernel.

Generates a synthetic harmonic melody purely with NumPy (zero external audio,
zero model downloads), transcribes it into a `VocalScore`, verifies a clean
multi-instrument `ScoreIR`, and then demonstrates fail-closed rejection on
a deliberate Berklee Low Interval Limit + vocal collision violation.
"""

from __future__ import annotations

import numpy as np

from bandleader.music_kernel.checker import check_score
from bandleader.music_kernel.schema import ChordContext, ScoreIR, ScoreNote, VocalEvent
from bandleader.vocalist.transcriber import transcribe_audio_array


def _synth_sung_phrase(sr: int = 44100) -> np.ndarray:
    """Synthesize a clean 3-note sung phrase (C4 -> E4 -> G4) with mild harmonics and gaps."""
    segments = [
        (261.63, 0.75),  # C4
        (0.0, 0.15),     # breath / gap
        (329.63, 0.75),  # E4
        (0.0, 0.15),     # breath / gap
        (392.00, 0.90),  # G4
    ]
    parts: list[np.ndarray] = []
    for freq_hz, dur_s in segments:
        n = int(round(sr * dur_s))
        t = np.arange(n, dtype=np.float64) / sr
        if freq_hz <= 0.0:
            parts.append(np.zeros(n, dtype=np.float32))
            continue
        env = np.minimum(1.0, np.minimum(t / 0.03, (dur_s - t) / 0.04))
        env = np.clip(env, 0.0, 1.0)
        wave = (
            0.55 * np.sin(2.0 * np.pi * freq_hz * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
        )
        parts.append((0.6 * env * wave).astype(np.float32))
    return np.concatenate(parts)


def main() -> None:
    sr = 44100
    audio = _synth_sung_phrase(sr)

    # 1. Vocal Ear: pure NumPy/SciPy Viterbi YIN F0 + syllable alignment
    vocal_score = transcribe_audio_array(
        audio,
        sr,
        language="en",
        lyrics="hel-lo world",
        source_name="synthetic_demo",
    )
    voiced_tokens = [tok for tok in vocal_score.tokens if tok.kind == "syllable" and tok.midi_note is not None]
    print(f"[Ear -> VocalScore] Extracted {len(voiced_tokens)} voiced syllables:")
    for tok in voiced_tokens:
        print(
            f"  {tok.text:8s} | {tok.start_s:.2f}s–{tok.end_s:.2f}s "
            f"| MIDI {tok.midi_note} ({tok.cents_offset:+.1f} cents) | mode={tok.mode}"
        )

    # 2. Formal Music Kernel: valid joint ensemble (C major chord, C2 bass, E4/G4 piano, C4 vocal)
    chords = [
        ChordContext(
            start_s=0.0,
            end_s=3.0,
            bar=1,
            beat=1.0,
            symbol="Cmaj7",
            root_pc=0,
            chord_pcs=(0, 4, 7, 11),
            tension_pcs=(2, 9),
            is_dominant=False,
        )
    ]
    vocals = [VocalEvent(start_s=0.0, end_s=0.75, bar=1, beat=1.0, midi_pitch=60, confidence=1.0)]

    clean_score = ScoreIR(
        track_id="synthetic_clean",
        profile="vocal_support",
        duration_s=3.0,
        chords=chords,
        vocals=vocals,
        notes=[
            ScoreNote("bass_1", "bass", 0.0, 2.5, 1, 1.0, midi_pitch=48, velocity=82, role="bass_root"),
            ScoreNote("keys_rh", "keys", 0.0, 2.5, 1, 1.0, midi_pitch=64, velocity=70, role="chord_tone"),
            ScoreNote("keys_rh", "keys", 0.0, 2.5, 1, 1.0, midi_pitch=67, velocity=70, role="chord_tone"),
        ],
    )
    clean_result = check_score(clean_score)
    print(
        f"\n[Formal Kernel — Clean Score] passed={clean_result.passed} "
        f"| rules={clean_result.rules_version} | witnesses={len(clean_result.witnesses)}"
    )
    assert clean_result.passed, f"Expected clean score to pass, got {clean_result.witnesses}"

    # 3. Formal Music Kernel: deliberate violation (low-register mud + unlicensed vocal minor-2nd clash)
    broken_score = ScoreIR(
        track_id="synthetic_broken",
        profile="vocal_support",
        duration_s=3.0,
        chords=chords,
        vocals=vocals,
        notes=[
            ScoreNote("bass_1", "bass", 0.0, 1.0, 1, 1.0, midi_pitch=36, velocity=85, role="bass_root"),
            ScoreNote("keys_lh", "keys", 0.0, 1.0, 1, 1.0, midi_pitch=40, velocity=78, role="chord_tone"),
            ScoreNote("keys_rh", "keys", 0.0, 1.0, 1, 1.0, midi_pitch=59, velocity=75, role="chord_tone"),
        ],
    )
    broken_result = check_score(broken_score)
    print(f"[Formal Kernel — Broken Score] passed={broken_result.passed} | witnesses={len(broken_result.witnesses)}")
    for w in broken_result.witnesses:
        print(f"  - {w.rule_id} ({w.rule_class}): {w.detail}")
    assert not broken_result.passed, "Expected broken score to be rejected fail-closed"
    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
