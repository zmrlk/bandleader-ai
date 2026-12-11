"""Command-line entry point for Vocalist Step 0 (speech melody transcription and modulation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf

from ..tempo_map import TempoMap, TempoPoint
from .modulator import (
    SCALES,
    apply_melody_to_score,
    modulate_audio_to_score,
    quantize_score_to_scale,
    render_melody_guide,
    write_stereo_flac,
)
from .schema import assert_license_clean, note_name_to_midi
from .transcriber import transcribe_audio_file


def main(argv: list[str] | None = None) -> int:
    assert_license_clean()
    parser = argparse.ArgumentParser(
        description="Transcribe speech/vocal audio into VocalScore notes and optionally modulate pitch."
    )
    parser.add_argument("--input", required=True, help="Path to input WAV/FLAC/AIFF vocal recording.")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON, MIDI, and FLAC files.")
    parser.add_argument("--language", default="pl", choices=("pl", "en"), help="Lyrics language.")
    parser.add_argument("--lyrics", default="", help="Optional lyrics text aligned to detected syllables.")
    parser.add_argument("--bpm", type=float, default=100.0, help="Reference TempoMap BPM.")
    parser.add_argument("--scale", choices=sorted(SCALES.keys()), default=None, help="Quantize to scale.")
    parser.add_argument("--root", default="C4", help="Scale root note (e.g. C4, A3).")
    parser.add_argument(
        "--melody",
        default="",
        help="Comma-separated target melody notes (e.g. C4,D4,E4,G4,E4,D4,C4).",
    )
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmap = TempoMap([TempoPoint(beat=0.0, bpm=args.bpm, mode="a_tempo")])
    score = transcribe_audio_file(
        in_path,
        language=args.language,
        lyrics=args.lyrics or None,
        tempo_map=tmap,
    )

    score_json_path = out_dir / "vocal_score_original.json"
    score_json_path.write_text(json.dumps(score.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    score.to_midi_file(out_dir / "vocal_score_original.mid")
    write_stereo_flac(out_dir / "melody_guide_original.flac", render_melody_guide(score))

    audio, sr = sf.read(str(in_path), dtype="float32")
    target_score = None
    if args.melody.strip():
        notes = [tok.strip() for tok in args.melody.split(",") if tok.strip()]
        target_score = apply_melody_to_score(score, notes)
    elif args.scale:
        target_score = quantize_score_to_scale(
            score,
            root_midi=note_name_to_midi(args.root),
            scale_name=args.scale,
            strength=1.0,
        )

    if target_score is not None:
        (out_dir / "vocal_score_modulated.json").write_text(
            json.dumps(target_score.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        target_score.to_midi_file(out_dir / "vocal_score_modulated.mid")
        write_stereo_flac(out_dir / "melody_guide_modulated.flac", render_melody_guide(target_score))
        shifted = modulate_audio_to_score(audio, int(sr), score, target_score)
        write_stereo_flac(out_dir / "vocal_modulated.flac", shifted)

    print(score.to_notation_text())
    if target_score is not None:
        print(target_score.to_notation_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
