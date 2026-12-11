"""End-to-end Test B CLI: audit dry takes, train VocalAcousticNet on MPS, and sing hold-out lyrics.

Trains strictly on 'train'-split recordings (with 80 Hz rumble removal) and synthesizes
an unseen hold-out Polish phrase from pure text + MIDI notes through BigVGAN-v2 (MIT)
or Chiaki-Vocoder (Apache-2.0) into 44.1 kHz stereo FLAC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import soundfile as sf

from ..tempo_map import TempoMap, TempoPoint
from .acoustic_model import (
    DEFAULT_TRAINING_MEL_CONFIG,
    AcousticModelConfig,
    TrainingSample,
    highpass_vocal_audio,
    save_acoustic_checkpoint,
    synthesize_score_to_mel,
    train_acoustic_model,
)
from .bigvgan_vocoder import BIGVGAN_MEL_CONFIG, BigVGANVocoder
from .chiaki_vocoder import ChiakiMelConfig, ChiakiVocoder
from .modulator import write_stereo_flac
from .phonetics import syllabify_text
from .recording_session import RecordingPrompt, audit_recording, build_polish_test_b_prompts
from .schema import VocalScore, VocalToken, VocalValidationError, assert_license_clean, note_name_to_midi
from .transcriber import transcribe_audio_array

SUPPORTED_AUDIO_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac", ".aiff", ".aif"})


def build_score_from_prompt(prompt: RecordingPrompt, *, beats_per_syllable: float = 1.0) -> VocalScore:
    """Build a pure symbolic VocalScore (no input audio) from a RecordingPrompt's lyrics and notes."""
    syllables = syllabify_text(prompt.lyrics, language="pl")
    if not syllables:
        raise VocalValidationError(f"Prompt {prompt.prompt_id!r} produced zero syllables.")
    tmap = TempoMap([TempoPoint(beat=0.0, bpm=prompt.bpm, mode="a_tempo")])
    sec_per_beat = 60.0 / prompt.bpm

    tokens: list[VocalToken] = []
    cur_beat = 0.0
    for idx, syl in enumerate(syllables):
        note_name = prompt.notes[idx % len(prompt.notes)]
        midi = note_name_to_midi(note_name)
        start_s = cur_beat * sec_per_beat
        end_s = (cur_beat + beats_per_syllable) * sec_per_beat
        tokens.append(
            VocalToken(
                kind="syllable",
                text=syl.text,
                start_s=start_s,
                end_s=end_s,
                start_beat=cur_beat,
                duration_beats=beats_per_syllable,
                phonemes=syl.phonemes,
                onset_consonants=syl.onset_consonants,
                vowel_nucleus=syl.vowel_nucleus,
                coda_consonants=syl.coda_consonants,
                midi_note=midi,
                cents_offset=0.0,
                energy_db=-16.0,
                breathiness=0.1,
                mode="singing",
            )
        )
        cur_beat += beats_per_syllable

    total_s = cur_beat * sec_per_beat
    score = VocalScore(
        language="pl",
        sample_rate=44100,
        duration_s=total_s,
        tokens=tuple(tokens),
        contour=(),
        tempo_points=tmap.points,
        source_name=f"symbolic:{prompt.prompt_id}",
    )
    score.validate()
    return score


def run_test_b_training(
    takes_dir: str | Path,
    out_dir: str | Path,
    *,
    vocoder_kind: str = "bigvgan",
    steps: int = 300,
    lr: float = 2e-3,
    base_midi: int = 48,
    highpass_hz: float = 80.0,
    allow_audit_warnings: bool = False,
    model_config: AcousticModelConfig | None = None,
) -> dict[str, Any]:
    """Audit takes, train VocalAcousticNet on train takes, and render unseen hold-out phrase."""
    assert_license_clean()
    if vocoder_kind not in ("bigvgan", "chiaki"):
        raise VocalValidationError(f"Unsupported vocoder_kind {vocoder_kind!r}; expected 'bigvgan' or 'chiaki'.")

    t_dir = Path(takes_dir)
    if not t_dir.is_dir():
        raise FileNotFoundError(f"Takes directory not found: {t_dir}")
    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)

    prompts = build_polish_test_b_prompts(base_midi=base_midi)
    prompt_by_id = {p.prompt_id: p for p in prompts}
    holdout_prompt = next(p for p in prompts if p.split == "holdout")

    mel_cfg = BIGVGAN_MEL_CONFIG if vocoder_kind == "bigvgan" else ChiakiMelConfig()
    audio_files = sorted(
        p for p in t_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES
    )
    if not audio_files:
        raise VocalValidationError(f"No audio files ({', '.join(sorted(SUPPORTED_AUDIO_SUFFIXES))}) found in {t_dir}.")

    audits: list[dict[str, Any]] = []
    train_samples: list[TrainingSample] = []

    for audio_path in audio_files:
        audit = audit_recording(audio_path)
        prompt = prompt_by_id.get(audio_path.stem)
        split = prompt.split if prompt is not None else "train"
        audits.append({"file": audio_path.name, "split": split, **audit.to_dict()})

        if split == "holdout":
            continue
        if not audit.passed and not allow_audit_warnings:
            continue

        audio, sr = sf.read(str(audio_path), dtype="float32")
        clean_audio = highpass_vocal_audio(audio, int(sr), cutoff_hz=highpass_hz) if highpass_hz > 0.0 else audio

        lyrics = prompt.lyrics if prompt is not None else None
        if lyrics is None:
            txt_sidecar = audio_path.with_suffix(".txt")
            if txt_sidecar.is_file():
                lyrics = txt_sidecar.read_text(encoding="utf-8").strip() or None

        tmap = TempoMap([TempoPoint(beat=0.0, bpm=prompt.bpm if prompt else 92.0, mode="a_tempo")])
        score = transcribe_audio_array(
            clean_audio,
            int(sr),
            language="pl",
            lyrics=lyrics,
            tempo_map=tmap,
            source_name=audio_path.name,
        )
        train_samples.append(
            TrainingSample.from_audio_and_score(
                clean_audio,
                int(sr),
                score,
                mel_cfg=mel_cfg,
                highpass_hz=0.0,
            )
        )

    if not train_samples:
        raise VocalValidationError(
            f"0 of {len(audio_files)} takes qualified for training (audit rejected or only hold-out files present)."
        )

    model, losses, device = train_acoustic_model(
        train_samples,
        config=model_config,
        steps=steps,
        lr=lr,
        prefer_mps=True,
    )
    ckpt_path = save_acoustic_checkpoint(model, o_dir / "vocal_acoustic.pt", mel_cfg=mel_cfg)

    holdout_score = build_score_from_prompt(holdout_prompt)
    pred_mel, f0_hz = synthesize_score_to_mel(model, holdout_score, mel_cfg=mel_cfg)

    if vocoder_kind == "bigvgan":
        voc = BigVGANVocoder(prefer_mps=True)
        rendered = voc.synthesize(pred_mel)
    else:
        voc = ChiakiVocoder()
        rendered = voc.synthesize(pred_mel, f0_hz)

    holdout_flac = write_stereo_flac(o_dir / f"holdout_singing_{vocoder_kind}.flac", rendered, sr=44100)
    holdout_mid = holdout_score.to_midi_file(o_dir / "holdout_score.mid")

    report = {
        "vocoder": vocoder_kind,
        "device": device,
        "takes_total": len(audio_files),
        "takes_trained": len(train_samples),
        "highpass_hz": highpass_hz,
        "steps": steps,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "checkpoint": str(ckpt_path),
        "holdout_flac": str(holdout_flac),
        "holdout_mid": str(holdout_mid),
        "holdout_notation": holdout_score.to_notation_text(),
        "audits": audits,
    }
    (o_dir / "test_b_train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train VocalAcousticNet on dry Polish takes and sing the unseen hold-out phrase."
    )
    parser.add_argument("--takes-dir", required=True, help="Directory with recorded WAV/FLAC takes.")
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoint, report, and FLAC.")
    parser.add_argument("--vocoder", default="bigvgan", choices=("bigvgan", "chiaki"), help="Target 44.1 kHz vocoder.")
    parser.add_argument("--steps", type=int, default=300, help="Optimization steps on MPS/CPU.")
    parser.add_argument("--lr", type=float, default=2e-3, help="AdamW learning rate.")
    parser.add_argument("--base-midi", type=int, default=48, help="Singer anchor MIDI note (48 = C3).")
    parser.add_argument("--highpass-hz", type=float, default=80.0, help="High-pass rumble cutoff in Hz.")
    parser.add_argument(
        "--allow-audit-warnings",
        action="store_true",
        help="Train even on takes with audit warnings (for R&D diagnostics only).",
    )
    args = parser.parse_args(argv)
    report = run_test_b_training(
        args.takes_dir,
        args.out_dir,
        vocoder_kind=args.vocoder,
        steps=args.steps,
        lr=args.lr,
        base_midi=args.base_midi,
        highpass_hz=args.highpass_hz,
        allow_audit_warnings=args.allow_audit_warnings,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
