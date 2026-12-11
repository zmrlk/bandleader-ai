"""Vocalist package: speech/singing melody notation, transcription, and pitch modulation.

Core symbolic and DSP modules (`schema`, `phonetics`, `transcriber`, `modulator`,
`recording_session`, `studio_app`) require only NumPy/SciPy/mido/soundfile.
Optional neural modules (`acoustic_model`, `bigvgan_vocoder`, `chiaki_vocoder`,
`train_cli`) are loaded lazily via PEP 562 `__getattr__` so environments without
PyTorch or ONNX Runtime can use the core Vocal Ear cleanly.
"""

from __future__ import annotations

import importlib
from typing import Any

from .modulator import (
    SCALES,
    apply_melody_to_score,
    modulate_audio_to_score,
    quantize_score_to_scale,
    render_melody_guide,
    write_stereo_flac,
)
from .phonetics import SyllableUnit, syllabify_text, syllabify_word
from .recording_session import (
    RecordingAuditResult,
    RecordingPrompt,
    audit_recording,
    build_polish_test_b_prompts,
    export_recording_kit,
    render_guide_click_and_pitch,
)
from .schema import (
    FORBIDDEN_MODULES,
    PitchContourPoint,
    VocalScore,
    VocalToken,
    VocalValidationError,
    assert_license_clean,
    hz_to_midi,
    midi_to_hz,
    midi_to_note_name,
    note_name_to_midi,
)
from .studio_app import StudioState, create_studio_server
from .transcriber import (
    TranscribeConfig,
    extract_pitch_contour,
    seconds_to_beat,
    transcribe_audio_array,
    transcribe_audio_file,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # acoustic_model (optional torch)
    "DEFAULT_TRAINING_MEL_CONFIG": (".acoustic_model", "DEFAULT_TRAINING_MEL_CONFIG"),
    "PHONEME_VOCAB": (".acoustic_model", "PHONEME_VOCAB"),
    "AcousticModelConfig": (".acoustic_model", "AcousticModelConfig"),
    "FrameConditioning": (".acoustic_model", "FrameConditioning"),
    "TrainingSample": (".acoustic_model", "TrainingSample"),
    "VocalAcousticNet": (".acoustic_model", "VocalAcousticNet"),
    "highpass_vocal_audio": (".acoustic_model", "highpass_vocal_audio"),
    "load_acoustic_checkpoint": (".acoustic_model", "load_acoustic_checkpoint"),
    "save_acoustic_checkpoint": (".acoustic_model", "save_acoustic_checkpoint"),
    "select_training_device": (".acoustic_model", "select_training_device"),
    "synthesize_score_to_mel": (".acoustic_model", "synthesize_score_to_mel"),
    "train_acoustic_model": (".acoustic_model", "train_acoustic_model"),
    "vocal_score_to_frame_features": (".acoustic_model", "vocal_score_to_frame_features"),
    # bigvgan_vocoder (optional torch)
    "BIGVGAN_MEL_CONFIG": (".bigvgan_vocoder", "BIGVGAN_MEL_CONFIG"),
    "DEFAULT_BIGVGAN_DIR": (".bigvgan_vocoder", "DEFAULT_BIGVGAN_DIR"),
    "BigVGANVocoder": (".bigvgan_vocoder", "BigVGANVocoder"),
    # chiaki_vocoder (optional onnxruntime)
    "DEFAULT_CHIAKI_MODEL_PATH": (".chiaki_vocoder", "DEFAULT_CHIAKI_MODEL_PATH"),
    "ChiakiMelConfig": (".chiaki_vocoder", "ChiakiMelConfig"),
    "ChiakiVocoder": (".chiaki_vocoder", "ChiakiVocoder"),
    "build_slaney_mel_basis": (".chiaki_vocoder", "build_slaney_mel_basis"),
    "compute_slaney_mel_spectrogram": (".chiaki_vocoder", "compute_slaney_mel_spectrogram"),
    # train_cli (optional torch)
    "build_score_from_prompt": (".train_cli", "build_score_from_prompt"),
    "run_test_b_training": (".train_cli", "run_test_b_training"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        rel_mod, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(rel_mod, __name__)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AcousticModelConfig",
    "BIGVGAN_MEL_CONFIG",
    "BigVGANVocoder",
    "ChiakiMelConfig",
    "ChiakiVocoder",
    "DEFAULT_BIGVGAN_DIR",
    "DEFAULT_CHIAKI_MODEL_PATH",
    "DEFAULT_TRAINING_MEL_CONFIG",
    "FORBIDDEN_MODULES",
    "FrameConditioning",
    "PHONEME_VOCAB",
    "PitchContourPoint",
    "RecordingAuditResult",
    "RecordingPrompt",
    "SCALES",
    "StudioState",
    "SyllableUnit",
    "TrainingSample",
    "TranscribeConfig",
    "VocalAcousticNet",
    "VocalScore",
    "VocalToken",
    "VocalValidationError",
    "apply_melody_to_score",
    "assert_license_clean",
    "audit_recording",
    "build_polish_test_b_prompts",
    "build_score_from_prompt",
    "build_slaney_mel_basis",
    "compute_slaney_mel_spectrogram",
    "create_studio_server",
    "export_recording_kit",
    "extract_pitch_contour",
    "highpass_vocal_audio",
    "hz_to_midi",
    "load_acoustic_checkpoint",
    "midi_to_hz",
    "midi_to_note_name",
    "modulate_audio_to_score",
    "note_name_to_midi",
    "quantize_score_to_scale",
    "render_guide_click_and_pitch",
    "render_melody_guide",
    "run_test_b_training",
    "save_acoustic_checkpoint",
    "seconds_to_beat",
    "select_training_device",
    "syllabify_text",
    "syllabify_word",
    "synthesize_score_to_mel",
    "train_acoustic_model",
    "transcribe_audio_array",
    "transcribe_audio_file",
    "vocal_score_to_frame_features",
    "write_stereo_flac",
]
