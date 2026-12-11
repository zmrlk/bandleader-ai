"""Lightweight PyTorch MPS/CPU acoustic model mapping VocalScore to 128-bin mel.

Predicts Slaney 128-bin natural-log mel-spectrograms directly from explicit
VocalScore phoneme timings, vowel-nucleus markers, and continuous F0 contours.
Output mel frames match both Apache-2.0 Chiaki-Vocoder and MIT BigVGAN-v2 44.1 kHz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt

from .chiaki_vocoder import ChiakiMelConfig, compute_slaney_mel_spectrogram
from .phonetics import POLISH_SINGLE_MAP
from .schema import VocalScore, VocalValidationError, assert_license_clean

DEFAULT_TRAINING_MEL_CONFIG = ChiakiMelConfig(
    sample_rate=44100,
    hop_size=512,
    win_size=2048,
    fft_size=2048,
    num_mel_bins=128,
    mel_fmin=0.0,
    mel_fmax=22050.0,
    mel_floor=1e-5,
)


def highpass_vocal_audio(audio: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth high-pass filter to remove sub-vocal rumble."""
    if sr < 8000 or cutoff_hz <= 0.0 or cutoff_hz >= 0.45 * sr:
        raise VocalValidationError(f"Invalid high-pass parameters: sr={sr}, cutoff_hz={cutoff_hz}.")
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    y = np.asarray(mono, dtype=np.float64)
    if y.size <= 32:
        return y.astype(np.float32)
    sos = butter(4, cutoff_hz / (0.5 * sr), btype="highpass", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)

# Stable phoneme vocabulary covering Polish/English IPA outputs from phonetics.py.
PHONEME_VOCAB: tuple[str, ...] = (
    "<PAD>",
    "<SIL>",
    "<BREATH>",
    "<UNK>",
    # Polish + English vowels
    "a",
    "ɔ̃",
    "ɛ",
    "ɛ̃",
    "i",
    "ɔ",
    "u",
    "ɨ",
    "e",
    "o",
    "y",
    "iː",
    "uː",
    "eɪ",
    "aʊ",
    # Consonants and Polish digraphs
    "b",
    "ts",
    "tɕ",
    "d",
    "dz",
    "dʑ",
    "dʐ",
    "f",
    "ɡ",
    "x",
    "j",
    "k",
    "l",
    "w",
    "m",
    "n",
    "ɲ",
    "p",
    "r",
    "s",
    "ɕ",
    "ʂ",
    "t",
    "tʂ",
    "v",
    "ks",
    "z",
    "ʑ",
    "ʐ",
    "ʃ",
    "tʃ",
    "θ",
    "ŋ",
    "c",
    "g",
    "h",
    "q",
)
PHONEME_TO_ID: dict[str, int] = {ph: idx for idx, ph in enumerate(PHONEME_VOCAB)}


def _phone_to_id(phone: str) -> int:
    # Strip palatalization suffix so softened onsets share base consonant ID cleanly.
    base = phone.replace("ʲ", "")
    if base in PHONEME_TO_ID:
        return PHONEME_TO_ID[base]
    mapped = POLISH_SINGLE_MAP.get(base, base)
    return PHONEME_TO_ID.get(mapped, PHONEME_TO_ID["<UNK>"])


@dataclass(frozen=True)
class AcousticModelConfig:
    """Hyperparameters for the lightweight ConvNeXt-1D VocalScore-to-mel network."""

    vocab_size: int = len(PHONEME_VOCAB)
    embed_dim: int = 64
    hidden_dim: int = 192
    num_layers: int = 6
    kernel_size: int = 7
    mel_bins: int = 128
    dropout: float = 0.05


@dataclass(frozen=True)
class FrameConditioning:
    """Frame-aligned inputs (hop=512 @ 44.1 kHz) extracted strictly from a VocalScore."""

    phoneme_ids: np.ndarray  # int64 (T,)
    cont_features: np.ndarray  # float32 (T, 5): [is_vowel, rel_pos, log_f0_norm, voiced, energy_norm]
    f0_hz: np.ndarray  # float32 (T,) continuous F0 for NSF vocoders


def vocal_score_to_frame_features(
    score: VocalScore,
    mel_cfg: ChiakiMelConfig | None = None,
    *,
    n_frames_override: int | None = None,
) -> FrameConditioning:
    """Rasterize a VocalScore into frame-level phoneme, position, and F0 conditioning tensors."""
    score.validate()
    cfg = mel_cfg or ChiakiMelConfig()
    if n_frames_override is not None:
        if n_frames_override <= 0:
            raise VocalValidationError("n_frames_override must be positive.")
        n_frames = n_frames_override
    else:
        n_frames = max(1, int(round(score.duration_s * cfg.sample_rate / cfg.hop_size)))

    frame_times = ((np.arange(n_frames, dtype=np.float64) + 0.5) * cfg.hop_size) / float(cfg.sample_rate)

    phoneme_ids = np.full(n_frames, PHONEME_TO_ID["<SIL>"], dtype=np.int64)
    is_vowel = np.zeros(n_frames, dtype=np.float32)
    rel_pos = np.zeros(n_frames, dtype=np.float32)
    energy_norm = np.full(n_frames, -1.0, dtype=np.float32)

    for tok in score.tokens:
        i0 = int(np.searchsorted(frame_times, tok.start_s, side="left"))
        i1 = int(np.searchsorted(frame_times, tok.end_s, side="right"))
        i0 = max(0, min(n_frames, i0))
        i1 = max(i0, min(n_frames, i1))
        if i1 <= i0:
            continue

        e_val = float(np.clip((tok.energy_db + 40.0) / 40.0, -1.0, 1.0))
        energy_norm[i0:i1] = e_val

        if tok.kind == "breath":
            phoneme_ids[i0:i1] = PHONEME_TO_ID["<BREATH>"]
            rel_pos[i0:i1] = np.linspace(0.0, 1.0, i1 - i0, dtype=np.float32)
            continue
        if tok.kind == "silence":
            phoneme_ids[i0:i1] = PHONEME_TO_ID["<SIL>"]
            continue

        span = i1 - i0
        # Allocate crisp fixed-cap onset/coda durations and give remaining time to the vowel nucleus.
        n_onset = len(tok.onset_consonants)
        n_coda = len(tok.coda_consonants)
        n_nuc = len(tok.vowel_nucleus)

        onset_frames = min(span // 3, n_onset * 3) if n_onset else 0
        coda_frames = min((span - onset_frames) // 3, n_coda * 3) if n_coda else 0
        nuc_start = i0 + onset_frames
        nuc_end = max(nuc_start, i1 - coda_frames)

        if onset_frames > 0:
            edges = np.linspace(i0, nuc_start, n_onset + 1)
            for k, ph in enumerate(tok.onset_consonants):
                a, b = int(round(edges[k])), int(round(edges[k + 1]))
                if b > a:
                    phoneme_ids[a:b] = _phone_to_id(ph)
                    rel_pos[a:b] = np.linspace(0.0, 1.0, b - a, dtype=np.float32)

        if nuc_end > nuc_start:
            nuc_phones = tok.vowel_nucleus if n_nuc else (tok.phonemes[:1] or ("a",))
            edges = np.linspace(nuc_start, nuc_end, len(nuc_phones) + 1)
            for k, ph in enumerate(nuc_phones):
                a, b = int(round(edges[k])), int(round(edges[k + 1]))
                if b > a:
                    phoneme_ids[a:b] = _phone_to_id(ph)
                    is_vowel[a:b] = 1.0
                    rel_pos[a:b] = np.linspace(0.0, 1.0, b - a, dtype=np.float32)

        if coda_frames > 0 and nuc_end < i1:
            edges = np.linspace(nuc_end, i1, n_coda + 1)
            for k, ph in enumerate(tok.coda_consonants):
                a, b = int(round(edges[k])), int(round(edges[k + 1]))
                if b > a:
                    phoneme_ids[a:b] = _phone_to_id(ph)
                    rel_pos[a:b] = np.linspace(0.0, 1.0, b - a, dtype=np.float32)

    # Continuous F0 + voicing mask from contour (or fallback from token midi_note if contour omitted).
    if score.contour:
        c_times = np.array([p.time_s for p in score.contour], dtype=np.float64)
        c_voiced = np.array([1.0 if p.voiced and p.hz > 0.0 else 0.0 for p in score.contour], dtype=np.float64)
        voiced_idx = np.where(c_voiced > 0.5)[0]
        if voiced_idx.size > 0:
            c_hz = np.array([score.contour[i].hz for i in voiced_idx], dtype=np.float64)
            f0_hz = np.interp(frame_times, c_times[voiced_idx], c_hz).astype(np.float32)
            voiced_flag = (np.interp(frame_times, c_times, c_voiced) >= 0.5).astype(np.float32)
        else:
            f0_hz = np.full(n_frames, 180.0, dtype=np.float32)
            voiced_flag = np.zeros(n_frames, dtype=np.float32)
    else:
        f0_hz = np.full(n_frames, 180.0, dtype=np.float32)
        voiced_flag = np.zeros(n_frames, dtype=np.float32)
        for tok in score.tokens:
            if tok.kind == "syllable" and tok.midi_note is not None:
                i0 = max(0, int(np.searchsorted(frame_times, tok.start_s, side="left")))
                i1 = min(n_frames, int(np.searchsorted(frame_times, tok.end_s, side="right")))
                if i1 > i0:
                    hz = 440.0 * (2.0 ** (((tok.midi_note + tok.cents_offset / 100.0) - 69.0) / 12.0))
                    f0_hz[i0:i1] = float(hz)
                    voiced_flag[i0:i1] = 1.0

    # Normalize log-F0 around A3 (220 Hz, 1 octave = 1.0 unit) so male and female voices stay well-scaled.
    log_f0_norm = np.log2(np.maximum(f0_hz, 40.0) / 220.0).astype(np.float32)
    cont = np.stack([is_vowel, rel_pos, log_f0_norm, voiced_flag, energy_norm], axis=1).astype(np.float32)
    return FrameConditioning(phoneme_ids=phoneme_ids, cont_features=cont, f0_hz=f0_hz)


class _ConvNeXt1DBlock(nn.Module):
    """Depthwise-separable ConvNeXt residual block for fast temporal formant modeling on MPS/CPU."""

    def __init__(self, channels: int, kernel_size: int = 7, dropout: float = 0.05) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pw1 = nn.Linear(channels, channels * 3)
        self.pw2 = nn.Linear(channels * 3, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        return residual + self.drop(h)


class VocalAcousticNet(nn.Module):
    """Lightweight (~1.9M param) VocalScore-to-mel acoustic predictor."""

    def __init__(self, config: AcousticModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or AcousticModelConfig()
        c = self.config
        self.phoneme_emb = nn.Embedding(c.vocab_size, c.embed_dim)
        self.in_proj = nn.Linear(c.embed_dim + 5, c.hidden_dim)
        self.blocks = nn.ModuleList(
            [_ConvNeXt1DBlock(c.hidden_dim, kernel_size=c.kernel_size, dropout=c.dropout) for _ in range(c.num_layers)]
        )
        self.out_norm = nn.LayerNorm(c.hidden_dim)
        self.mel_head = nn.Linear(c.hidden_dim, c.mel_bins)

    def forward(self, phoneme_ids: torch.Tensor, cont_features: torch.Tensor) -> torch.Tensor:
        if phoneme_ids.ndim != 2 or cont_features.ndim != 3:
            raise VocalValidationError("Expected phoneme_ids (B, T) and cont_features (B, T, 5).")
        emb = self.phoneme_emb(phoneme_ids)
        h = self.in_proj(torch.cat([emb, cont_features], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.mel_head(self.out_norm(h))


def select_training_device(prefer_mps: bool = True) -> torch.device:
    """Select Apple Silicon MPS when available, falling back cleanly to CPU."""
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class TrainingSample:
    """Single paired (VocalScore, target 128-bin mel) training example."""

    score: VocalScore
    target_mel: np.ndarray  # float32 (T, 128)

    @classmethod
    def from_audio_and_score(
        cls,
        audio: np.ndarray,
        sr: int,
        score: VocalScore,
        mel_cfg: ChiakiMelConfig | None = None,
        *,
        highpass_hz: float = 80.0,
    ) -> TrainingSample:
        clean = highpass_vocal_audio(audio, sr, cutoff_hz=highpass_hz) if highpass_hz > 0.0 else audio
        cfg = mel_cfg or DEFAULT_TRAINING_MEL_CONFIG
        mel = compute_slaney_mel_spectrogram(clean, sr, cfg=cfg)
        return cls(score=score, target_mel=mel)


def train_acoustic_model(
    samples: Sequence[TrainingSample],
    *,
    config: AcousticModelConfig | None = None,
    steps: int = 200,
    lr: float = 2e-3,
    prefer_mps: bool = True,
    seed: int = 42,
) -> tuple[VocalAcousticNet, list[float], str]:
    """Train VocalAcousticNet on paired (VocalScore, mel) takes and return (model, loss_history, device)."""
    assert_license_clean()
    if not samples:
        raise VocalValidationError("train_acoustic_model requires at least one TrainingSample.")
    if steps <= 0:
        raise VocalValidationError(f"steps must be positive, got {steps}.")

    torch.manual_seed(seed)
    device = select_training_device(prefer_mps=prefer_mps)
    model = VocalAcousticNet(config=config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    prepared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for item in samples:
        n_frames = item.target_mel.shape[0]
        cond = vocal_score_to_frame_features(item.score, n_frames_override=n_frames)
        ph_t = torch.from_numpy(cond.phoneme_ids).unsqueeze(0).to(device)
        ct_t = torch.from_numpy(cond.cont_features).unsqueeze(0).to(device)
        mel_t = torch.from_numpy(item.target_mel.astype(np.float32)).unsqueeze(0).to(device)
        prepared.append((ph_t, ct_t, mel_t))

    model.train()
    losses: list[float] = []
    for step in range(steps):
        ph_t, ct_t, mel_t = prepared[step % len(prepared)]
        optimizer.zero_grad(set_to_none=True)
        pred = model(ph_t, ct_t)
        # L1 mel loss + temporal delta L1 preserves crisp consonant transitions and vibrato evolution.
        loss_l1 = F.l1_loss(pred, mel_t)
        if pred.shape[1] > 1:
            loss_delta = F.l1_loss(pred[:, 1:, :] - pred[:, :-1, :], mel_t[:, 1:, :] - mel_t[:, :-1, :])
        else:
            loss_delta = torch.tensor(0.0, device=device)
        loss = loss_l1 + 0.5 * loss_delta
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss encountered at step {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    model.eval()
    return model, losses, str(device)


def save_acoustic_checkpoint(
    model: VocalAcousticNet,
    path: str | Path,
    *,
    mel_cfg: ChiakiMelConfig | None = None,
) -> Path:
    """Persist VocalAcousticNet weights, model config, and mel config cleanly to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mcfg = mel_cfg or DEFAULT_TRAINING_MEL_CONFIG
    payload = {
        "config": model.config.__dict__,
        "mel_config": mcfg.__dict__,
        "vocab": list(PHONEME_VOCAB),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, str(out_path))
    return out_path


def load_acoustic_checkpoint(
    path: str | Path,
    *,
    prefer_mps: bool = False,
) -> tuple[VocalAcousticNet, ChiakiMelConfig]:
    """Reload a saved VocalAcousticNet checkpoint and its paired mel configuration."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Acoustic checkpoint not found: {ckpt_path}")
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    cfg = AcousticModelConfig(**payload["config"])
    mel_cfg = ChiakiMelConfig(**payload["mel_config"]) if "mel_config" in payload else DEFAULT_TRAINING_MEL_CONFIG
    device = select_training_device(prefer_mps=prefer_mps)
    model = VocalAcousticNet(config=cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, mel_cfg


@torch.no_grad()
def synthesize_score_to_mel(
    model: VocalAcousticNet,
    score: VocalScore,
    mel_cfg: ChiakiMelConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict (mel[T, 128], f0_hz[T]) from a pure VocalScore without input audio."""
    assert_license_clean()
    cond = vocal_score_to_frame_features(score, mel_cfg=mel_cfg or DEFAULT_TRAINING_MEL_CONFIG)
    device = next(model.parameters()).device
    ph_t = torch.from_numpy(cond.phoneme_ids).unsqueeze(0).to(device)
    ct_t = torch.from_numpy(cond.cont_features).unsqueeze(0).to(device)
    model.eval()
    pred_mel = model(ph_t, ct_t).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return pred_mel, cond.f0_hz
