"""Apache-2.0 Chiaki-Vocoder (44.1 kHz NSF-HiFiGAN) mel frontend and ONNX runner.

Computes Slaney-scale 128-bin log-mel spectrograms in pure NumPy/SciPy (zero
librosa or soxr) matching OpenVPI/SingingVocoders mel conventions, supports
mel-domain vowel stretching paired with VocalScore F0 contours, and synthesizes
44.1 kHz waveforms on CPU via ONNX Runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

from .modulator import _to_stereo_44k
from .schema import VocalScore, VocalValidationError, assert_license_clean

DEFAULT_CHIAKI_MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "datasets"
    / "chiaki-vocoder"
    / "chiaki_vocoder_2026.12.1.onnx"
)


@dataclass(frozen=True)
class ChiakiMelConfig:
    """Exact mel-spectrogram parameters matching chiaki_vocoder_2026.12.1 vocoder.yaml."""

    sample_rate: int = 44100
    hop_size: int = 512
    win_size: int = 2048
    fft_size: int = 2048
    num_mel_bins: int = 128
    mel_fmin: float = 40.0
    mel_fmax: float = 16000.0
    mel_floor: float = 1e-5


def _hz_to_mel_slaney(freqs_hz: np.ndarray) -> np.ndarray:
    """Slaney mel scale (linear below 1000 Hz, logarithmic above 1000 Hz)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    f = np.asarray(freqs_hz, dtype=np.float64)
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
        f / f_sp,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Inverse Slaney mel scale."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    m = np.asarray(mels, dtype=np.float64)
    return np.where(
        m >= min_log_mel,
        min_log_hz * np.exp(logstep * (m - min_log_mel)),
        f_sp * m,
    )


def build_slaney_mel_basis(cfg: ChiakiMelConfig | None = None) -> np.ndarray:
    """Construct area-normalized (Slaney) mel filterbank of shape (num_mel_bins, fft_size//2 + 1)."""
    c = cfg or ChiakiMelConfig()
    n_freqs = c.fft_size // 2 + 1
    fft_freqs = np.linspace(0.0, 0.5 * c.sample_rate, n_freqs, dtype=np.float64)

    mel_min = float(_hz_to_mel_slaney(np.array([c.mel_fmin]))[0])
    mel_max = float(_hz_to_mel_slaney(np.array([c.mel_fmax]))[0])
    mel_points = np.linspace(mel_min, mel_max, c.num_mel_bins + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    weights = np.zeros((c.num_mel_bins, n_freqs), dtype=np.float64)
    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]

    for i in range(c.num_mel_bins):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization keeps constant energy per mel channel.
    enorm = 2.0 / np.maximum(hz_points[2 : c.num_mel_bins + 2] - hz_points[: c.num_mel_bins], 1e-12)
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def compute_slaney_mel_spectrogram(
    audio: np.ndarray,
    sr: int,
    cfg: ChiakiMelConfig | None = None,
) -> np.ndarray:
    """Compute natural-log 128-bin Slaney magnitude mel-spectrogram of shape (n_frames, 128)."""
    assert_license_clean()
    c = cfg or ChiakiMelConfig()
    if sr < 8000:
        raise VocalValidationError(f"Unsupported sample rate for mel extraction: {sr}.")

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    y = np.asarray(mono, dtype=np.float64)
    if y.size == 0:
        raise VocalValidationError("Cannot compute mel spectrogram on empty audio.")

    if sr != c.sample_rate:
        g = math.gcd(sr, c.sample_rate)
        y = resample_poly(y, c.sample_rate // g, sr // g)

    # Match PyTorch/SingingVocoders center-padded reflect STFT framing.
    pad = (c.fft_size - c.hop_size) // 2
    if y.size <= pad:
        y_pad = np.pad(y, (pad, pad), mode="edge")
    else:
        y_pad = np.pad(y, (pad, pad), mode="reflect")

    n_frames = 1 + max(0, (y_pad.size - c.win_size) // c.hop_size)
    # Periodic Hann window matches torch.hann_window(..., periodic=True).
    window = np.hanning(c.win_size + 1)[:-1].astype(np.float64)

    frames = np.lib.stride_tricks.as_strided(
        y_pad,
        shape=(n_frames, c.win_size),
        strides=(c.hop_size * y_pad.strides[0], y_pad.strides[0]),
    )
    spec = np.fft.rfft(frames * window[None, :], n=c.fft_size, axis=1)
    mag = np.sqrt(spec.real * spec.real + spec.imag * spec.imag + 1e-9).astype(np.float32)

    mel_basis = build_slaney_mel_basis(c)
    mel = mag @ mel_basis.T
    log_mel = np.log(np.maximum(mel, c.mel_floor)).astype(np.float32)
    return log_mel


def _warp_mel_and_f0_for_vowel_stretch(
    mel: np.ndarray,
    f0_hz: np.ndarray,
    voiced_mask: np.ndarray,
    stretch_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Stretch voiced vowel nuclei in mel+F0 space while keeping unvoiced consonants 1:1."""
    if stretch_factor <= 1.0 + 1e-3 or mel.shape[0] < 4:
        return mel, f0_hz

    n_frames = mel.shape[0]
    mel_parts: list[np.ndarray] = []
    f0_parts: list[np.ndarray] = []

    idx = 0
    while idx < n_frames:
        is_v = bool(voiced_mask[idx])
        start = idx
        while idx < n_frames and bool(voiced_mask[idx]) == is_v:
            idx += 1
        end = idx
        span = end - start

        # Keep consonant onsets/codas and very short voiced blips unstretched.
        if not is_v or span < 6:
            mel_parts.append(mel[start:end])
            f0_parts.append(f0_hz[start:end])
            continue

        # Protect first/last 2 frames of each voiced span so formant transitions stay crisp.
        edge = min(2, span // 3)
        core_len = span - 2 * edge
        new_core_len = max(core_len, int(round(core_len * stretch_factor)))
        src_pos = np.linspace(0.0, float(core_len - 1), new_core_len, dtype=np.float64)
        base_pos = np.arange(core_len, dtype=np.float64)

        core_mel = mel[start + edge : end - edge]
        warped_mel = np.empty((new_core_len, mel.shape[1]), dtype=np.float32)
        for ch in range(mel.shape[1]):
            warped_mel[:, ch] = np.interp(src_pos, base_pos, core_mel[:, ch])

        core_f0 = f0_hz[start + edge : end - edge]
        warped_f0 = np.interp(src_pos, base_pos, core_f0).astype(np.float32)

        mel_parts.append(mel[start : start + edge])
        mel_parts.append(warped_mel)
        mel_parts.append(mel[end - edge : end])

        f0_parts.append(f0_hz[start : start + edge])
        f0_parts.append(warped_f0)
        f0_parts.append(f0_hz[end - edge : end])

    return np.vstack(mel_parts).astype(np.float32), np.concatenate(f0_parts).astype(np.float32)


class ChiakiVocoder:
    """CPU ONNX runner for Apache-2.0 chiakic/chiaki-vocoder (44.1 kHz NSF-HiFiGAN)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CHIAKI_MODEL_PATH,
        mel_config: ChiakiMelConfig | None = None,
    ) -> None:
        assert_license_clean()
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Chiaki-Vocoder ONNX file not found at {self.model_path}."
            )
        self.cfg = mel_config or ChiakiMelConfig()
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

    def extract_mel(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract 128-bin log-mel features matching this vocoder's training spec."""
        return compute_slaney_mel_spectrogram(audio, sr, cfg=self.cfg)

    def synthesize(self, mel: np.ndarray, f0_hz: np.ndarray) -> np.ndarray:
        """Synthesize 44.1 kHz stereo float32 audio from (n_frames, 128) mel and (n_frames,) F0 Hz."""
        assert_license_clean()
        mel_arr = np.asarray(mel, dtype=np.float32)
        f0_arr = np.asarray(f0_hz, dtype=np.float32)
        if mel_arr.ndim != 2 or mel_arr.shape[1] != self.cfg.num_mel_bins:
            raise VocalValidationError(
                f"Expected mel shape (n_frames, {self.cfg.num_mel_bins}), got {mel_arr.shape}."
            )
        if f0_arr.ndim != 1 or f0_arr.shape[0] != mel_arr.shape[0]:
            raise VocalValidationError(
                f"Expected f0 shape ({mel_arr.shape[0]},), got {f0_arr.shape}."
            )
        if mel_arr.shape[0] == 0:
            raise VocalValidationError("Cannot synthesize empty mel/f0 sequence.")
        if not np.all(np.isfinite(mel_arr)) or not np.all(np.isfinite(f0_arr)):
            raise VocalValidationError("mel and f0 must contain only finite values.")
        if np.any(f0_arr < 0.0) or np.any(f0_arr > 2000.0):
            raise VocalValidationError("f0 values must lie in [0, 2000] Hz.")

        outputs = self._session.run(
            ["waveform"],
            {
                "mel": mel_arr[None, :, :],
                "f0": f0_arr[None, :],
            },
        )
        wav_mono = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        return _to_stereo_44k(wav_mono, self.cfg.sample_rate, out_sr=self.cfg.sample_rate)

    def resynthesize_with_score(
        self,
        audio: np.ndarray,
        sr: int,
        target_score: VocalScore,
        *,
        stretch_vowels_factor: float = 1.0,
    ) -> np.ndarray:
        """Extract mel from audio, align VocalScore F0 onto vocoder frames, and synthesize 44.1 kHz audio."""
        target_score.validate()
        if not math.isfinite(stretch_vowels_factor) or not (1.0 <= stretch_vowels_factor <= 4.0):
            raise VocalValidationError(
                f"stretch_vowels_factor must be in [1.0, 4.0], got {stretch_vowels_factor!r}."
            )

        mel = self.extract_mel(audio, sr)
        n_frames = mel.shape[0]
        # With pad = (fft_size - hop_size) // 2, frame k centers at (k + 0.5) * hop_size.
        frame_times = ((np.arange(n_frames, dtype=np.float64) + 0.5) * self.cfg.hop_size) / float(
            self.cfg.sample_rate
        )

        if not target_score.contour:
            f0_frames = np.zeros(n_frames, dtype=np.float32)
            return self.synthesize(mel, f0_frames)

        c_times = np.array([p.time_s for p in target_score.contour], dtype=np.float64)
        c_voiced = np.array([1.0 if p.voiced and p.hz > 0.0 else 0.0 for p in target_score.contour], dtype=np.float64)
        voiced_idx = np.where(c_voiced > 0.5)[0]

        if voiced_idx.size == 0:
            f0_frames = np.zeros(n_frames, dtype=np.float32)
            return self.synthesize(mel, f0_frames)

        c_hz_voiced = np.array([target_score.contour[i].hz for i in voiced_idx], dtype=np.float64)
        voiced_mask = np.interp(frame_times, c_times, c_voiced) >= 0.5
        # OpenVPI/SingingVocoders NSF-HiFiGAN expects a continuous F0 curve across unvoiced
        # gaps (without hard 0 Hz drops) so SineGen avoids phase-reset clicks; unvoiced
        # articulation is controlled by the mel spectrogram itself.
        f0_frames = np.interp(frame_times, c_times[voiced_idx], c_hz_voiced).astype(np.float32)

        if stretch_vowels_factor > 1.0:
            mel, f0_frames = _warp_mel_and_f0_for_vowel_stretch(
                mel, f0_frames, voiced_mask, stretch_factor=stretch_vowels_factor
            )

        return self.synthesize(mel, f0_frames)
