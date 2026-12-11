"""MIT NVIDIA BigVGAN-v2 (44.1 kHz, 128-bin mel) universal vocoder wrapper.

Provides speaker-faithful 44.1 kHz waveform synthesis on Apple Silicon MPS or CPU
using pure NumPy/SciPy Slaney mel extraction (fmin=0, fmax=22050, hop=512) without
librosa, soxr, or CUDA kernel dependencies.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from .acoustic_model import select_training_device
from .chiaki_vocoder import ChiakiMelConfig, compute_slaney_mel_spectrogram
from .modulator import _to_stereo_44k
from .schema import VocalValidationError, assert_license_clean

DEFAULT_BIGVGAN_DIR = (
    Path(__file__).resolve().parents[3] / "datasets" / "bigvgan_v2_44khz"
)

BIGVGAN_MEL_CONFIG = ChiakiMelConfig(
    sample_rate=44100,
    hop_size=512,
    win_size=2048,
    fft_size=2048,
    num_mel_bins=128,
    mel_fmin=0.0,
    mel_fmax=22050.0,
    mel_floor=1e-5,
)


def _load_bigvgan_class(model_dir: Path) -> tuple[type, type]:
    """Load NVIDIA's MIT BigVGAN class from model_dir without importing matplotlib or librosa."""
    bigvgan_py = model_dir / "bigvgan.py"
    if not bigvgan_py.is_file():
        raise FileNotFoundError(f"BigVGAN source file not found: {bigvgan_py}")

    dir_str = str(model_dir)
    added_path = dir_str not in sys.path
    if added_path:
        sys.path.insert(0, dir_str)

    # Provide lightweight shims for utils and huggingface_hub so bigvgan.py loads offline
    # without pulling optional plotting or librosa/meldataset imports.
    orig_utils = sys.modules.get("utils")
    orig_hf = sys.modules.get("huggingface_hub")
    try:
        shim_utils = types.ModuleType("utils")

        def init_weights(m: torch.nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
            if m.__class__.__name__.find("Conv") != -1:
                m.weight.data.normal_(mean, std)

        def get_padding(kernel_size: int, dilation: int = 1) -> int:
            return int((kernel_size * dilation - dilation) / 2)

        shim_utils.init_weights = init_weights  # type: ignore[attr-defined]
        shim_utils.get_padding = get_padding  # type: ignore[attr-defined]
        sys.modules["utils"] = shim_utils

        if "huggingface_hub" not in sys.modules:
            shim_hf = types.ModuleType("huggingface_hub")

            class _NoOpHubMixin:
                def __init_subclass__(cls, **kwargs: object) -> None:
                    super().__init_subclass__()

            shim_hf.PyTorchModelHubMixin = _NoOpHubMixin  # type: ignore[attr-defined]
            shim_hf.hf_hub_download = None  # type: ignore[attr-defined]
            sys.modules["huggingface_hub"] = shim_hf

        spec = importlib.util.spec_from_file_location("_bandleader_bigvgan_impl", str(bigvgan_py))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load BigVGAN module spec from {bigvgan_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.BigVGAN, mod.AttrDict
    finally:
        if orig_utils is not None:
            sys.modules["utils"] = orig_utils
        else:
            sys.modules.pop("utils", None)
        if orig_hf is not None:
            sys.modules["huggingface_hub"] = orig_hf
        else:
            sys.modules.pop("huggingface_hub", None)
        if added_path and dir_str in sys.path:
            sys.path.remove(dir_str)


class BigVGANVocoder:
    """Universal 44.1 kHz MIT BigVGAN-v2 vocoder runner on MPS or CPU."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_BIGVGAN_DIR,
        *,
        prefer_mps: bool = True,
    ) -> None:
        assert_license_clean()
        self.model_dir = Path(model_dir)
        self.cfg = BIGVGAN_MEL_CONFIG
        config_path = self.model_dir / "config.json"
        weights_path = self.model_dir / "bigvgan_generator.pt"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"BigVGAN-v2 files missing in {self.model_dir} (expected config.json and bigvgan_generator.pt)."
            )

        bigvgan_cls, attr_dict_cls = _load_bigvgan_class(self.model_dir)
        hparams = attr_dict_cls(json.loads(config_path.read_text(encoding="utf-8")))
        model = bigvgan_cls(hparams, use_cuda_kernel=False)

        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
        try:
            model.load_state_dict(state)
            model.remove_weight_norm()
        except RuntimeError:
            model.remove_weight_norm()
            model.load_state_dict(state)

        self.device = select_training_device(prefer_mps=prefer_mps)
        self._model = model.eval().to(self.device)

    def extract_mel(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Compute 128-bin Slaney log-mel matching BigVGAN-v2 44.1 kHz training config."""
        return compute_slaney_mel_spectrogram(audio, sr, cfg=self.cfg)

    @torch.no_grad()
    def synthesize(self, mel: np.ndarray) -> np.ndarray:
        """Synthesize 44.1 kHz stereo float32 audio from (n_frames, 128) log-mel spectrogram."""
        assert_license_clean()
        mel_arr = np.asarray(mel, dtype=np.float32)
        if mel_arr.ndim != 2 or mel_arr.shape[1] != self.cfg.num_mel_bins:
            raise VocalValidationError(
                f"Expected mel shape (n_frames, {self.cfg.num_mel_bins}), got {mel_arr.shape}."
            )
        if mel_arr.shape[0] == 0:
            raise VocalValidationError("Cannot synthesize empty mel sequence.")
        if not np.all(np.isfinite(mel_arr)):
            raise VocalValidationError("mel must contain only finite values.")

        # BigVGAN expects [B, num_mels, T].
        mel_t = torch.from_numpy(mel_arr.T).unsqueeze(0).to(self.device)
        wav = self._model(mel_t).squeeze().detach().cpu().numpy().astype(np.float32)
        return _to_stereo_44k(wav, self.cfg.sample_rate, out_sr=self.cfg.sample_rate)

    def reconstruct_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Analyze audio into 128-bin mel and reconstruct 44.1 kHz stereo audio via BigVGAN-v2."""
        mel = self.extract_mel(audio, sr)
        return self.synthesize(mel)
