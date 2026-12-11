"""Phrase-level performance controls for the 44.1 kHz BigVGAN frontend."""

from collections.abc import Callable, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .bigvgan_vocoder import BIGVGAN_MEL_CONFIG as CFG
from .chiaki_vocoder import build_slaney_mel_basis
from .schema import VocalScore

SR = CFG.sample_rate
HOP = CFG.hop_size


def phrase_mask(samples: int, windows: Sequence[tuple[float, float]]) -> np.ndarray:
    """Return raised-cosine phrase edges, rejecting invalid or overlapping cues."""
    mask = np.zeros(samples, dtype=np.float32)
    last = 0
    if not windows:
        raise ValueError("Missing phrase cues")
    for start, end in windows:
        if not 0 <= start < end <= samples / SR:
            raise ValueError("Invalid phrase range")
        a, b = round(start * SR), round(end * SR)
        if a < last or b - a < SR // 10:
            raise ValueError("Overlapping or short phrase")
        n = min(round(0.09 * SR), (b - a) // 2)
        ramp = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
        mask[a:b] = 1
        mask[a:a+n] = ramp
        mask[b-n:b] = ramp[::-1]
        last = b
    return mask


def align_repeat(target: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """Map target frames to an alternate take by constrained spectral alignment."""
    n, m = len(target), len(donor)
    if min(n, m) < 10 or not 0.75 <= n / m <= 1.33:
        raise ValueError("Incompatible repeat lengths")
    if any(x.shape != (len(x), 128) or not np.isfinite(x).all() for x in (target, donor)):
        raise ValueError("Expected finite 128-band log mel frames")
    distance = cdist(gaussian_filter1d(target, 2, axis=1),
                     gaussian_filter1d(donor, 2, axis=1), "euclidean") / np.sqrt(128)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0
    step = np.zeros((n, m), dtype=int)
    for i in range(n):
        center = i * (m - 1) / (n - 1)
        for j in range(max(0, int(center) - 30), min(m, int(center) + 31)):
            options = (cost[i, j], cost[i, j+1] + 0.18, cost[i+1, j] + 0.18)
            step[i, j] = np.argmin(options)
            cost[i+1, j+1] = min(options) + distance[i, j] + 0.0007 * (j - center) ** 2
    path = np.empty(n)
    i, j = n - 1, m - 1
    while i >= 0:
        path[i] = j
        move = step[i, j]
        i -= int(move != 2)
        j -= int(move != 1)
    return gaussian_filter1d(path, 0.75)


def decode_phrases(mel: np.ndarray, mask: np.ndarray, synth: Callable) -> np.ndarray:
    """Decode with context. Split long passages at low-energy frames, never mid-vowel."""
    if len(mel) != (len(mask) + HOP - 1) // HOP or not np.isfinite(mel).all():
        raise ValueError("Mel clock mismatch or invalid spectrum")
    out = np.zeros(len(mask), dtype=np.float32)
    edges = np.diff(np.r_[0, mask > 0, 0])
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        lo, end = start // HOP, (stop + HOP - 1) // HOP
        while lo < end:
            hi = end
            if end - lo > 950:
                energy = np.exp(mel[lo+580:lo+920]).sum(axis=1)
                hi = lo + 580 + int(np.argmin(energy))
            left, right = max(0, lo - 36), min(len(mel), hi + 36)
            audio = synth(mel[left:right])
            if audio.shape != ((right - left) * HOP, 2) or not np.isfinite(audio).all():
                raise ValueError("Invalid vocoder output")
            a, b = max(start, lo * HOP), min(stop, hi * HOP)
            out[a:b] = audio[a-left*HOP:b-left*HOP, 0]
            lo = hi
    return out * mask


def performance_mel(guide: np.ndarray, score: VocalScore) -> np.ndarray:
    """Keep consonants broadband and reduce off-harmonic residue on confident vowels."""
    score.validate()
    if not score.contour or not np.isfinite(guide).all() or guide.ndim != 1:
        raise ValueError("Missing pitch contour or invalid mono guide")
    n = (len(guide) + HOP - 1) // HOP
    t = (np.arange(n) + 0.5) * HOP / SR
    frames = np.array([(p.time_s, p.hz, p.confidence if p.voiced else 0)
                       for p in score.contour])
    f0 = np.interp(t, frames[:, 0], frames[:, 1])
    weight = np.clip((np.interp(t, frames[:, 0], frames[:, 2]) - 0.65) / 0.3, 0, 1)
    pad = (CFG.fft_size - HOP) // 2
    y = np.pad(guide, (pad, pad + n * HOP - len(guide)), mode="reflect")
    chunks = np.lib.stride_tricks.sliding_window_view(y, CFG.fft_size)[::HOP]
    win = np.hanning(CFG.fft_size + 1)[:-1]
    hz = np.fft.rfftfreq(CFG.fft_size, 1 / SR)
    basis = build_slaney_mel_basis(CFG)
    result = np.empty((n, 128), dtype=np.float32)
    for i in range(0, n, 512):
        sl = slice(i, i + 512)
        fundamental = np.maximum(1, f0[sl, None])
        delta = np.abs(hz - np.maximum(1, np.rint(hz / fundamental)) * fundamental)
        keep = np.exp(-0.5 * (delta / (43 + 0.012 * hz)) ** 2)
        strength = weight[sl, None] * 0.78 / (1 + (hz / 4100) ** 4)
        spectrum = np.abs(np.fft.rfft(chunks[sl] * win))
        power = (spectrum * (1 - strength * (1 - keep))) @ basis.T
        result[sl] = np.log(np.maximum(CFG.mel_floor, power))
    return result
