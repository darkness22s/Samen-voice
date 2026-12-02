"""Mel-spectrogram front end shared by the acoustic model and the vocoder."""
import math

import numpy as np
import torch

SR = 22050       # sample rate (Hz)
N_FFT = 1024
HOP = 256        # samples per mel frame (~86 frames per second)
WIN = 1024
N_MELS = 80
FMIN = 0.0
FMAX = 8000.0

_mel_basis = None


def _mel_filterbank() -> torch.Tensor:
    n_freqs = N_FFT // 2 + 1

    def hz_to_mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts])
    freqs = np.linspace(0, SR / 2, n_freqs)
    fb = np.zeros((N_MELS, n_freqs), dtype=np.float32)
    for i in range(N_MELS):
        lo, ce, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - lo) / (ce - lo)
        down = (hi - freqs) / (hi - ce)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return torch.from_numpy(fb)


def mel_spectrogram(wav: torch.Tensor) -> torch.Tensor:
    """wav: (samples,) float in [-1, 1] -> (N_MELS, frames) log-mel."""
    global _mel_basis
    if _mel_basis is None:
        _mel_basis = _mel_filterbank()
    window = torch.hann_window(WIN)
    spec = torch.stft(
        wav, N_FFT, hop_length=HOP, win_length=WIN, window=window,
        center=True, return_complex=True,
    ).abs()
    mel = _mel_basis @ spec
    return torch.log(torch.clamp(mel, min=1e-5))
