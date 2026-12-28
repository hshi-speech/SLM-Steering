"""Waveform operations: temporal blur (TCD slow path), crop, random segment masking (VTI-audio calibration)."""
import numpy as np
SR = 16000


def blur(wav, W_ms):
    """Normalised Hann smoothing of the waveform with window W ms; RMS preserved (TCD slow-path view)."""
    n = max(3, int(round(W_ms * SR / 1000)))
    win = np.hanning(n).astype(np.float64); win /= win.sum()
    y = np.convolve(wav.astype(np.float64), win, mode="same")
    r0 = np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12; r1 = np.sqrt(np.mean(y ** 2)) + 1e-12
    return np.clip(y * (r0 / r1), -1.0, 1.0).astype(np.float32)   # RMS preserved (TCD); clipped to the valid waveform range


def crop(wav, start_s, end_s):
    a = max(0, int(start_s * SR)); b = min(len(wav), int(end_s * SR)); return wav[a:b].copy() if b > a else wav.copy()


def mask_segments(wav, ratio, seg_ms, rng):
    """Zero a random subset of seg_ms segments covering `ratio` of the clip (SpecAugment-like time masking on the waveform)."""
    seg = int(seg_ms * SR / 1000); n = int(np.ceil(len(wav) / seg)); k = int(round(ratio * n)); out = wav.copy()
    for j in rng.choice(n, size=k, replace=False): out[j * seg:(j + 1) * seg] = 0.0
    return out
