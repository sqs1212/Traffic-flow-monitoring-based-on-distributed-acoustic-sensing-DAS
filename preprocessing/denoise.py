"""Denoising utilities used around DAS preprocessing."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import eigh


def wavelet_denoise(
    data_matrix: np.ndarray,
    wavelet: str = "db2",
    mode: str = "per",
) -> np.ndarray:
    """Apply per-channel wavelet threshold denoising."""
    denoised = np.zeros_like(data_matrix)
    for col in range(data_matrix.shape[1]):
        coeffs = pywt.wavedec(data_matrix[:, col], wavelet, mode=mode)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(data_matrix)))
        coeffs[1:] = [pywt.threshold(c, threshold, "hard") for c in coeffs[1:]]
        denoised[:, col] = pywt.waverec(coeffs, wavelet, mode=mode)[: len(data_matrix)]
    return denoised


def spatiotemporal_denoise(
    data: np.ndarray,
    space_win: int = 9,
    time_sigma: float = 2.0,
    threshold: float = 0.7,
) -> np.ndarray:
    """Optional spatiotemporal denoising utility from legacy experiments."""
    if space_win % 2 != 1:
        raise ValueError("space_win must be an odd integer")

    n_time, n_space = data.shape
    denoised = np.copy(data)
    half_win = space_win // 2

    for c in range(n_space):
        start = max(0, c - half_win)
        end = min(n_space, c + half_win + 1)
        window = data[:, start:end]

        if window.shape[1] < 3:
            continue

        try:
            cov = np.cov(window, rowvar=False)
            eigvals, _ = eigh(cov)
            cond_ratio = eigvals[-1] / (eigvals[0] + 1e-12)
            if cond_ratio > threshold * (1 + 0.1 * np.log(end - start + 1)):
                median_signal = np.median(window, axis=1)
                denoised[:, c] = 0.6 * median_signal + 0.4 * data[:, c]
        except Exception:
            continue

    smoothed = gaussian_filter1d(denoised, sigma=time_sigma, axis=0, mode="mirror")
    epsilon = 1e-8
    channel_mean = np.mean(smoothed, axis=0, keepdims=True)
    channel_std = np.std(smoothed, axis=0, keepdims=True) + epsilon
    return (smoothed - channel_mean) / channel_std
