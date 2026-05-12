"""Phase-Consistent Superlet Enhancement with Envelope Demodulation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt
from tqdm import tqdm

from .denoise import wavelet_denoise
from .envelope import compute_hilbert_envelope
from .io import get_parameter, get_sorted_files_by_name, read_das_dat, stack_das_frames

try:
    from superletcx import superlets
except ImportError:
    import sys

    legacy_superlet_dir = Path("/home/satadist/sqs/Das_process/new_das")
    if str(legacy_superlet_dir) not in sys.path:
        sys.path.append(str(legacy_superlet_dir))
    from superletcx import superlets


def load_and_denoise_data(files: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Load multiple DAS files and merge them into a single time-major array."""
    all_raw = []
    all_denoised = []
    system_info_ref = None

    for file_path in tqdm(files, desc="Loading DAS files"):
        system_info_ref, raw_data = read_das_dat(file_path)
        denoised_data = wavelet_denoise(raw_data)
        all_raw.append(raw_data)
        all_denoised.append(denoised_data)

    if system_info_ref is None:
        raise ValueError("No DAS files were loaded.")

    num_points = int(get_parameter(system_info_ref, "num_points"))
    num_samples = int(get_parameter(system_info_ref, "num_samples"))

    all_raw_arr = stack_das_frames(np.array(all_raw), len(files), num_points, fs=num_samples)
    all_denoised_arr = stack_das_frames(np.array(all_denoised), len(files), num_points, fs=num_samples)

    return all_raw_arr, all_denoised_arr, system_info_ref


def bandpass_filter_das(
    data: np.ndarray,
    fs: float,
    low_hz: float = 10.0,
    high_hz: float = 80.0,
    order: int = 4,
) -> np.ndarray:
    """Apply band-pass filtering along the time axis."""
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data, axis=0)


def select_and_average_spatial_region(
    data: np.ndarray,
    start: float,
    end: float,
    spatial_interval: float,
    num_points: int,
    target_interval: float,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Slice a spatial region and average adjacent channels for downsampling."""
    if start > end:
        raise ValueError("start must not exceed end")
    if target_interval < spatial_interval:
        raise ValueError("target_interval must be >= spatial_interval")
    if data.shape[1] != num_points:
        raise ValueError("data shape does not match num_points")

    nums = max(1, int(round(target_interval / spatial_interval)))
    actual_interval = nums * spatial_interval

    start_idx = int(round(start / spatial_interval))
    end_idx = int(round(end / spatial_interval)) + 1

    start_idx = max(0, min(start_idx, num_points - 1))
    end_idx = max(start_idx + 1, min(end_idx, num_points))

    data_sliced = data[:, start_idx:end_idx]
    valid_length = (data_sliced.shape[1] // nums) * nums
    data_sliced = data_sliced[:, :valid_length]

    num_blocks = valid_length // nums
    reshaped_data = data_sliced.reshape(data.shape[0], num_blocks, nums)
    downsampled = reshaped_data.mean(axis=2)

    start_actual = start_idx * spatial_interval
    end_actual = start_actual + valid_length * spatial_interval
    return downsampled, actual_interval, (start_actual, end_actual)


def superlet_enhancement(
    data: np.ndarray,
    fs: float,
    foi: np.ndarray,
    c1: int,
    ord: Tuple[int, int],
    top_k: int = 3,
    beta: float = 0.1,
) -> np.ndarray:
    """Apply enhanced superlet transform with dynamic weighting and phase reconstruction."""
    enhanced = np.zeros_like(data, dtype=np.float32)

    for ch in range(data.shape[1]):
        spec = superlets(data[:, ch], fs=fs, foi=foi, c1=c1, ord=ord)
        mag = np.abs(spec).astype(np.float32)

        mag_norm = mag / (np.max(mag, axis=1, keepdims=True) + 1e-8)
        weights = np.exp(beta * np.arange(spec.shape[0], dtype=np.float32))[::-1]
        weights /= weights.sum() + 1e-12

        k = int(top_k)
        sorted_idx = np.argsort(mag_norm, axis=0)[-k:, :]
        topk_mag = np.take_along_axis(mag_norm, sorted_idx, axis=0)
        weighted_avg = np.sum(topk_mag * weights[sorted_idx], axis=0)

        main_freq_idx = int(np.argmax(np.mean(mag, axis=1)))
        f0 = max(0, main_freq_idx - 1)
        f1 = min(spec.shape[0], main_freq_idx + 2)
        phase_band = spec[f0:f1, :]
        phase_weights = mag[f0:f1, :]
        phase = np.angle(np.sum(phase_band * phase_weights, axis=0))

        reconstructed = weighted_avg * np.exp(1j * phase)
        enhanced[:, ch] = np.real(reconstructed).astype(np.float32)

    return enhanced


def run_das_pcse_frontend(
    data: np.ndarray,
    start: float,
    end: float,
    spatial_interval: float,
    num_points: int,
    target_interval: float,
    fs: float,
    ord_pair: Tuple[int, int] = (3, 15),
    beta: float = 0.1,
    low_hz: float = 10.0,
    high_hz: float = 80.0,
    foi: np.ndarray | None = None,
    c1: int = 5,
    top_k: int = 3,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Run the DAS-PCSE front-end up to the enhanced spatiotemporal signal."""
    filtered = bandpass_filter_das(data, fs=fs, low_hz=low_hz, high_hz=high_hz)
    downsampled, actual_interval, actual_range = select_and_average_spatial_region(
        filtered,
        start=start,
        end=end,
        spatial_interval=spatial_interval,
        num_points=num_points,
        target_interval=target_interval,
    )

    if foi is None:
        foi = np.linspace(low_hz, high_hz, 30)

    enhanced = superlet_enhancement(
        downsampled,
        fs=fs,
        foi=foi,
        c1=c1,
        ord=ord_pair,
        top_k=top_k,
        beta=beta,
    )
    return enhanced, actual_interval, actual_range


def run_das_pcse(
    dat_dir: str | Path,
    start: float = 54.0,
    end: float = 254.0,
    target_interval: float = 0.2,
    ord_pair: Tuple[int, int] = (3, 15),
    beta: float = 0.1,
    low_hz: float = 10.0,
    high_hz: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object], Dict[str, object]]:
    """Run the full DAS-PCSE chain on a directory of DAS files.

    Returns:
        enhanced_signal: pre-envelope enhanced signal, shape ``[T, S]``
        envelope: Hilbert envelope, shape ``[T, S]``
        system_info: acquisition metadata from the DAS files
        metadata: preprocessing metadata for downstream usage
    """
    files = get_sorted_files_by_name(dat_dir)
    all_raw, _all_denoised, system_info_ref = load_and_denoise_data(files)

    spatial_interval = float(get_parameter(system_info_ref, "spatial_interval"))
    num_points = int(get_parameter(system_info_ref, "num_points"))
    sample_rate = float(get_parameter(system_info_ref, "sample_rate"))

    enhanced_signal, actual_interval, actual_range = run_das_pcse_frontend(
        data=all_raw,
        start=start,
        end=end,
        spatial_interval=spatial_interval,
        num_points=num_points,
        target_interval=target_interval,
        fs=sample_rate,
        ord_pair=ord_pair,
        beta=beta,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    envelope = compute_hilbert_envelope(enhanced_signal)

    metadata = {
        "input_dir": str(dat_dir),
        "sample_rate": sample_rate,
        "spatial_interval": spatial_interval,
        "actual_interval": actual_interval,
        "actual_range": actual_range,
        "ord_pair": ord_pair,
        "beta": beta,
        "band_hz": (low_hz, high_hz),
    }

    return enhanced_signal, envelope, system_info_ref, metadata
