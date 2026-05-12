"""Envelope extraction utilities."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert


def compute_hilbert_envelope(x_2d: np.ndarray) -> np.ndarray:
    """Compute the Hilbert envelope along the time axis for ``[T, S]`` data."""
    analytic = hilbert(x_2d, axis=0)
    return np.abs(analytic).astype(np.float32)
