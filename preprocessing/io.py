"""I/O utilities for raw DAS data."""

from __future__ import annotations

import struct
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


SystemInfo = Dict[str, object]


def get_sorted_files_by_name(root_dir: str | Path) -> List[str]:
    """Return all files under ``root_dir`` sorted by timestamp-like filename.

    Expected filename format:
    ``YYYYmmddHHMMSS.fff.dat``
    """
    path = Path(root_dir)
    files = [file for file in path.rglob("*") if file.is_file()]

    def time_sort_key(file_path: Path) -> datetime:
        time_str = file_path.stem
        try:
            return datetime.strptime(time_str, "%Y%m%d%H%M%S.%f")
        except ValueError:
            return datetime.min

    return [str(file) for file in sorted(files, key=time_sort_key)]


def read_das_dat(file_path: str | Path) -> Tuple[SystemInfo, np.ndarray]:
    """Read a single DAS ``.dat`` file.

    Returns:
        system_info: acquisition metadata
        data_matrix: array with shape ``[num_samples, num_points]``
    """
    system_info: SystemInfo = {}

    with open(file_path, "rb") as file:
        header_prefix = file.read(4)
        file.seek(0 if header_prefix[2] == ord("A") else 4)

        system_info["system_id"] = file.read(4).decode("ascii")

        time_data = {
            "year": struct.unpack(">H", file.read(2))[0],
            "month": struct.unpack(">B", file.read(1))[0],
            "day": struct.unpack(">B", file.read(1))[0],
            "hour": struct.unpack(">B", file.read(1))[0],
            "minute": struct.unpack(">B", file.read(1))[0],
            "second": struct.unpack(">f", file.read(4))[0],
        }

        system_info["timestamp"] = datetime(
            time_data["year"],
            time_data["month"],
            time_data["day"],
            time_data["hour"],
            time_data["minute"],
            int(time_data["second"]),
            int((time_data["second"] % 1) * 1e6),
        )

        params = [
            ("length", "I", "bytes"),
            ("global_alarm", "H", ""),
            ("acquisition_status", "B", ""),
            ("channel", "B", ""),
            ("sample_rate", "H", "Hz"),
            ("duration", "f", "s"),
            ("spatial_interval", "f", "m"),
            ("num_points", "H", ""),
            ("num_samples", "H", ""),
        ]

        for name, fmt, unit in params:
            value = struct.unpack(f">{fmt}", file.read(struct.calcsize(fmt)))[0]
            system_info[name] = {"value": value, "unit": unit} if unit else value

        acquisition_status = system_info["acquisition_status"]
        if acquisition_status == 1:
            system_info["acquisition_status"] = "running"
        else:
            system_info["acquisition_status"] = "stopped"

        num_points = int(get_parameter(system_info, "num_points"))
        num_samples = int(get_parameter(system_info, "num_samples"))
        data_size = num_points * num_samples

        raw_data = np.frombuffer(file.read(2 * data_size), dtype=">i2")
        data_matrix = raw_data.astype(np.float32).reshape(
            (num_samples, num_points),
            order="F",
        ) / 100.0

    return system_info, data_matrix


def get_parameter(system_info: SystemInfo, param_name: str) -> object:
    """Return the raw value for a parameter in ``system_info``."""
    param = system_info[param_name]
    return param["value"] if isinstance(param, dict) else param


def stack_das_frames(
    arr: np.ndarray,
    n_files: int,
    num_points: int,
    fs: int,
) -> np.ndarray:
    """Convert ``[n_files, fs, num_points]`` to ``[n_files * fs, num_points]``."""
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"stack_das_frames expects 3D array, got shape={arr.shape}")
    if arr.shape[2] != num_points:
        raise ValueError(f"num_points mismatch: {arr.shape[2]} vs {num_points}")

    if arr.shape[0] != n_files:
        n_files = arr.shape[0]
    if arr.shape[1] != fs:
        fs = arr.shape[1]

    return arr.reshape(n_files * fs, num_points)
