"""Datasets for vehicle vibration classification."""

from __future__ import annotations

import os
import random
from glob import glob
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def normalize_signal_map(data: np.ndarray) -> np.ndarray:
    """Normalize a 2D vibration map to the range `[0, 1]`."""
    data_min = np.min(data)
    data_max = np.max(data)
    if data_max == data_min:
        return np.zeros_like(data)
    return (data - data_min) / (data_max - data_min)


class VehicleVibrationDataset(Dataset):
    """Dataset for local DAS vehicle vibration segments.

    Main expected sample format:
    - each sample is stored as a `.dat` float32 file
    - after reshape, the sample has shape `4096 x 25`
    """

    def __init__(
        self,
        root_dir: str,
        names_file: str,
        transform: Optional[Callable] = None,
        normalize_data: bool = True,
        mode: str = "all",
        channels: int = 25,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.normalize_data = normalize_data
        self.channels = channels
        self.data_list: List[str] = []

        if not os.path.isfile(names_file):
            raise FileNotFoundError(f"List file does not exist: {names_file}")

        with open(names_file, "r") as file:
            for line in file.readlines():
                line = line.strip()
                if not line:
                    continue

                try:
                    _, label_str = line.split(".dat ")
                    label = int(label_str)
                except ValueError:
                    continue

                if mode == "labeled":
                    if label != -1:
                        self.data_list.append(line)
                elif mode == "all":
                    self.data_list.append(line)
                else:
                    raise ValueError("mode must be either 'all' or 'labeled'")

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        if idx >= len(self.data_list):
            raise IndexError("Index out of range")

        line = self.data_list[idx]
        file_path, label_str = line.split(".dat ")
        label = int(label_str)

        data_path = os.path.join(self.root_dir, file_path + ".dat")
        if not os.path.isfile(data_path):
            raise FileNotFoundError(f"Data file does not exist: {data_path}")

        raw_data = np.fromfile(data_path, dtype=np.float32)
        time_window = len(raw_data) // self.channels
        if time_window * self.channels != len(raw_data):
            raw_data = raw_data[: time_window * self.channels]

        data = raw_data.reshape(time_window, self.channels)
        if self.normalize_data:
            data = normalize_signal_map(data)

        sample = {
            "data": torch.from_numpy(data).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "is_labeled": label != -1,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


def build_train_val_split(
    base_dir: str,
    train_file: str,
    val_file: str,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> None:
    """Build train/val list files from class-organized `.dat` sample directories."""
    random.seed(seed)

    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    all_data_files = []

    for subdir in subdirs:
        signals_dir = os.path.join(base_dir, subdir)
        if not os.path.isdir(signals_dir):
            continue

        class_folders = []
        for d in os.listdir(signals_dir):
            if os.path.isdir(os.path.join(signals_dir, d)):
                try:
                    int(d)
                    class_folders.append(d)
                except ValueError:
                    continue

        for cls_folder in class_folders:
            cls_path = os.path.join(signals_dir, cls_folder)
            cls_label = int(cls_folder)
            dat_files = glob(os.path.join(cls_path, "*.dat"))
            for file_path in dat_files:
                rel_path = os.path.relpath(file_path, base_dir)
                all_data_files.append((rel_path, cls_label))

    class_grouped_data: Dict[int, List[str]] = {}
    for file_path, label in all_data_files:
        class_grouped_data.setdefault(label, []).append(file_path)

    train_data = []
    val_data = []

    for label, files in class_grouped_data.items():
        random.shuffle(files)
        if label == -1:
            for file_path in files:
                train_data.append(f"{file_path} {label}")
        else:
            split_idx = int(len(files) * train_ratio)
            train_files = files[:split_idx]
            val_files = files[split_idx:]
            for file_path in train_files:
                train_data.append(f"{file_path} {label}")
            for file_path in val_files:
                val_data.append(f"{file_path} {label}")

    random.shuffle(train_data)
    random.shuffle(val_data)

    with open(train_file, "w") as f:
        for line in train_data:
            f.write(line + "\n")

    with open(val_file, "w") as f:
        for line in val_data:
            f.write(line + "\n")
