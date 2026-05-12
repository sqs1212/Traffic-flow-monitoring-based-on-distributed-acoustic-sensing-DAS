"""Datasets for DAS trajectory segmentation."""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:
    cv2 = None


class TrajectorySegmentationDataset(Dataset):
    """Dataset for DAS trajectory segmentation.

    This is the cleaned main-path migration of the legacy `DASDatasetNew`
    implementation and is intended for `1024 x 1024` trajectory inputs.
    """

    def __init__(
        self,
        image_dir: str,
        label_dir: str,
        file_list: List[str],
        dim: Tuple[int, int] = (1024, 1024),
        transform: Optional[Callable] = None,
        binary_threshold: float = 0.5,
    ):
        super().__init__()
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.file_list = file_list
        self.dim = dim
        self.transform = transform
        self.binary_threshold = binary_threshold

        self._validate_dimensions()

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, index: int):
        image = self._load_and_resize(self.image_dir, self.file_list[index], is_label=False)
        label = self._load_and_resize(self.label_dir, self.file_list[index], is_label=True)

        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        label_tensor = torch.from_numpy(label).float().unsqueeze(0)

        if self.transform:
            image_tensor, label_tensor = self._apply_transform(image_tensor, label_tensor)

        label_tensor = (label_tensor > self.binary_threshold).float()
        return image_tensor, label_tensor

    def _validate_dimensions(self) -> None:
        if self.dim[0] <= 0 or self.dim[1] <= 0:
            raise ValueError(f"Invalid dimensions: {self.dim}")
        if self.dim[0] * self.dim[1] > 2**30:
            raise ValueError(f"Target dimensions {self.dim} are too large")

    def _load_and_resize(self, path: str, filename: str, is_label: bool) -> np.ndarray:
        img_path = os.path.join(path, filename)
        if cv2 is not None:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {img_path}")
            interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
            resized = cv2.resize(img, (self.dim[1], self.dim[0]), interpolation=interpolation)
        else:
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Cannot read image: {img_path}")
            image = Image.open(img_path).convert("L")
            resample = Image.NEAREST if is_label else Image.BILINEAR
            resized = np.asarray(
                image.resize((self.dim[1], self.dim[0]), resample=resample),
                dtype=np.float32,
            )
        return resized.astype(np.float32) / 255.0

    def _apply_transform(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seed = torch.randint(high=2**32, size=(1,)).item()
        torch.manual_seed(seed)
        image = self.transform(image)
        torch.manual_seed(seed)
        label = self.transform(label)
        return image, label
