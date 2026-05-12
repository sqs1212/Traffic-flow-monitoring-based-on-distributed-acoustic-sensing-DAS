"""Vehicle classification model package."""

from .blocks import DSSBlock
from .das_vehicle_classifier_net import DASTrafficClassifierNet

__all__ = [
    "DASTrafficClassifierNet",
    "DSSBlock",
]
