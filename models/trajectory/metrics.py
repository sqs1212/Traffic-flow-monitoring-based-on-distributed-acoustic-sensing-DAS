"""Metrics for trajectory segmentation."""

import os
import time
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
import matplotlib.pyplot as plt

from skimage.measure import label as ground_truth, regionprops
from skimage.transform import resize
from skimage.util import img_as_float
from skimage.metrics import structural_similarity as ssim


class SegmentationMetric:
    """计算分割指标，包括IoU, Dice, Precision, Recall"""

    def __init__(self, numClass):
        self.numClass = numClass
        self.confusionMatrix = np.zeros((self.numClass,) * 2)

    def addBatch(self, imgPredict, imgLabel):
        assert imgPredict.shape == imgLabel.shape
        self.confusionMatrix += self.genConfusionMatrix(imgPredict, imgLabel)

    def genConfusionMatrix(self, imgPredict, imgLabel):
        mask = (imgLabel >= 0) & (imgLabel < self.numClass)
        label = self.numClass * imgLabel[mask].astype('int') + imgPredict[mask]
        count = np.bincount(label, minlength=self.numClass ** 2)
        confusionMatrix = count.reshape(self.numClass, self.numClass)
        return confusionMatrix

    def classIoU(self):
        IoU = np.diag(self.confusionMatrix) / (
                np.sum(self.confusionMatrix, axis=1) + np.sum(self.confusionMatrix, axis=0) -
                np.diag(self.confusionMatrix))
        return IoU

    def diceCoefficient(self):
        dice = 2 * np.diag(self.confusionMatrix) / (
                np.sum(self.confusionMatrix, axis=1) + np.sum(self.confusionMatrix, axis=0))
        return dice

    def recall(self):
        recall = np.diag(self.confusionMatrix) / (np.sum(self.confusionMatrix, axis=1) + 1e-6)
        return recall

    def reset(self):
        self.confusionMatrix = np.zeros((self.numClass,) * 2)


def calculate_conn(y_pred, y_true, alpha=0.5, beta=0.5):
    labels_pred = ground_truth(y_pred)
    overlap = np.logical_and(y_pred, y_true)
    n_conn1 = overlap.sum()
    n_gt = y_true.sum()
    n_pre = y_pred.sum()

    n_conn2 = sum(
        region.area for region in regionprops(labels_pred) if np.any(overlap[region.coords[:, 0], region.coords[:, 1]]))

    term1 = (2 * n_conn1) / (n_gt + n_pre + 1e-6)
    term2 = n_conn2 / (n_pre + 1e-6)
    return alpha * term1 + beta * term2
