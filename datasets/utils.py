"""
datasets/utils.py
Utility classes used by biased_mnist.py and celeba_org.py
"""
import torch
import numpy as np


class TwoCropTransform:
    """Returns two augmented views of the same image."""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return [self.transform(x), self.transform(x)]


def get_confusion_matrix(num_classes, targets, biases):
    """
    Build the (num_classes x num_classes) confusion matrix between labels and biases.
    Returns:
        confusion_matrix_org : raw counts   (num_classes, num_classes)
        confusion_matrix     : row-normalised P(bias | label)
        confusion_matrix_by  : cell-normalised P(label, bias)
    """
    if isinstance(targets, torch.Tensor):
        targets = targets.numpy()
    if isinstance(biases, torch.Tensor):
        biases = biases.numpy()

    targets = np.asarray(targets, dtype=np.int64)
    biases  = np.asarray(biases,  dtype=np.int64)

    confusion_matrix_org = np.zeros((num_classes, num_classes), dtype=np.float32)
    for t, b in zip(targets, biases):
        confusion_matrix_org[t, b] += 1

    # Row-normalise: P(bias | label)
    row_sums = confusion_matrix_org.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    confusion_matrix = confusion_matrix_org / row_sums

    # Cell-normalise: P(label, bias)  — used for per-sample weights
    total = confusion_matrix_org.sum()
    confusion_matrix_by = confusion_matrix_org / (total if total > 0 else 1)

    return (
        torch.tensor(confusion_matrix_org),
        torch.tensor(confusion_matrix),
        torch.tensor(confusion_matrix_by),
    )


def get_unsup_confusion_matrix(num_classes, targets, biases, marginals):
    """
    Unsupervised version — used when load_bias_feature=True.
    """
    if isinstance(targets, torch.Tensor):
        targets = targets.numpy()
    if isinstance(biases, torch.Tensor):
        biases = biases.numpy()

    targets = np.asarray(targets, dtype=np.int64)
    biases  = np.asarray(biases,  dtype=np.int64)

    confusion_matrix_org = np.zeros((num_classes, num_classes), dtype=np.float32)
    for t, b in zip(targets, biases):
        confusion_matrix_org[t, b] += 1

    row_sums = confusion_matrix_org.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    confusion_matrix = confusion_matrix_org / row_sums

    return (
        torch.tensor(confusion_matrix_org),
        torch.tensor(confusion_matrix),
    )