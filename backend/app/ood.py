"""Out-of-distribution guard.

The classifiers always pick a class, even for a photo of a cat. The guard measures how far an image's
feature vector (1280-d, taken before the classification layer) is from the training images of the same modality,
using the Mahalanobis distance to the nearest class mean with a shared covariance. Statistics are built offline in
Colab by training/build_ood.py and stored in models/ood_<stem>.npz.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class OodStats:
    means: np.ndarray       # (K, D) class means
    precision: np.ndarray   # (D, D) inverse of the shared (shrunk) covariance
    threshold: float        # score above this => out of distribution

    def score(self, feature: np.ndarray) -> float:
        d = self.means - np.asarray(feature, dtype=np.float64)[None, :]
        return float(np.einsum("kd,de,ke->k", d, self.precision, d).min())

    def is_ood(self, score: float) -> bool:
        return score > self.threshold


def load_ood(path: Path) -> OodStats | None:
    if not path.exists():
        return None
    z = np.load(path)
    means, precision, threshold = z["means"].astype(np.float64), z["precision"].astype(np.float64), float(z["threshold"])
    if means.ndim != 2 or precision.shape != (means.shape[1], means.shape[1]) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"{path.name}: malformed OOD statistics")
    return OodStats(means, precision, threshold)
