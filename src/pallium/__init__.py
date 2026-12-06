"""Pallium: angular displacement measurement and pure-rotation application.

Read PAPER.md before using. The control in Section 4 must be passed before any claim moves from Open to Observed.
"""

import math
from typing import Tuple

import numpy as np


def measure_displacement(h_in: np.ndarray, h_out: np.ndarray) -> float:
    """Angular displacement (radians) between pre- and post-layer residual activations.

    theta = arccos( <h_in, h_out> / (||h_in|| * ||h_out||) )
    """
    if h_in.shape != h_out.shape:
        raise ValueError("activation shapes must match")
    norm_in = np.linalg.norm(h_in)
    norm_out = np.linalg.norm(h_out)
    if norm_in == 0 or norm_out == 0:
        return 0.0
    cos = np.dot(h_in.flatten(), h_out.flatten()) / (norm_in * norm_out)
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(math.acos(cos))


def extract_rotation(weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SVD split: W = U Sigma V^T. Returns (U, Sigma) as pure rotation and stretch."""
    U, S, Vt = np.linalg.svd(weight, full_matrices=False)
    return U, np.diag(S)


def apply_rotation(weight: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply a pure orthogonal rotation to the left factor while preserving stretch.

    New_W = rotation @ U @ Sigma @ V^T
    """
    U, S, Vt = np.linalg.svd(weight, full_matrices=False)
    if rotation.shape != U.shape:
        raise ValueError("rotation must match U shape")
    if not np.allclose(rotation @ rotation.T, np.eye(rotation.shape[0]), atol=1e-5):
        raise ValueError("rotation must be orthogonal")
    return rotation @ U @ np.diag(S) @ Vt


__all__ = ["measure_displacement", "extract_rotation", "apply_rotation"]
