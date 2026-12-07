"""Pallium: angular displacement measurement, pure-rotation application, and reverse trace.

Read PAPER.md before using. The control in Section 4 must be passed before any claim moves from Open to Observed.
"""

import math
from typing import List, Tuple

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


def residual_magnitude(h_in: np.ndarray, h_out: np.ndarray) -> float:
    return float(np.linalg.norm(h_out - h_in))


def angle_sensitivity(h_in: np.ndarray, h_out: np.ndarray, eps: float = 1e-4) -> float:
    """Finite-difference sensitivity of the forward angle to the residual update direction."""
    update = h_out - h_in
    base = measure_displacement(h_in, h_out)
    direction = update / (np.linalg.norm(update) + 1e-12)
    perturbed = h_out + eps * direction
    return abs(measure_displacement(h_in, perturbed) - base) / eps


def constrained_backward_search(
    target_angle: float,
    target_magnitude: float,
    context_residuals: List[np.ndarray],
    tolerance_rad: float = 0.05,
    mag_tol: float = 0.10,
    n_candidates: int = 32,
    seed: int = 42,
) -> List[Tuple[float, float]]:
    """
    Bounded search for input directions that reproduce the measured forward angle
    and magnitude. Returns list of (match_confidence, reconstructed_angle).
    """
    accepted = []
    if not context_residuals:
        return accepted
    base = context_residuals[-1]
    candidates = [base]
    rng = np.random.default_rng(seed=seed)
    for _ in range(n_candidates):
        noise = rng.normal(0, 0.02, size=base.shape)
        candidates.append(base + noise)
    for cand in candidates:
        recon_angle = measure_displacement(cand, context_residuals[-1])
        recon_mag = residual_magnitude(cand, context_residuals[-1])
        angle_ok = abs(recon_angle - target_angle) <= tolerance_rad
        mag_ok = abs(recon_mag - target_magnitude) / max(target_magnitude, 1e-8) <= mag_tol
        if angle_ok and mag_ok:
            conf = 1.0 - (abs(recon_angle - target_angle) / tolerance_rad)
            accepted.append((conf, recon_angle))
    return accepted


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


__all__ = [
    "measure_displacement",
    "residual_magnitude",
    "angle_sensitivity",
    "constrained_backward_search",
    "extract_rotation",
    "apply_rotation",
]
