"""Minimal SO(3) logarithm and exponential helpers for Cartesian interpolation."""

from __future__ import annotations

import math

import numpy as np
from forge_kinematics._solver_math import _skew, _so3_log


def rotation_log(rotation: object) -> np.ndarray:
    """Return the principal SO(3) logarithm as a base-aligned rotation vector."""

    matrix = np.array(rotation, dtype=np.float64, copy=True)
    if matrix.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("rotation must contain only finite values")
    return _so3_log(matrix)


def _so3_exp(rotation_vector: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation matrix of a base-aligned rotation vector (Rodrigues)."""

    angle_sq = float(rotation_vector @ rotation_vector)
    skew = _skew(rotation_vector)
    if angle_sq < 1e-12:
        c1 = 1.0 - angle_sq / 6.0
        c2 = 0.5 - angle_sq / 24.0
    else:
        angle = math.sqrt(angle_sq)
        c1 = math.sin(angle) / angle
        c2 = (1.0 - math.cos(angle)) / angle_sq
    return np.eye(3, dtype=np.float64) + c1 * skew + c2 * (skew @ skew)


__all__ = ["_so3_exp", "rotation_log"]
