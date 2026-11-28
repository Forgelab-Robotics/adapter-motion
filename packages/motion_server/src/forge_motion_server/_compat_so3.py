"""Bounded multi-seed inverse kinematics shared by planning and execution.

Retries are numerical searches only; no candidate is executed here. Every
accepted candidate is independently re-checked against the original request and
the original measured seed, including candidates produced from alternate seeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from forge_kinematics._solver_math import _skew, _so3_log


def _finite_float(value: object, field: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:  # pragma: no cover
        raise ValueError(f"{field} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    if not allow_zero and result <= 0.0:
        raise ValueError(f"{field} must be greater than zero")
    return result


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{field} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{field} must be greater than zero")
    return result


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


@dataclass(frozen=True, slots=True)
class RobustIKConfig:
    """Tunables for :class:`RobustIK` multi-seed inverse kinematics."""

    ik_max_solution_joint_displacement: float | None = None
    ik_position_tolerance_scale: float = 0.5
    ik_position_tolerance_max_m: float = 0.002
    ik_orientation_weight: float = 0.01
    ik_damping: float = 0.1
    ik_max_attempts: int = 8
    ik_attempt_timeout_ms: int = 80
    ik_seed_perturbation_rad: float = 0.35

    def __post_init__(self) -> None:
        displacement: float | None = None
        if self.ik_max_solution_joint_displacement is not None:
            displacement = _finite_float(
                self.ik_max_solution_joint_displacement,
                "ik_max_solution_joint_displacement",
                allow_zero=False,
            )
        scale = _finite_float(
            self.ik_position_tolerance_scale, "ik_position_tolerance_scale", allow_zero=False
        )
        if scale > 1.0:
            raise ValueError("ik_position_tolerance_scale must not exceed one")
        max_m = _finite_float(
            self.ik_position_tolerance_max_m, "ik_position_tolerance_max_m", allow_zero=False
        )
        orientation_weight = _finite_float(
            self.ik_orientation_weight, "ik_orientation_weight", allow_zero=False
        )
        damping = _finite_float(self.ik_damping, "ik_damping", allow_zero=False)
        attempts = _positive_int(self.ik_max_attempts, "ik_max_attempts")
        attempt_timeout_ms = _positive_int(
            self.ik_attempt_timeout_ms, "ik_attempt_timeout_ms"
        )
        perturbation = _finite_float(
            self.ik_seed_perturbation_rad, "ik_seed_perturbation_rad"
        )
        object.__setattr__(self, "ik_max_solution_joint_displacement", displacement)
        object.__setattr__(self, "ik_position_tolerance_scale", scale)
        object.__setattr__(self, "ik_position_tolerance_max_m", max_m)
        object.__setattr__(self, "ik_orientation_weight", orientation_weight)
        object.__setattr__(self, "ik_damping", damping)
        object.__setattr__(self, "ik_max_attempts", attempts)
        object.__setattr__(self, "ik_attempt_timeout_ms", attempt_timeout_ms)
        object.__setattr__(self, "ik_seed_perturbation_rad", perturbation)


