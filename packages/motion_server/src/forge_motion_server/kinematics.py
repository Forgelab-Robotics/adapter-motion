from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

try:
    from forge_kinematics import (  # type: ignore[attr-defined]
        CartesianLineResult,
        KinematicTreeBuffer,
        plan_cartesian_line,
    )
except ImportError:  # Fallback while running against forge-kinematics 2.0.x
    from ._compat_cartesian import CartesianLineResult, plan_cartesian_line
    from ._compat_tree_buffer import KinematicTreeBuffer
from forge_kinematics import (
    IKStatus,
    KinematicGroup,
    RobotModel,
)
from forge_msgs import JointState, Pose
from scipy.spatial.transform import Rotation

from .config import MotionGroupConfig, MotionServerConfig
from .robust_ik import RobustIK

logger = logging.getLogger(__name__)

# Real encoders on vendor-limited arms (for example Piper `joint3` at rest) read a
# few milliradians outside the URDF range. A measured start state is projected onto
# the range only inside this small tolerance; anything further out is a real fault.
START_LIMIT_TOLERANCE_RAD = 0.05

# Numerical acceptance for one straight-line waypoint. A Cartesian line is
# assembled from many waypoints, so waypoint error accumulates into path bow;
# these stay tighter than the physical completion tolerances.
LINE_POSITION_TOLERANCE_M = 0.001
LINE_ORIENTATION_TOLERANCE_RAD = 0.01


@dataclass(frozen=True, slots=True)
class InverseKinematicsOutcome:
    status: str
    message: str
    positions: tuple[float, ...] | None
    diagnostics: dict | None = None


@dataclass(frozen=True, slots=True)
class CartesianLineOutcome:
    """Straight-line planning outcome with the dense collision-free joint path."""

    ok: bool
    error_code: str | None
    waypoints: tuple[tuple[float, ...], ...]
    max_step_dq_rad: float
    failed_fraction: float | None = None


class MotionKinematics(Protocol):
    def validate_positions(self, group_name: str, positions: tuple[float, ...]) -> None: ...

    def clamp_seed(
        self,
        group_name: str,
        positions: tuple[float, ...],
        tolerance_rad: float = START_LIMIT_TOLERANCE_RAD,
    ) -> tuple[float, ...]: ...

    def inverse(
        self,
        group_name: str,
        target_pose: Pose,
        seed_positions: tuple[float, ...],
        timeout_ns: int,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
    ) -> InverseKinematicsOutcome: ...

    def forward(self, group_name: str, positions: tuple[float, ...]) -> Pose: ...

    def forward_matrix(self, group_name: str, positions: tuple[float, ...]) -> np.ndarray: ...

    def plan_line(
        self,
        group_name: str,
        start_positions: tuple[float, ...],
        target_pose_in_base: np.ndarray,
        *,
        step_m: float,
        step_rad: float,
        max_step_dq_rad: float,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
        timeout_ns: int,
    ) -> CartesianLineOutcome: ...


@dataclass(slots=True)
class _GroupRuntime:
    config: MotionGroupConfig
    model: RobotModel
    group: KinematicGroup
    solver: RobustIK
    tree_buffer: KinematicTreeBuffer


class ForgeKinematicsAdapter:
    """Adapter from motion semantics to the public Forge kinematics library."""

    def __init__(self, config: MotionServerConfig) -> None:
        self._config = config
        models: dict[Path, RobotModel] = {}
        tree_buffers: dict[Path, KinematicTreeBuffer] = {}
        runtimes: dict[str, _GroupRuntime] = {}
        for group_config in config.groups.values():
            model = models.get(group_config.urdf_path)
            if model is None:
                model = RobotModel.from_urdf(group_config.urdf_path)
                models[group_config.urdf_path] = model
                tree_buffers[group_config.urdf_path] = KinematicTreeBuffer(model)
            group = model.create_group(
                name=group_config.name,
                joint_names=group_config.joint_names,
                base_frame=group_config.base_frame,
                tip_frames=(group_config.tip_frame,),
            )
            runtimes[group_config.name] = _GroupRuntime(
                config=group_config,
                model=model,
                group=group,
                solver=RobustIK(group, group_config),
                tree_buffer=tree_buffers[group_config.urdf_path],
            )
        self._runtimes = runtimes
        self._tree_buffers = tree_buffers

    # ------------------------------------------------------------ joint state

    def update_joint_state(self, state: JointState, now_ns: int) -> None:
        """Feed one global ``JointState`` into every buffered robot model.

        Every model ignores channels that are not part of its own URDF, so a shared
        aggregated state (both arms plus gripper encoders) feeds all of them once.
        """

        for tree_buffer in self._tree_buffers.values():
            tree_buffer.update(state, now_ns)

    def is_stationary(
        self,
        group_name: str,
        *,
        now_ns: int,
        window_ns: int,
        max_abs_velocity: float,
        max_age_ns: int,
    ) -> bool:
        """Return whether the group held a continuous stationary window."""

        runtime = self._runtime(group_name)
        return runtime.tree_buffer.is_stationary(
            runtime.config.joint_names,
            now_mono_ns=now_ns,
            window_ns=window_ns,
            max_abs_velocity=max_abs_velocity,
            max_age_ns=max_age_ns,
        )

    def validate_positions(self, group_name: str, positions: tuple[float, ...]) -> None:
        runtime = self._runtime(group_name)
        runtime.group.to_robot_state(positions)

    def clamp_seed(
        self,
        group_name: str,
        positions: tuple[float, ...],
        tolerance_rad: float = START_LIMIT_TOLERANCE_RAD,
    ) -> tuple[float, ...]:
        """Project a measured start state onto the URDF range within one tolerance."""
        runtime = self._runtime(group_name)
        if not math.isfinite(tolerance_rad) or tolerance_rad < 0.0:
            raise ValueError("tolerance_rad must be finite and non-negative")
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != (len(runtime.config.joint_names),) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"positions must be a finite vector of {len(runtime.config.joint_names)} joints"
            )
        lower = np.asarray(runtime.group.lower_limits, dtype=np.float64)
        upper = np.asarray(runtime.group.upper_limits, dtype=np.float64)
        if np.any(lower - values > tolerance_rad) or np.any(values - upper > tolerance_rad):
            raise ValueError("measured joint state is outside the URDF position limits")
        return tuple(float(value) for value in np.clip(values, lower, upper))

    def forward_matrix(self, group_name: str, positions: tuple[float, ...]) -> np.ndarray:
        runtime = self._runtime(group_name)
        matrix = np.array(runtime.group.forward(positions), dtype=np.float64, copy=True)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("FK transform must be a finite 4x4 matrix")
        return matrix

    def plan_line(
        self,
        group_name: str,
        start_positions: tuple[float, ...],
        target_pose_in_base: np.ndarray,
        *,
        step_m: float,
        step_rad: float,
        max_step_dq_rad: float,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
        timeout_ns: int,
    ) -> CartesianLineOutcome:
        """Plan a validated straight Cartesian segment with the shared Forge planner."""
        runtime = self._runtime(group_name)
        start = self.clamp_seed(group_name, start_positions)
        solver_position, solver_orientation = runtime.solver.tolerances(
            position_tolerance_m, orientation_tolerance_rad
        )
        result: CartesianLineResult = plan_cartesian_line(
            runtime.group,
            runtime.solver,
            start,
            target_pose_in_base,
            step_m=step_m,
            step_rad=step_rad,
            max_step_dq_rad=max_step_dq_rad,
            pos_tol_m=min(solver_position, LINE_POSITION_TOLERANCE_M),
            ori_tol_rad=min(solver_orientation, LINE_ORIENTATION_TOLERANCE_RAD),
            timeout_s=max(timeout_ns, 1) / 1_000_000_000.0,
        )
        logger.info(
            "[motion_cartesian_line] %s",
            json.dumps(
                {
                    "group": group_name,
                    "ok": result.ok,
                    "error_code": result.error_code,
                    "waypoints": len(result.waypoints_q),
                    "max_step_dq_rad": result.max_step_dq_rad,
                    "failed_fraction": result.failed_fraction,
                },
                allow_nan=False,
            ),
        )
        return CartesianLineOutcome(
            ok=bool(result.ok),
            error_code=None if result.error_code is None else str(result.error_code),
            waypoints=tuple(
                tuple(float(value) for value in waypoint) for waypoint in result.waypoints_q
            ),
            max_step_dq_rad=float(result.max_step_dq_rad),
            failed_fraction=result.failed_fraction,
        )

    def inverse(
        self,
        group_name: str,
        target_pose: Pose,
        seed_positions: tuple[float, ...],
        timeout_ns: int,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
    ) -> InverseKinematicsOutcome:
        runtime = self._runtime(group_name)
        target_matrix = pose_to_matrix(target_pose)
        # Real encoders rest a few milliradians outside the vendor soft limits; the
        # measured state is only ever used as an IK seed, so project it exactly like
        # ``plan_line`` does. Anything further out stays a hard fault.
        seed = self.clamp_seed(group_name, seed_positions)
        numerical_position, numerical_orientation = runtime.solver.tolerances(
            position_tolerance_m, orientation_tolerance_rad
        )
        result = runtime.solver.solve(
            target_matrix,
            seed,
            numerical_position,
            numerical_orientation,
            timeout_ns / 1_000_000_000.0,
        )
        logger.info("[motion_ik] %s", json.dumps(result.diagnostics, allow_nan=False))
        positions = None if result.positions is None else tuple(float(v) for v in result.positions)
        return InverseKinematicsOutcome(
            status=result.status,
            message=result.message,
            positions=positions,
            diagnostics=result.diagnostics,
        )

    def forward(self, group_name: str, positions: tuple[float, ...]) -> Pose:
        runtime = self._runtime(group_name)
        return matrix_to_pose(runtime.group.forward(positions))

    def _runtime(self, group_name: str) -> _GroupRuntime:
        runtime = self._runtimes.get(group_name)
        if runtime is None:
            raise ValueError(f"unknown kinematic group {group_name!r}")
        return runtime


def pose_to_matrix(pose: Pose) -> np.ndarray:
    values = (pose.x, pose.y, pose.z, pose.qx, pose.qy, pose.qz, pose.qw)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("pose values must be finite")
    norm = math.sqrt(pose.qx**2 + pose.qy**2 + pose.qz**2 + pose.qw**2)
    if norm <= 1e-12:
        raise ValueError("pose quaternion norm is too small")
    x, y, z, w = (pose.qx / norm, pose.qy / norm, pose.qz / norm, pose.qw / norm)
    rotation = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
    return matrix


def matrix_to_pose(matrix: object) -> Pose:
    transform = np.array(matrix, dtype=np.float64, copy=True)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("FK transform must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    qx, qy, qz, qw = _quaternion_from_rotation(rotation)
    return Pose(
        x=float(transform[0, 3]),
        y=float(transform[1, 3]),
        z=float(transform[2, 3]),
        qx=qx,
        qy=qy,
        qz=qz,
        qw=qw,
    )


def pose_error(actual: Pose, target: Pose) -> tuple[float, float]:
    actual_matrix = pose_to_matrix(actual)
    target_matrix = pose_to_matrix(target)
    position_error = float(np.linalg.norm(target_matrix[:3, 3] - actual_matrix[:3, 3]))
    relative = actual_matrix[:3, :3].T @ target_matrix[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return position_error, math.acos(cosine)


def _quaternion_from_rotation(rotation: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (rotation[2, 1] - rotation[1, 2]) / scale
        qy = (rotation[0, 2] - rotation[2, 0]) / scale
        qz = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        diagonal = np.diag(rotation)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qw = (rotation[2, 1] - rotation[1, 2]) / scale
            qx = 0.25 * scale
            qy = (rotation[0, 1] + rotation[1, 0]) / scale
            qz = (rotation[0, 2] + rotation[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qw = (rotation[0, 2] - rotation[2, 0]) / scale
            qx = (rotation[0, 1] + rotation[1, 0]) / scale
            qy = 0.25 * scale
            qz = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qw = (rotation[1, 0] - rotation[0, 1]) / scale
            qx = (rotation[0, 2] + rotation[2, 0]) / scale
            qy = (rotation[1, 2] + rotation[2, 1]) / scale
            qz = 0.25 * scale
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return qx / norm, qy / norm, qz / norm, qw / norm


def compose_delta_transform(
    start: object,
    translation: Sequence[float],
    rotation_vector: Sequence[float],
    *,
    translation_in_base: bool,
    rotation_in_base: bool,
) -> np.ndarray:
    """Compose one atomic relative Cartesian delta onto a measured start transform.

    ``target = delta * start`` for base-frame deltas and ``target = start * delta``
    for tool-frame deltas, so the two frame conventions never mix silently.
    """

    matrix = np.array(start, dtype=np.float64, copy=True)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("start transform must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6):
        raise ValueError("start transform rotation must be orthonormal")
    offset = np.asarray(translation, dtype=np.float64)
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        raise ValueError("translation must be a finite 3-vector")
    axis_angle = np.asarray(rotation_vector, dtype=np.float64)
    if axis_angle.shape != (3,) or not np.all(np.isfinite(axis_angle)):
        raise ValueError("rotation vector must be a finite 3-vector")
    delta_rotation = Rotation.from_rotvec(axis_angle).as_matrix()
    target = np.eye(4, dtype=np.float64)
    if translation_in_base:
        target[:3, 3] = matrix[:3, 3] + offset
    else:
        target[:3, 3] = matrix[:3, 3] + rotation @ offset
    if rotation_in_base:
        target[:3, :3] = delta_rotation @ rotation
    else:
        target[:3, :3] = rotation @ delta_rotation
    return target


__all__ = [
    "CartesianLineOutcome",
    "ForgeKinematicsAdapter",
    "IKStatus",
    "InverseKinematicsOutcome",
    "MotionKinematics",
    "compose_delta_transform",
    "matrix_to_pose",
    "pose_error",
    "pose_to_matrix",
]
