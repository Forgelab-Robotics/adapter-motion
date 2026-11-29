from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

import pyarrow as pa
from forge_msgs import (
    FollowJointTrajectoryGoal,
    MoveJointsFeedback,
    MoveJointsResult,
    MovePoseFeedback,
    MovePoseResult,
    Pose,
)

GoalKind = Literal[
    "move_joints",
    "move_pose",
    "move_cartesian_line",
    "move_cartesian_delta",
]
GoalStatus = Literal["succeeded", "aborted", "canceled"]

POSE_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw")
VECTOR_FIELDS = ("x", "y", "z")


class CartesianGoalError(ValueError):
    """Raised when a Cartesian goal payload cannot be encoded or decoded."""


@dataclass(frozen=True, slots=True)
class MotionServerOutput:
    parent_kind: GoalKind | None = None
    parent_goal_id: str | None = None
    parent_goal_status: GoalStatus | None = None
    move_joints_feedback: MoveJointsFeedback | None = None
    move_joints_result: MoveJointsResult | None = None
    move_pose_feedback: MovePoseFeedback | None = None
    move_pose_result: MovePoseResult | None = None
    child_goal_id: str | None = None
    child_goal: FollowJointTrajectoryGoal | None = None
    child_cancel_goal_id: str | None = None
    group_name: str | None = None


@dataclass(frozen=True, slots=True)
class Vector3:
    """Finite three-component vector for relative translation and rotation deltas."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self) -> None:
        for name in VECTOR_FIELDS:
            _finite(getattr(self, name), name)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def to_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in VECTOR_FIELDS}

    @classmethod
    def from_mapping(cls, value: object, label: str = "vector") -> Self:
        if not isinstance(value, Mapping) or set(value) != set(VECTOR_FIELDS):
            raise CartesianGoalError(f"{label} must contain exactly x, y, z")
        return cls(**{name: _finite(value[name], f"{label}.{name}") for name in VECTOR_FIELDS})


@dataclass(frozen=True, slots=True)
class CartesianLineGoal:
    """Straight Cartesian line goal with an explicit pose target."""

    group_name: str
    target_pose: Pose
    reference_frame: str | None = None
    target_frame: str | None = None
    step_m: float = 0.005
    step_rad: float = 0.05
    max_step_dq_rad: float = 0.15
    velocity_scale: float = 0.35
    acceleration_scale: float = 0.35
    position_tolerance_m: float = 0.004
    orientation_tolerance_rad: float = 0.08
    requested_duration_ns: int | None = None

    def __post_init__(self) -> None:
        _name(self.group_name, "group_name")
        if not isinstance(self.target_pose, Pose):
            raise CartesianGoalError("target_pose must be a forge_msgs.Pose")
        _optional_name(self.reference_frame, "reference_frame")
        _optional_name(self.target_frame, "target_frame")
        _positive(self.step_m, "step_m")
        _positive(self.step_rad, "step_rad")
        _positive(self.max_step_dq_rad, "max_step_dq_rad")
        _scale(self.velocity_scale, "velocity_scale")
        _scale(self.acceleration_scale, "acceleration_scale")
        _positive(self.position_tolerance_m, "position_tolerance_m")
        _positive(self.orientation_tolerance_rad, "orientation_tolerance_rad")
        _duration(self.requested_duration_ns, "requested_duration_ns")

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "target_pose": _pose_to_dict(self.target_pose),
            "reference_frame": self.reference_frame,
            "target_frame": self.target_frame,
            "step_m": float(self.step_m),
            "step_rad": float(self.step_rad),
            "max_step_dq_rad": float(self.max_step_dq_rad),
            "velocity_scale": float(self.velocity_scale),
            "acceleration_scale": float(self.acceleration_scale),
            "position_tolerance_m": float(self.position_tolerance_m),
            "orientation_tolerance_rad": float(self.orientation_tolerance_rad),
            "requested_duration_ns": self.requested_duration_ns,
        }

    def to_arrow(self) -> pa.Array:
        return _goal_array(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        return cls(**_line_fields(payload))

    @classmethod
    def from_arrow(cls, value: object) -> Self:
        return cls.from_dict(_payload_from_arrow(value))


@dataclass(frozen=True, slots=True)
class CartesianDeltaGoal:
    """Atomic relative Cartesian micro-motion goal for low-level primitives."""

    group_name: str
    translation_m: Vector3
    translation_frame: str = "base"
    rotation_frame: str = "tcp"
    axis_angle_rad: Vector3 | None = None
    step_m: float = 0.005
    step_rad: float = 0.05
    max_step_dq_rad: float = 0.15
    velocity_scale: float = 0.30
    acceleration_scale: float = 0.30
    position_tolerance_m: float = 0.004
    orientation_tolerance_rad: float = 0.08
    requested_duration_ns: int | None = None

    def __post_init__(self) -> None:
        _name(self.group_name, "group_name")
        if not isinstance(self.translation_m, Vector3):
            raise CartesianGoalError("translation_m must be a Vector3")
        if self.axis_angle_rad is not None and not isinstance(self.axis_angle_rad, Vector3):
            raise CartesianGoalError("axis_angle_rad must be a Vector3 or None")
        _name(self.translation_frame, "translation_frame")
        _name(self.rotation_frame, "rotation_frame")
        _positive(self.step_m, "step_m")
        _positive(self.step_rad, "step_rad")
        _positive(self.max_step_dq_rad, "max_step_dq_rad")
        _scale(self.velocity_scale, "velocity_scale")
        _scale(self.acceleration_scale, "acceleration_scale")
        _positive(self.position_tolerance_m, "position_tolerance_m")
        _positive(self.orientation_tolerance_rad, "orientation_tolerance_rad")
        _duration(self.requested_duration_ns, "requested_duration_ns")

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "translation_m": self.translation_m.to_dict(),
            "translation_frame": self.translation_frame,
            "rotation_frame": self.rotation_frame,
            "axis_angle_rad": (
                None if self.axis_angle_rad is None else self.axis_angle_rad.to_dict()
            ),
            "step_m": float(self.step_m),
            "step_rad": float(self.step_rad),
            "max_step_dq_rad": float(self.max_step_dq_rad),
            "velocity_scale": float(self.velocity_scale),
            "acceleration_scale": float(self.acceleration_scale),
            "position_tolerance_m": float(self.position_tolerance_m),
            "orientation_tolerance_rad": float(self.orientation_tolerance_rad),
            "requested_duration_ns": self.requested_duration_ns,
        }

    def to_arrow(self) -> pa.Array:
        return _goal_array(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        return cls(**_delta_fields(payload))

    @classmethod
    def from_arrow(cls, value: object) -> Self:
        return cls.from_dict(_payload_from_arrow(value))


def _line_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    optional = {
        "reference_frame",
        "target_frame",
        "step_m",
        "step_rad",
        "max_step_dq_rad",
        "velocity_scale",
        "acceleration_scale",
        "position_tolerance_m",
        "orientation_tolerance_rad",
        "requested_duration_ns",
    }
    _require_fields(payload, {"group_name", "target_pose"}, optional, "move_cartesian_line")
    return {
        "group_name": _name(payload["group_name"], "group_name"),
        "target_pose": _pose_from_mapping(payload["target_pose"]),
        "reference_frame": _optional_name(payload.get("reference_frame"), "reference_frame"),
        "target_frame": _optional_name(payload.get("target_frame"), "target_frame"),
        "step_m": payload.get("step_m", 0.005),
        "step_rad": payload.get("step_rad", 0.05),
        "max_step_dq_rad": payload.get("max_step_dq_rad", 0.15),
        "velocity_scale": payload.get("velocity_scale", 0.35),
        "acceleration_scale": payload.get("acceleration_scale", 0.35),
        "position_tolerance_m": payload.get("position_tolerance_m", 0.004),
        "orientation_tolerance_rad": payload.get("orientation_tolerance_rad", 0.08),
        "requested_duration_ns": payload.get("requested_duration_ns"),
    }


def _delta_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    optional = {
        "translation_frame",
        "rotation_frame",
        "axis_angle_rad",
        "step_m",
        "step_rad",
        "max_step_dq_rad",
        "velocity_scale",
        "acceleration_scale",
        "position_tolerance_m",
        "orientation_tolerance_rad",
        "requested_duration_ns",
    }
    _require_fields(payload, {"group_name", "translation_m"}, optional, "move_cartesian_delta")
    axis_angle = payload.get("axis_angle_rad")
    return {
        "group_name": _name(payload["group_name"], "group_name"),
        "translation_m": Vector3.from_mapping(payload["translation_m"], "translation_m"),
        "translation_frame": payload.get("translation_frame", "base"),
        "rotation_frame": payload.get("rotation_frame", "tcp"),
        "axis_angle_rad": (
            None if axis_angle is None else Vector3.from_mapping(axis_angle, "axis_angle_rad")
        ),
        "step_m": payload.get("step_m", 0.005),
        "step_rad": payload.get("step_rad", 0.05),
        "max_step_dq_rad": payload.get("max_step_dq_rad", 0.15),
        "velocity_scale": payload.get("velocity_scale", 0.30),
        "acceleration_scale": payload.get("acceleration_scale", 0.30),
        "position_tolerance_m": payload.get("position_tolerance_m", 0.004),
        "orientation_tolerance_rad": payload.get("orientation_tolerance_rad", 0.08),
        "requested_duration_ns": payload.get("requested_duration_ns"),
    }


def _require_fields(
    payload: Mapping[str, Any],
    required: set[str],
    optional: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(payload))
    unexpected = sorted(set(payload) - required - optional)
    if missing or unexpected:
        raise CartesianGoalError(
            f"{label} payload fields differ: missing={missing}, unexpected={unexpected}"
        )


def _goal_array(payload: Mapping[str, Any]) -> pa.Array:
    return pa.array([json.dumps(dict(payload), separators=(",", ":"))], type=pa.string())


def _payload_from_arrow(value: object) -> dict[str, Any]:
    if isinstance(value, pa.ChunkedArray):
        if value.num_chunks != 1:
            raise CartesianGoalError("Cartesian goal payload must be a single-row string array")
        value = value.chunk(0)
    if isinstance(value, pa.Array):
        if len(value) != 1:
            raise CartesianGoalError("Cartesian goal payload must contain exactly one row")
        text = value[0].as_py()
    elif isinstance(value, str):
        text = value
    else:
        raise CartesianGoalError("Cartesian goal payload must be a single-row string array")
    if not isinstance(text, str) or not text:
        raise CartesianGoalError("Cartesian goal payload must be a non-empty JSON string")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise CartesianGoalError(f"Cartesian goal payload is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise CartesianGoalError("Cartesian goal payload must be a JSON object")
    return payload


def _pose_to_dict(pose: Pose) -> dict[str, float]:
    return {name: float(getattr(pose, name)) for name in POSE_FIELDS}


def _pose_from_mapping(value: object) -> Pose:
    if not isinstance(value, Mapping) or set(value) != set(POSE_FIELDS):
        raise CartesianGoalError("target_pose must contain exactly x, y, z, qx, qy, qz, qw")
    return Pose(**{name: _finite(value[name], f"target_pose.{name}") for name in POSE_FIELDS})


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CartesianGoalError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise CartesianGoalError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise CartesianGoalError(f"{name} must be positive")
    return result


def _scale(value: object, name: str) -> float:
    result = _finite(value, name)
    if not 0.0 < result <= 1.0:
        raise CartesianGoalError(f"{name} must be in the interval (0, 1]")
    return result


def _name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CartesianGoalError(f"{name} must be a non-empty string")
    return value


def _optional_name(value: object, name: str) -> str | None:
    return None if value is None else _name(value, name)


def _duration(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise CartesianGoalError(f"{name} must be an integer number of nanoseconds")
    if value < 0:
        raise CartesianGoalError(f"{name} must be non-negative")
    return value


__all__ = [
    "CartesianDeltaGoal",
    "CartesianGoalError",
    "CartesianLineGoal",
    "GoalKind",
    "GoalStatus",
    "MotionServerOutput",
    "Vector3",
]
