from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from forge_msgs import MoveJointsGoal, MovePoseGoal, Pose

from .config import MotionGroupConfig, MotionServerConfig
from .kinematics import START_LIMIT_TOLERANCE_RAD, CartesianLineOutcome, MotionKinematics
from .state_cache import JointStateSnapshot
from .trajectory import (
    PlannedTrajectory,
    TrajectoryGenerationError,
    plan_quintic_trajectory,
    plan_waypoint_quintic_trajectory,
)


class PlanningFailure(RuntimeError):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True, slots=True)
class PlannedMotion:
    target_positions: tuple[float, ...]
    target_pose: Pose | None
    trajectory: PlannedTrajectory


@dataclass(frozen=True, slots=True)
class CartesianPlanRequest:
    """One resolved straight Cartesian segment request in the group base frame."""

    target_matrix: np.ndarray
    target_pose: Pose | None
    step_m: float
    step_rad: float
    max_step_dq_rad: float
    velocity_scale: float
    acceleration_scale: float
    position_tolerance_m: float
    orientation_tolerance_rad: float
    requested_duration_ns: int | None = None


class MotionPlanner(Protocol):
    def plan_joints(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        goal: MoveJointsGoal,
    ) -> PlannedMotion: ...

    def plan_pose(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        goal: MovePoseGoal,
    ) -> PlannedMotion: ...

    def plan_cartesian(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        request: CartesianPlanRequest,
    ) -> PlannedMotion: ...


class KinematicPlanner:
    """Deterministic IK plus synchronized quintic joint-space planning."""

    def __init__(self, config: MotionServerConfig, kinematics: MotionKinematics) -> None:
        self.config = config
        self.kinematics = kinematics

    def plan_joints(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        goal: MoveJointsGoal,
    ) -> PlannedMotion:
        target = tuple(goal.positions)
        try:
            self.kinematics.validate_positions(group.name, target)
        except (TypeError, ValueError) as error:
            raise PlanningFailure("JOINT_LIMIT_VIOLATION", str(error)) from error
        return PlannedMotion(
            target_positions=target,
            target_pose=None,
            trajectory=self._trajectory(group, state, target, goal),
        )

    def plan_pose(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        goal: MovePoseGoal,
    ) -> PlannedMotion:
        position_tolerance = (
            group.final_position_tolerance_m
            if goal.position_tolerance_m is None
            else goal.position_tolerance_m
        )
        orientation_tolerance = (
            group.final_orientation_tolerance_rad
            if goal.orientation_tolerance_rad is None
            else goal.orientation_tolerance_rad
        )
        try:
            seed = self.kinematics.clamp_seed(
                group.name, state.positions, START_LIMIT_TOLERANCE_RAD
            )
        except (TypeError, ValueError) as error:
            raise PlanningFailure("JOINT_LIMIT_VIOLATION", str(error)) from error
        try:
            outcome = self.kinematics.inverse(
                group.name,
                goal.target_pose,
                seed,
                self.config.planning_timeout_ns,
                position_tolerance,
                orientation_tolerance,
            )
        except (FloatingPointError, TypeError, ValueError) as error:
            raise PlanningFailure("IK_FAILED", str(error)) from error
        if outcome.positions is None:
            code = "IK_TIMED_OUT" if outcome.status == "TIMED_OUT" else "IK_FAILED"
            raise PlanningFailure(code, f"{outcome.status}: {outcome.message}")
        try:
            self.kinematics.validate_positions(group.name, outcome.positions)
        except (TypeError, ValueError) as error:
            raise PlanningFailure("JOINT_LIMIT_VIOLATION", str(error)) from error
        return PlannedMotion(
            target_positions=outcome.positions,
            target_pose=goal.target_pose,
            trajectory=self._trajectory(group, state, outcome.positions, goal),
        )

    def plan_cartesian(
        self,
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        request: CartesianPlanRequest,
    ) -> PlannedMotion:
        """Plan a straight Cartesian segment and keep its dense joint waypoints."""
        try:
            seed = self.kinematics.clamp_seed(
                group.name, state.positions, START_LIMIT_TOLERANCE_RAD
            )
        except (TypeError, ValueError) as error:
            raise PlanningFailure("JOINT_LIMIT_VIOLATION", str(error)) from error
        try:
            outcome = self.kinematics.plan_line(
                group.name,
                seed,
                request.target_matrix,
                step_m=request.step_m,
                step_rad=request.step_rad,
                max_step_dq_rad=request.max_step_dq_rad,
                position_tolerance_m=request.position_tolerance_m,
                orientation_tolerance_rad=request.orientation_tolerance_rad,
                timeout_ns=self.config.planning_timeout_ns,
            )
        except (FloatingPointError, TypeError, ValueError) as error:
            raise PlanningFailure("IK_FAILED", str(error)) from error
        if not outcome.ok:
            code, message = self._cartesian_failure(request, outcome)
            raise PlanningFailure(code, message)
        waypoints = outcome.waypoints
        if len(waypoints) < 2:
            raise PlanningFailure(
                "PLANNING_FAILED", "Cartesian line planning returned an incomplete path"
            )
        if any(
            abs(measured - planned) > 1e-12
            for measured, planned in zip(state.positions, waypoints[0], strict=True)
        ):
            # Start exactly where the robot is; the clamped seed is only an IK seed.
            waypoints = (tuple(state.positions), *waypoints[1:])
        try:
            trajectory = plan_waypoint_quintic_trajectory(
                joint_names=group.joint_names,
                waypoints_q=waypoints,
                max_velocity=group.max_velocity,
                max_acceleration=group.max_acceleration,
                velocity_scale=request.velocity_scale,
                acceleration_scale=request.acceleration_scale,
                sample_period_ns=group.trajectory_sample_period_ns,
                requested_duration_ns=request.requested_duration_ns,
                max_points=group.max_trajectory_points,
            )
        except TrajectoryGenerationError as error:
            raise PlanningFailure("TRAJECTORY_GENERATION_FAILED", str(error)) from error
        return PlannedMotion(
            target_positions=waypoints[-1],
            target_pose=request.target_pose,
            trajectory=trajectory,
        )

    @staticmethod
    def _cartesian_failure(
        request: CartesianPlanRequest, outcome: CartesianLineOutcome
    ) -> tuple[str, str]:
        error_code = outcome.error_code or "PLANNING_FAILED"
        fraction = outcome.failed_fraction
        progress = "" if fraction is None else f" at {fraction:.0%} of the line"
        if error_code == "JOINT_JUMP_DETECTED":
            return (
                "PLANNING_FAILED",
                f"JOINT_JUMP_DETECTED: maximum joint step {outcome.max_step_dq_rad:.6f} rad "
                f"exceeds {request.max_step_dq_rad:.6f} rad{progress}",
            )
        if error_code == "LIMIT_VIOLATION":
            return ("JOINT_LIMIT_VIOLATION", f"Cartesian line left the URDF limits{progress}")
        return ("IK_FAILED", f"{error_code}: straight-line IK failed{progress}")

    @staticmethod
    def _trajectory(
        group: MotionGroupConfig,
        state: JointStateSnapshot,
        target: tuple[float, ...],
        goal: MoveJointsGoal | MovePoseGoal,
    ) -> PlannedTrajectory:
        try:
            trajectory = plan_quintic_trajectory(
                joint_names=group.joint_names,
                start_positions=state.positions,
                target_positions=target,
                max_velocity=group.max_velocity,
                max_acceleration=group.max_acceleration,
                velocity_scale=goal.velocity_scale,
                acceleration_scale=goal.acceleration_scale,
                sample_period_ns=group.trajectory_sample_period_ns,
                requested_duration_ns=goal.requested_duration_ns,
                max_points=group.max_trajectory_points,
            )
        except TrajectoryGenerationError as error:
            raise PlanningFailure("TRAJECTORY_GENERATION_FAILED", str(error)) from error
        return trajectory


__all__ = [
    "CartesianPlanRequest",
    "KinematicPlanner",
    "MotionPlanner",
    "PlannedMotion",
    "PlanningFailure",
]
