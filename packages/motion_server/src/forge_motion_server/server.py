from __future__ import annotations

import contextlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

from forge_msgs import (
    FollowJointTrajectoryFeedback,
    FollowJointTrajectoryGoal,
    FollowJointTrajectoryResult,
    JointState,
    MoveJointsFeedback,
    MoveJointsGoal,
    MoveJointsResult,
    MovePoseFeedback,
    MovePoseGoal,
    MovePoseResult,
    Pose,
)

from .config import MotionGroupConfig, MotionServerConfig
from .kinematics import (
    MotionKinematics,
    compose_delta_transform,
    matrix_to_pose,
    pose_error,
    pose_to_matrix,
)
from .models import (
    CartesianDeltaGoal,
    CartesianLineGoal,
    GoalKind,
    GoalStatus,
    MotionServerOutput,
)
from .planner import (
    CartesianPlanRequest,
    KinematicPlanner,
    MotionPlanner,
    PlannedMotion,
    PlanningFailure,
)
from .state_cache import JointStateCache, JointStateSnapshot

ExecutionState = Literal["EXECUTING", "CANCELING", "SETTLING"]

ParentGoal = MoveJointsGoal | MovePoseGoal | CartesianLineGoal | CartesianDeltaGoal

BASE_FRAME_ALIASES = ("base",)
TOOL_FRAME_ALIASES = ("tcp",)


@dataclass(slots=True)
class _ActiveGoal:
    kind: GoalKind
    goal_id: str
    goal: ParentGoal
    group: MotionGroupConfig
    target_positions: tuple[float, ...]
    target_pose: Pose | None
    child_goal_id: str
    started_ns: int
    trajectory_duration_ns: int
    position_tolerance_m: float | None = None
    orientation_tolerance_rad: float | None = None
    state: ExecutionState = "EXECUTING"
    cancel_requested_ns: int | None = None
    last_cancel_sent_ns: int | None = None
    cancel_error_code: str | None = None
    cancel_message: str | None = None
    cancel_goal_status: GoalStatus | None = None
    settling_started_ns: int | None = None


class MotionServer:
    """Deterministic multi-group motion orchestration core without Dora dependencies.

    Each configured group owns one independent execution slot. A second goal for a
    group that is already executing, or for a group that shares joints with an
    executing group, is rejected with ``BUSY``; otherwise groups run concurrently.
    """

    def __init__(
        self,
        config: MotionServerConfig,
        kinematics: MotionKinematics,
        planner: MotionPlanner | None = None,
    ) -> None:
        self.config = config
        self.kinematics = kinematics
        self.planner = planner or KinematicPlanner(config, kinematics)
        self.state_cache = JointStateCache()
        self._active_goals: dict[str, _ActiveGoal] = {}
        self._by_child_goal_id: dict[str, str] = {}
        self._result_cache: OrderedDict[tuple[GoalKind, str], MotionServerOutput] = OrderedDict()
        self._last_now_ns: int | None = None
        self._child_sequence = 0

    @property
    def active_goal_id(self) -> str | None:
        """Return the sole active parent goal ID, or ``None`` when ambiguous."""
        if len(self._active_goals) != 1:
            return None
        return next(iter(self._active_goals.values())).goal_id

    @property
    def active_goal_ids(self) -> dict[str, str]:
        """Return the active parent goal ID of every executing group."""
        return {
            group_name: active.goal_id for group_name, active in self._active_goals.items()
        }

    @property
    def active_child_goal_id(self) -> str | None:
        """Return the sole active child trajectory ID, or ``None`` when ambiguous."""
        if len(self._active_goals) != 1:
            return None
        return next(iter(self._active_goals.values())).child_goal_id

    def update_joint_state(self, state: JointState, now_ns: int) -> None:
        self._validate_now(now_ns)
        names = tuple(state.name)
        if len(set(names)) != len(names):
            raise ValueError("JointState names must be unique")
        self.state_cache.update(state, now_ns)
        update_kinematics = getattr(self.kinematics, "update_joint_state", None)
        if callable(update_kinematics):
            # Kinematic backends keep their own interpolated tree history for the
            # stationary-window gate; a minimal test double simply omits it.
            update_kinematics(state, now_ns)

    def accept_move_joints(
        self, goal_id: str, goal: MoveJointsGoal, now_ns: int
    ) -> MotionServerOutput | None:
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        handled, response = self._existing_goal_response("move_joints", goal_id, goal.group_name)
        if handled:
            return response
        group = self.config.groups.get(goal.group_name)
        if group is None:
            return self._reject(
                "move_joints", goal_id, "INVALID_GROUP", f"unknown group {goal.group_name!r}"
            )
        if tuple(goal.joint_names) != group.joint_names:
            return self._reject(
                "move_joints",
                goal_id,
                "INVALID_JOINTS",
                "joint_names must exactly match the configured complete group order",
            )
        snapshot = self._fresh_snapshot(group, now_ns)
        if snapshot is None:
            return self._reject(
                "move_joints",
                goal_id,
                "NO_FRESH_ROBOT_STATE",
                "fresh complete JointState feedback is required",
            )
        moving = self._moving_joints(group, snapshot)
        if moving:
            return self._reject(
                "move_joints",
                goal_id,
                "PLANNING_FAILED",
                f"current state exceeds start velocity tolerance for joints: {moving}",
            )
        try:
            planned = self.planner.plan_joints(group, snapshot, goal)
        except PlanningFailure as error:
            return self._reject("move_joints", goal_id, error.error_code, str(error))
        return self._start_execution(
            kind="move_joints",
            goal_id=goal_id,
            goal=goal,
            group=group,
            snapshot=snapshot,
            planned=planned,
            now_ns=now_ns,
        )

    def accept_move_pose(
        self, goal_id: str, goal: MovePoseGoal, now_ns: int
    ) -> MotionServerOutput | None:
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        handled, response = self._existing_goal_response("move_pose", goal_id, goal.group_name)
        if handled:
            return response
        group = self.config.groups.get(goal.group_name)
        if group is None:
            return self._reject(
                "move_pose", goal_id, "INVALID_GROUP", f"unknown group {goal.group_name!r}"
            )
        if goal.reference_frame != group.base_frame or goal.target_frame != group.tip_frame:
            return self._reject(
                "move_pose",
                goal_id,
                "INVALID_FRAME",
                f"expected {group.base_frame!r} -> {group.tip_frame!r}",
            )
        if goal.position_tolerance_m == 0.0 or goal.orientation_tolerance_rad == 0.0:
            return self._reject(
                "move_pose",
                goal_id,
                "INVALID_GOAL",
                "Cartesian position and orientation tolerances must be positive",
            )
        try:
            pose_to_matrix(goal.target_pose)
        except (TypeError, ValueError) as error:
            return self._reject("move_pose", goal_id, "INVALID_GOAL", str(error))
        snapshot = self._fresh_snapshot(group, now_ns)
        if snapshot is None:
            return self._reject(
                "move_pose",
                goal_id,
                "NO_FRESH_ROBOT_STATE",
                "fresh complete JointState feedback is required",
            )
        moving = self._moving_joints(group, snapshot)
        if moving:
            return self._reject(
                "move_pose",
                goal_id,
                "PLANNING_FAILED",
                f"current state exceeds start velocity tolerance for joints: {moving}",
            )
        try:
            planned = self.planner.plan_pose(group, snapshot, goal)
        except PlanningFailure as error:
            return self._reject("move_pose", goal_id, error.error_code, str(error))
        return self._start_execution(
            kind="move_pose",
            goal_id=goal_id,
            goal=goal,
            group=group,
            snapshot=snapshot,
            planned=planned,
            now_ns=now_ns,
        )

    def accept_move_cartesian_line(
        self, goal_id: str, goal: CartesianLineGoal, now_ns: int
    ) -> MotionServerOutput | None:
        """Execute one straight Cartesian line through the shared line planner."""
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        handled, response = self._existing_goal_response(
            "move_cartesian_line", goal_id, goal.group_name
        )
        if handled:
            return response
        group = self.config.groups.get(goal.group_name)
        if group is None:
            return self._reject(
                "move_cartesian_line",
                goal_id,
                "INVALID_GROUP",
                f"unknown group {goal.group_name!r}",
            )
        reference_frame = group.base_frame if goal.reference_frame is None else goal.reference_frame
        target_frame = group.tip_frame if goal.target_frame is None else goal.target_frame
        if reference_frame != group.base_frame or target_frame != group.tip_frame:
            return self._reject(
                "move_cartesian_line",
                goal_id,
                "INVALID_FRAME",
                f"expected {group.base_frame!r} -> {group.tip_frame!r}",
            )
        try:
            target_matrix = pose_to_matrix(goal.target_pose)
        except (TypeError, ValueError) as error:
            return self._reject("move_cartesian_line", goal_id, "INVALID_GOAL", str(error))
        snapshot = self._fresh_snapshot(group, now_ns)
        if snapshot is None:
            return self._reject(
                "move_cartesian_line",
                goal_id,
                "NO_FRESH_ROBOT_STATE",
                "fresh complete JointState feedback is required",
            )
        moving = self._moving_joints(group, snapshot)
        if moving:
            return self._reject(
                "move_cartesian_line",
                goal_id,
                "PLANNING_FAILED",
                f"current state exceeds start velocity tolerance for joints: {moving}",
            )
        request = CartesianPlanRequest(
            target_matrix=target_matrix,
            target_pose=goal.target_pose,
            step_m=goal.step_m,
            step_rad=goal.step_rad,
            max_step_dq_rad=goal.max_step_dq_rad,
            velocity_scale=goal.velocity_scale,
            acceleration_scale=goal.acceleration_scale,
            position_tolerance_m=goal.position_tolerance_m,
            orientation_tolerance_rad=goal.orientation_tolerance_rad,
            requested_duration_ns=goal.requested_duration_ns,
        )
        try:
            planned = self.planner.plan_cartesian(group, snapshot, request)
        except PlanningFailure as error:
            return self._reject("move_cartesian_line", goal_id, error.error_code, str(error))
        return self._start_execution(
            kind="move_cartesian_line",
            goal_id=goal_id,
            goal=goal,
            group=group,
            snapshot=snapshot,
            planned=planned,
            now_ns=now_ns,
        )

    def accept_move_cartesian_delta(
        self, goal_id: str, goal: CartesianDeltaGoal, now_ns: int
    ) -> MotionServerOutput | None:
        """Execute one atomic relative Cartesian micro-motion.

        The measured start transform is composed with the requested delta while
        the group execution slot is held, so no other motion can slip between
        measuring the start pose and planning the straight line.
        """
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        handled, response = self._existing_goal_response(
            "move_cartesian_delta", goal_id, goal.group_name
        )
        if handled:
            return response
        group = self.config.groups.get(goal.group_name)
        if group is None:
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "INVALID_GROUP",
                f"unknown group {goal.group_name!r}",
            )
        translation_in_base = self._delta_frame_in_base(goal.translation_frame, group)
        rotation_in_base = self._delta_frame_in_base(goal.rotation_frame, group)
        if translation_in_base is None or rotation_in_base is None:
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "INVALID_FRAME",
                f"frames must be 'base', {group.base_frame!r}, 'tcp' or "
                f"{group.tip_frame!r}: translation_frame={goal.translation_frame!r}, "
                f"rotation_frame={goal.rotation_frame!r}",
            )
        snapshot = self._fresh_snapshot(group, now_ns)
        if snapshot is None:
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "NO_FRESH_ROBOT_STATE",
                "fresh complete JointState feedback is required",
            )
        moving = self._moving_joints(group, snapshot)
        if moving:
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "PLANNING_FAILED",
                f"current state exceeds start velocity tolerance for joints: {moving}",
            )
        if not self._stationary_window_holds(group, now_ns):
            # No single-sample fallback: an atomic delta is admitted only on a
            # continuous stationary window, never on one instantaneous reading.
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "PLANNING_FAILED",
                self._stationary_window_message(group, now_ns),
            )
        rotation_vector = (
            (0.0, 0.0, 0.0)
            if goal.axis_angle_rad is None
            else goal.axis_angle_rad.as_tuple()
        )
        try:
            start_matrix = self.kinematics.forward_matrix(group.name, snapshot.positions)
            target_matrix = compose_delta_transform(
                start_matrix,
                goal.translation_m.as_tuple(),
                rotation_vector,
                translation_in_base=translation_in_base,
                rotation_in_base=rotation_in_base,
            )
            target_pose = matrix_to_pose(target_matrix)
        except (FloatingPointError, TypeError, ValueError) as error:
            return self._reject(
                "move_cartesian_delta",
                goal_id,
                "INTERNAL_ERROR",
                f"failed to compose relative Cartesian delta: {error}",
            )
        request = CartesianPlanRequest(
            target_matrix=target_matrix,
            target_pose=target_pose,
            step_m=goal.step_m,
            step_rad=goal.step_rad,
            max_step_dq_rad=goal.max_step_dq_rad,
            velocity_scale=goal.velocity_scale,
            acceleration_scale=goal.acceleration_scale,
            position_tolerance_m=goal.position_tolerance_m,
            orientation_tolerance_rad=goal.orientation_tolerance_rad,
            requested_duration_ns=goal.requested_duration_ns,
        )
        try:
            planned = self.planner.plan_cartesian(group, snapshot, request)
        except PlanningFailure as error:
            return self._reject("move_cartesian_delta", goal_id, error.error_code, str(error))
        return self._start_execution(
            kind="move_cartesian_delta",
            goal_id=goal_id,
            goal=goal,
            group=group,
            snapshot=snapshot,
            planned=planned,
            now_ns=now_ns,
        )

    def reject_invalid_goal(
        self, kind: GoalKind, goal_id: str, message: str, now_ns: int
    ) -> MotionServerOutput | None:
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        cached = self._cached(kind, goal_id)
        if cached is not None:
            return cached
        if self._active_goal(goal_id) is not None:
            return None
        return self._reject(kind, goal_id, "INVALID_GOAL", message)

    def cancel_goal(self, kind: GoalKind, goal_id: str, now_ns: int) -> MotionServerOutput | None:
        self._validate_goal_id(goal_id)
        self._validate_now(now_ns)
        cached = self._cached(kind, goal_id)
        if cached is not None:
            return cached
        active = self._active_goal(goal_id)
        if active is None or active.kind != kind:
            return None
        if active.state == "CANCELING":
            return None
        if active.state == "SETTLING":
            snapshot = self._fresh_snapshot(active.group, now_ns)
            return self._finish(
                active,
                "CANCELED",
                "goal canceled while validating final state",
                "canceled",
                now_ns,
                snapshot=snapshot,
            )
        return self._begin_child_cancel(
            active,
            now_ns,
            error_code="CANCELED",
            message="goal canceled by client",
            goal_status="canceled",
        )

    def handle_trajectory_feedback(
        self,
        child_goal_id: str,
        feedback: FollowJointTrajectoryFeedback,
        now_ns: int,
    ) -> MotionServerOutput | None:
        self._validate_now(now_ns)
        active = self._active_for_child(child_goal_id)
        if active is None:
            return None
        if active.state != "EXECUTING":
            return None
        snapshot = self._fresh_snapshot(active.group, now_ns)
        elapsed_ns = max(0, now_ns - active.started_ns)
        progress = min(1.0, feedback.elapsed_ns / max(1, feedback.duration_ns))
        if active.kind == "move_joints":
            actual = tuple(feedback.actual.positions)
            return MotionServerOutput(
                parent_kind=active.kind,
                parent_goal_id=active.goal_id,
                group_name=active.group.name,
                move_joints_feedback=self._joints_feedback(
                    active,
                    actual,
                    elapsed_ns,
                    phase="EXECUTING",
                    progress=progress,
                    message="controller is executing trajectory",
                ),
            )
        actual_pose = None
        position_residual = None
        orientation_residual = None
        if snapshot is not None and active.target_pose is not None:
            try:
                actual_pose = self.kinematics.forward(active.group.name, snapshot.positions)
                position_residual, orientation_residual = pose_error(
                    actual_pose, active.target_pose
                )
            except (FloatingPointError, TypeError, ValueError):
                actual_pose = None
        return MotionServerOutput(
            parent_kind=active.kind,
            parent_goal_id=active.goal_id,
            group_name=active.group.name,
            move_pose_feedback=MovePoseFeedback(
                phase="EXECUTING",
                progress=progress,
                elapsed_ns=elapsed_ns,
                estimated_duration_ns=active.trajectory_duration_ns,
                actual_pose=actual_pose,
                position_error_m=position_residual,
                orientation_error_rad=orientation_residual,
                message="controller is executing trajectory",
            ),
        )

    def handle_trajectory_result(
        self,
        child_goal_id: str,
        child_status: GoalStatus,
        result: FollowJointTrajectoryResult,
        now_ns: int,
    ) -> MotionServerOutput | None:
        self._validate_now(now_ns)
        active = self._active_for_child(child_goal_id)
        if active is None:
            return None
        if child_status == "canceled" and result.error_code == "CANCELED":
            if active.state == "CANCELING":
                assert active.cancel_error_code is not None
                assert active.cancel_message is not None
                assert active.cancel_goal_status is not None
                snapshot = self._fresh_snapshot(active.group, now_ns)
                return self._finish(
                    active,
                    active.cancel_error_code,
                    active.cancel_message,
                    active.cancel_goal_status,
                    now_ns,
                    snapshot=snapshot,
                )
            return self._finish(
                active,
                "TRAJECTORY_EXECUTION_FAILED",
                "child trajectory canceled without a parent cancel request",
                "aborted",
                now_ns,
            )
        if child_status != "succeeded" or result.error_code != "SUCCESS":
            rejected_codes = {"BUSY", "INVALID_GOAL", "INVALID_JOINTS", "START_STATE_MISMATCH"}
            code = (
                "TRAJECTORY_REJECTED"
                if result.error_code in rejected_codes
                else "TRAJECTORY_EXECUTION_FAILED"
            )
            return self._finish(
                active,
                code,
                f"child trajectory {result.error_code}: {result.message}",
                "aborted",
                now_ns,
            )
        if active.state == "CANCELING" and active.cancel_goal_status == "aborted":
            assert active.cancel_error_code is not None
            assert active.cancel_message is not None
            snapshot = self._fresh_snapshot(active.group, now_ns)
            return self._finish(
                active,
                active.cancel_error_code,
                active.cancel_message,
                "aborted",
                now_ns,
                snapshot=snapshot,
            )
        active.state = "SETTLING"
        active.settling_started_ns = now_ns
        completed = self._try_complete_success(active, now_ns, final_attempt=False)
        return completed if completed is not None else self._settling_feedback(active, now_ns)

    def tick(self, now_ns: int) -> MotionServerOutput | None:
        """Return the first periodic output; see :meth:`tick_all` for every group."""
        outputs = self.tick_all(now_ns)
        return outputs[0] if outputs else None

    def tick_all(self, now_ns: int) -> list[MotionServerOutput]:
        """Advance every active group and return one output per progressing goal."""
        self._validate_now(now_ns)
        outputs: list[MotionServerOutput] = []
        for active in list(self._active_goals.values()):
            output = self._tick_goal(active, now_ns)
            if output is not None:
                outputs.append(output)
        return outputs

    def _tick_goal(self, active: _ActiveGoal, now_ns: int) -> MotionServerOutput | None:
        if active.state == "EXECUTING":
            deadline_ns = (
                active.started_ns
                + active.trajectory_duration_ns
                + self.config.execution_timeout_margin_ns
            )
            if now_ns > deadline_ns:
                return self._begin_child_cancel(
                    active,
                    now_ns,
                    error_code="TRAJECTORY_EXECUTION_FAILED",
                    message="child trajectory execution timed out",
                    goal_status="aborted",
                )
            return None
        if active.state == "CANCELING":
            assert active.cancel_requested_ns is not None
            if now_ns - active.cancel_requested_ns > self.config.child_cancel_timeout_ns:
                return self._finish(
                    active,
                    "TRAJECTORY_EXECUTION_FAILED",
                    "timed out waiting for child trajectory cancellation",
                    "aborted",
                    now_ns,
                )
            assert active.last_cancel_sent_ns is not None
            if now_ns - active.last_cancel_sent_ns >= self.config.child_cancel_retry_ns:
                active.last_cancel_sent_ns = now_ns
                return MotionServerOutput(
                    group_name=active.group.name,
                    child_cancel_goal_id=active.child_goal_id,
                )
            return None
        assert active.settling_started_ns is not None
        final_attempt = now_ns - active.settling_started_ns >= self.config.final_state_timeout_ns
        return self._try_complete_success(active, now_ns, final_attempt=final_attempt)

    def _begin_child_cancel(
        self,
        active: _ActiveGoal,
        now_ns: int,
        *,
        error_code: str,
        message: str,
        goal_status: GoalStatus,
    ) -> MotionServerOutput:
        active.state = "CANCELING"
        active.cancel_requested_ns = now_ns
        active.last_cancel_sent_ns = now_ns
        active.cancel_error_code = error_code
        active.cancel_message = message
        active.cancel_goal_status = goal_status
        return MotionServerOutput(
            group_name=active.group.name,
            child_cancel_goal_id=active.child_goal_id,
        )

    def _try_complete_success(
        self,
        active: _ActiveGoal,
        now_ns: int,
        *,
        final_attempt: bool,
    ) -> MotionServerOutput | None:
        snapshot = self._fresh_snapshot(active.group, now_ns)
        if snapshot is None:
            if not final_attempt:
                return None
            return self._finish(
                active,
                "TRAJECTORY_EXECUTION_FAILED",
                "child succeeded but no fresh final JointState arrived",
                "aborted",
                now_ns,
            )
        errors = tuple(
            target - actual
            for target, actual in zip(active.target_positions, snapshot.positions, strict=True)
        )
        if active.kind == "move_joints":
            if all(abs(error) <= active.group.final_joint_tolerance for error in errors):
                return self._finish(
                    active,
                    "SUCCESS",
                    "joint target reached",
                    "succeeded",
                    now_ns,
                    snapshot=snapshot,
                )
            if not final_attempt:
                return None
            return self._finish(
                active,
                "FINAL_JOINT_TOLERANCE_VIOLATED",
                "final joint position tolerance was violated",
                "aborted",
                now_ns,
                snapshot=snapshot,
            )
        assert active.target_pose is not None
        try:
            actual_pose = self.kinematics.forward(active.group.name, snapshot.positions)
            position_residual, orientation_residual = pose_error(actual_pose, active.target_pose)
        except (FloatingPointError, TypeError, ValueError) as error:
            return self._finish(
                active,
                "INTERNAL_ERROR",
                f"failed to evaluate final FK: {error}",
                "aborted",
                now_ns,
                snapshot=snapshot,
            )
        position_tolerance = (
            active.group.final_position_tolerance_m
            if active.position_tolerance_m is None
            else active.position_tolerance_m
        )
        orientation_tolerance = (
            active.group.final_orientation_tolerance_rad
            if active.orientation_tolerance_rad is None
            else active.orientation_tolerance_rad
        )
        residual = (position_residual, orientation_residual)
        if (
            position_residual <= position_tolerance
            and orientation_residual <= orientation_tolerance
        ):
            return self._finish(
                active,
                "SUCCESS",
                "pose target reached",
                "succeeded",
                now_ns,
                snapshot=snapshot,
                final_pose=actual_pose,
                pose_residual=residual,
            )
        if not final_attempt:
            return None
        return self._finish(
            active,
            "FINAL_POSE_TOLERANCE_VIOLATED",
            "final Cartesian pose tolerance was violated",
            "aborted",
            now_ns,
            snapshot=snapshot,
            final_pose=actual_pose,
            pose_residual=residual,
        )

    def _settling_feedback(self, active: _ActiveGoal, now_ns: int) -> MotionServerOutput:
        snapshot = self._fresh_snapshot(active.group, now_ns)
        elapsed_ns = max(0, now_ns - active.started_ns)
        if active.kind == "move_joints":
            actual = [] if snapshot is None else list(snapshot.positions)
            errors = (
                []
                if snapshot is None
                else [
                    target - value
                    for target, value in zip(
                        active.target_positions, snapshot.positions, strict=True
                    )
                ]
            )
            return MotionServerOutput(
                parent_kind=active.kind,
                parent_goal_id=active.goal_id,
                group_name=active.group.name,
                move_joints_feedback=MoveJointsFeedback(
                    phase="SETTLING",
                    progress=1.0,
                    elapsed_ns=elapsed_ns,
                    estimated_duration_ns=active.trajectory_duration_ns,
                    joint_names=list(active.group.joint_names),
                    actual_positions=actual,
                    target_positions=list(active.target_positions),
                    position_errors=errors,
                    message="waiting for final robot state",
                ),
            )
        actual_pose = None
        position_residual = None
        orientation_residual = None
        if snapshot is not None and active.target_pose is not None:
            with contextlib.suppress(FloatingPointError, TypeError, ValueError):
                actual_pose = self.kinematics.forward(active.group.name, snapshot.positions)
                position_residual, orientation_residual = pose_error(
                    actual_pose, active.target_pose
                )
        return MotionServerOutput(
            parent_kind=active.kind,
            parent_goal_id=active.goal_id,
            group_name=active.group.name,
            move_pose_feedback=MovePoseFeedback(
                phase="SETTLING",
                progress=1.0,
                elapsed_ns=elapsed_ns,
                estimated_duration_ns=active.trajectory_duration_ns,
                actual_pose=actual_pose,
                position_error_m=position_residual,
                orientation_error_rad=orientation_residual,
                message="waiting for final robot state",
            ),
        )

    def _start_execution(
        self,
        *,
        kind: GoalKind,
        goal_id: str,
        goal: ParentGoal,
        group: MotionGroupConfig,
        snapshot: JointStateSnapshot,
        planned: PlannedMotion,
        now_ns: int,
    ) -> MotionServerOutput:
        self._child_sequence += 1
        child_goal_id = f"{goal_id}/trajectory/{self._child_sequence}"
        position_tolerance, orientation_tolerance = self._completion_tolerances(group, goal)
        active = _ActiveGoal(
            kind=kind,
            goal_id=goal_id,
            goal=goal,
            group=group,
            target_positions=planned.target_positions,
            target_pose=planned.target_pose,
            child_goal_id=child_goal_id,
            started_ns=now_ns,
            trajectory_duration_ns=planned.trajectory.duration_ns,
            position_tolerance_m=position_tolerance,
            orientation_tolerance_rad=orientation_tolerance,
        )
        self._active_goals[group.name] = active
        self._by_child_goal_id[child_goal_id] = group.name
        child_goal = FollowJointTrajectoryGoal(
            trajectory=planned.trajectory.trajectory,
            path_tolerance=[],
            goal_tolerance=[],
            goal_time_tolerance_ns=None,
        )
        if kind == "move_joints":
            return MotionServerOutput(
                parent_kind=kind,
                parent_goal_id=goal_id,
                group_name=group.name,
                child_goal_id=child_goal_id,
                child_goal=child_goal,
                move_joints_feedback=self._joints_feedback(
                    active,
                    snapshot.positions,
                    0,
                    phase="WAITING_FOR_CONTROLLER",
                    progress=0.0,
                    message="trajectory generated and sent to controller",
                ),
            )
        return MotionServerOutput(
            parent_kind=kind,
            parent_goal_id=goal_id,
            group_name=group.name,
            child_goal_id=child_goal_id,
            child_goal=child_goal,
            move_pose_feedback=MovePoseFeedback(
                phase="WAITING_FOR_CONTROLLER",
                progress=0.0,
                elapsed_ns=0,
                estimated_duration_ns=planned.trajectory.duration_ns,
                actual_pose=None,
                position_error_m=None,
                orientation_error_rad=None,
                message="IK solved; trajectory sent to controller",
            ),
        )

    @staticmethod
    def _completion_tolerances(
        group: MotionGroupConfig, goal: ParentGoal
    ) -> tuple[float | None, float | None]:
        if isinstance(goal, MoveJointsGoal):
            return None, None
        position = goal.position_tolerance_m
        orientation = goal.orientation_tolerance_rad
        return (
            group.final_position_tolerance_m if position is None else position,
            group.final_orientation_tolerance_rad if orientation is None else orientation,
        )

    def _finish(
        self,
        active: _ActiveGoal,
        error_code: str,
        message: str,
        goal_status: GoalStatus,
        now_ns: int,
        *,
        snapshot: JointStateSnapshot | None = None,
        final_pose: Pose | None = None,
        pose_residual: tuple[float, float] | None = None,
    ) -> MotionServerOutput:
        elapsed_ns = max(0, now_ns - active.started_ns)
        if active.kind == "move_joints":
            positions = [] if snapshot is None else list(snapshot.positions)
            errors = (
                []
                if snapshot is None
                else [
                    target - actual
                    for target, actual in zip(
                        active.target_positions, snapshot.positions, strict=True
                    )
                ]
            )
            output = MotionServerOutput(
                parent_kind=active.kind,
                parent_goal_id=active.goal_id,
                parent_goal_status=goal_status,
                group_name=active.group.name,
                move_joints_result=MoveJointsResult(
                    error_code=error_code,  # type: ignore[arg-type]
                    message=message,
                    elapsed_ns=elapsed_ns,
                    joint_names=list(active.group.joint_names) if snapshot is not None else [],
                    final_positions=positions,
                    final_position_errors=errors,
                ),
            )
        else:
            position_error = None if pose_residual is None else pose_residual[0]
            orientation_error = None if pose_residual is None else pose_residual[1]
            output = MotionServerOutput(
                parent_kind=active.kind,
                parent_goal_id=active.goal_id,
                parent_goal_status=goal_status,
                group_name=active.group.name,
                move_pose_result=MovePoseResult(
                    error_code=error_code,  # type: ignore[arg-type]
                    message=message,
                    elapsed_ns=elapsed_ns,
                    final_pose=final_pose,
                    final_position_error_m=position_error,
                    final_orientation_error_rad=orientation_error,
                    joint_names=list(active.group.joint_names) if snapshot is not None else [],
                    final_joint_positions=([] if snapshot is None else list(snapshot.positions)),
                ),
            )
        if self._active_goals.get(active.group.name) is active:
            del self._active_goals[active.group.name]
        self._by_child_goal_id.pop(active.child_goal_id, None)
        self._cache(output)
        return output

    def _joints_feedback(
        self,
        active: _ActiveGoal,
        actual_positions: tuple[float, ...],
        elapsed_ns: int,
        *,
        phase: str,
        progress: float,
        message: str,
    ) -> MoveJointsFeedback:
        return MoveJointsFeedback(
            phase=phase,  # type: ignore[arg-type]
            progress=progress,
            elapsed_ns=elapsed_ns,
            estimated_duration_ns=active.trajectory_duration_ns,
            joint_names=list(active.group.joint_names),
            actual_positions=list(actual_positions),
            target_positions=list(active.target_positions),
            position_errors=[
                target - actual
                for target, actual in zip(active.target_positions, actual_positions, strict=True)
            ],
            message=message,
        )

    def _fresh_snapshot(self, group: MotionGroupConfig, now_ns: int) -> JointStateSnapshot | None:
        try:
            return self.state_cache.snapshot(
                group.joint_names, now_ns, self.config.state_timeout_ns
            )
        except ValueError:
            return None

    @staticmethod
    def _moving_joints(group: MotionGroupConfig, snapshot: JointStateSnapshot) -> list[str]:
        return [
            name
            for name, velocity in zip(group.joint_names, snapshot.velocities, strict=True)
            if abs(velocity) > group.start_velocity_tolerance
        ]

    def _stationary_window_holds(self, group: MotionGroupConfig, now_ns: int) -> bool:
        """Require a continuous low-velocity window from cache *and* kinematic history."""

        window = group.delta_stationary_window_ns
        threshold = group.delta_stationary_max_velocity
        if not self.state_cache.is_stationary(
            group.joint_names,
            now_ns=now_ns,
            window_ns=window,
            max_abs_velocity=threshold,
            max_age_ns=self.config.state_timeout_ns,
        ):
            return False
        check_kinematics = getattr(self.kinematics, "is_stationary", None)
        if not callable(check_kinematics):
            return True
        return bool(
            check_kinematics(
                group.name,
                now_ns=now_ns,
                window_ns=window,
                max_abs_velocity=threshold,
                max_age_ns=self.config.state_timeout_ns,
            )
        )

    def _stationary_window_message(self, group: MotionGroupConfig, now_ns: int) -> str:
        moving = self.state_cache.moving_joints(
            group.joint_names,
            now_ns=now_ns,
            window_ns=group.delta_stationary_window_ns,
            max_abs_velocity=group.delta_stationary_max_velocity,
            max_age_ns=self.config.state_timeout_ns,
        )
        return (
            f"continuous stationary window is required for group {group.name!r}: "
            f"delta_stationary_window_ns={group.delta_stationary_window_ns}, "
            f"delta_stationary_max_velocity={group.delta_stationary_max_velocity} rad/s, "
            f"moving joints={list(moving)}"
        )

    @staticmethod
    def _delta_frame_in_base(value: str, group: MotionGroupConfig) -> bool | None:
        """Resolve a relative-delta frame: ``True`` for base, ``False`` for tool."""
        if value in BASE_FRAME_ALIASES or value == group.base_frame:
            return True
        if value in TOOL_FRAME_ALIASES or value == group.tip_frame:
            return False
        return None

    def _existing_goal_response(
        self,
        kind: GoalKind,
        goal_id: str,
        group_name: str,
    ) -> tuple[bool, MotionServerOutput | None]:
        cached = self._cached(kind, goal_id)
        if cached is not None:
            return True, cached
        if self._active_goal(goal_id) is not None:
            # Active duplicates and same-ID protocol conflicts never restart or terminate the goal.
            return True, None
        group = self.config.groups.get(group_name)
        if group is None:
            return False, None
        busy = self._busy_message(group)
        if busy is None:
            return False, None
        return True, self._reject(kind, goal_id, "BUSY", busy)

    def _busy_message(self, group: MotionGroupConfig) -> str | None:
        """Return why ``group`` cannot start now, or ``None`` when it is free."""
        if group.name in self._active_goals:
            return f"motion group {group.name!r} already has an active goal"
        if not self.config.use_group_trajectory_ports and self._active_goals:
            active_names = sorted(self._active_goals)
            return (
                f"shared trajectory_goal port is busy with active group(s) {active_names}; "
                "set use_group_trajectory_ports: true for concurrent multi-group execution"
            )
        joints = set(group.joint_names)
        for active in self._active_goals.values():
            shared = sorted(joints & set(active.group.joint_names))
            if shared:
                return (
                    f"motion group {group.name!r} shares joints {shared} with active "
                    f"group {active.group.name!r}"
                )
        return None

    def _active_goal(self, goal_id: str) -> _ActiveGoal | None:
        for active in self._active_goals.values():
            if active.goal_id == goal_id:
                return active
        return None

    def _active_for_child(self, child_goal_id: str) -> _ActiveGoal | None:
        group_name = self._by_child_goal_id.get(child_goal_id)
        if group_name is None:
            return None
        active = self._active_goals.get(group_name)
        if active is None or active.child_goal_id != child_goal_id:
            return None
        return active

    def _reject(self, kind: GoalKind, goal_id: str, code: str, message: str) -> MotionServerOutput:
        if kind == "move_joints":
            output = MotionServerOutput(
                parent_kind=kind,
                parent_goal_id=goal_id,
                parent_goal_status="aborted",
                move_joints_result=MoveJointsResult(
                    error_code=code,  # type: ignore[arg-type]
                    message=message,
                    elapsed_ns=0,
                    joint_names=[],
                    final_positions=[],
                    final_position_errors=[],
                ),
            )
        else:
            output = MotionServerOutput(
                parent_kind=kind,
                parent_goal_id=goal_id,
                parent_goal_status="aborted",
                move_pose_result=MovePoseResult(
                    error_code=code,  # type: ignore[arg-type]
                    message=message,
                    elapsed_ns=0,
                    final_pose=None,
                    final_position_error_m=None,
                    final_orientation_error_rad=None,
                    joint_names=[],
                    final_joint_positions=[],
                ),
            )
        self._cache(output)
        return output

    def _cached(self, kind: GoalKind, goal_id: str) -> MotionServerOutput | None:
        key = (kind, goal_id)
        output = self._result_cache.get(key)
        if output is not None:
            self._result_cache.move_to_end(key)
        return output

    def _cache(self, output: MotionServerOutput) -> None:
        assert output.parent_kind is not None and output.parent_goal_id is not None
        key = (output.parent_kind, output.parent_goal_id)
        self._result_cache[key] = output
        self._result_cache.move_to_end(key)
        while len(self._result_cache) > self.config.result_cache_size:
            self._result_cache.popitem(last=False)

    @staticmethod
    def _validate_goal_id(goal_id: str) -> None:
        if not isinstance(goal_id, str) or not goal_id:
            raise ValueError("goal_id must be a non-empty string")

    def _validate_now(self, now_ns: int) -> None:
        if now_ns < 0:
            raise ValueError("now_ns must be non-negative")
        if self._last_now_ns is not None and now_ns < self._last_now_ns:
            raise ValueError("now_ns must be monotonic")
        self._last_now_ns = now_ns


__all__ = ["MotionServer"]
