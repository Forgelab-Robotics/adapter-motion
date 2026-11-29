from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any, Protocol

import pyarrow as pa
from forge_msgs import (
    FollowJointTrajectoryFeedback,
    FollowJointTrajectoryResult,
    JointState,
    MoveJointsGoal,
    MovePoseGoal,
)

from .config import MotionServerConfig
from .kinematics import ForgeKinematicsAdapter, MotionKinematics
from .models import (
    CartesianDeltaGoal,
    CartesianLineGoal,
    GoalKind,
    GoalStatus,
    MotionServerOutput,
)
from .server import MotionServer

logger = logging.getLogger(__name__)

PARENT_GOAL_PORTS: dict[str, GoalKind] = {
    "move_joints_goal": "move_joints",
    "move_pose_goal": "move_pose",
    "move_cartesian_line_goal": "move_cartesian_line",
    "move_cartesian_delta_goal": "move_cartesian_delta",
}
PARENT_CANCEL_PORTS: dict[str, GoalKind] = {
    "move_joints_cancel": "move_joints",
    "move_pose_cancel": "move_pose",
    "move_cartesian_line_cancel": "move_cartesian_line",
    "move_cartesian_delta_cancel": "move_cartesian_delta",
}
FEEDBACK_PORTS: dict[GoalKind, str] = {
    "move_joints": "move_joints_feedback",
    "move_pose": "move_pose_feedback",
    "move_cartesian_line": "move_cartesian_line_feedback",
    "move_cartesian_delta": "move_cartesian_delta_feedback",
}
RESULT_PORTS: dict[GoalKind, str] = {
    "move_joints": "move_joints_result",
    "move_pose": "move_pose_result",
    "move_cartesian_line": "move_cartesian_line_result",
    "move_cartesian_delta": "move_cartesian_delta_result",
}
TRAJECTORY_GOAL_PORT = "trajectory_goal"
TRAJECTORY_CANCEL_PORT = "trajectory_cancel"


class DoraNodeLike(Protocol):
    def __iter__(self) -> Iterator[dict[str, Any]]: ...

    def send_output(self, output_id: str, value: Any, **kwargs: Any) -> None: ...


class MotionServerNode:
    """Thin Dora transport adapter around the deterministic MotionServer core."""

    def __init__(self, server: MotionServer) -> None:
        self.server = server

    def handle_event(self, node: DoraNodeLike, event: dict[str, Any], now_ns: int) -> bool:
        event_type = event.get("type")
        if event_type == "STOP":
            return False
        if event_type == "ERROR":
            logger.error("Dora node error: %s", event.get("error", "unknown"))
            return False
        if event_type != "INPUT":
            return True

        input_id = event.get("id")
        try:
            outputs = self._handle_input(event, now_ns)
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Ignoring invalid %s input: %s", input_id, error)
            return True
        for output in outputs:
            self._emit(node, output)
        return True

    def _handle_input(self, event: dict[str, Any], now_ns: int) -> list[MotionServerOutput]:
        input_id = event.get("id")
        if not isinstance(input_id, str):
            return []
        if input_id == "joint_state":
            self.server.update_joint_state(JointState.from_arrow(event["value"]), now_ns)
            return []
        if input_id in PARENT_GOAL_PORTS:
            output = self._handle_parent_goal(PARENT_GOAL_PORTS[input_id], event, now_ns)
            return [] if output is None else [output]
        if input_id in PARENT_CANCEL_PORTS:
            output = self._handle_parent_cancel(PARENT_CANCEL_PORTS[input_id], event, now_ns)
            return [] if output is None else [output]
        if _is_trajectory_port(input_id, "trajectory_feedback"):
            goal_id = _goal_id(event)
            if goal_id is None:
                logger.warning("Ignoring trajectory_feedback without goal_id metadata")
                return []
            feedback = FollowJointTrajectoryFeedback.from_arrow(event["value"])
            output = self.server.handle_trajectory_feedback(goal_id, feedback, now_ns)
            return [] if output is None else [output]
        if _is_trajectory_port(input_id, "trajectory_result"):
            goal_id = _goal_id(event)
            goal_status = _goal_status(event)
            if goal_id is None or goal_status is None:
                logger.warning("Ignoring trajectory_result without valid action metadata")
                return []
            result = FollowJointTrajectoryResult.from_arrow(event["value"])
            output = self.server.handle_trajectory_result(goal_id, goal_status, result, now_ns)
            return [] if output is None else [output]
        if input_id == "tick":
            return self.server.tick_all(now_ns)
        return []

    def _handle_parent_goal(
        self, kind: GoalKind, event: dict[str, Any], now_ns: int
    ) -> MotionServerOutput | None:
        goal_id = _goal_id(event)
        if goal_id is None:
            logger.warning("Ignoring %s goal without goal_id metadata", kind)
            return None
        try:
            goal = _decode_goal(kind, event["value"])
        except Exception as error:
            return self.server.reject_invalid_goal(
                kind, goal_id, f"failed to decode {kind} goal: {error}", now_ns
            )
        if isinstance(goal, MoveJointsGoal):
            return self.server.accept_move_joints(goal_id, goal, now_ns)
        if isinstance(goal, MovePoseGoal):
            return self.server.accept_move_pose(goal_id, goal, now_ns)
        if isinstance(goal, CartesianLineGoal):
            return self.server.accept_move_cartesian_line(goal_id, goal, now_ns)
        assert isinstance(goal, CartesianDeltaGoal)
        return self.server.accept_move_cartesian_delta(goal_id, goal, now_ns)

    def _handle_parent_cancel(
        self, kind: GoalKind, event: dict[str, Any], now_ns: int
    ) -> MotionServerOutput | None:
        goal_id = _goal_id(event)
        if goal_id is None:
            logger.warning("Ignoring %s cancel without goal_id metadata", kind)
            return None
        return self.server.cancel_goal(kind, goal_id, now_ns)

    def _emit(self, node: DoraNodeLike, output: MotionServerOutput) -> None:
        if output.move_joints_feedback is not None:
            _require_parent(output, "move_joints")
            node.send_output(
                "move_joints_feedback",
                output.move_joints_feedback.to_arrow(),
                metadata=_action_metadata(output.parent_goal_id),
            )
        if output.move_pose_feedback is not None:
            _require_parent(output)
            node.send_output(
                FEEDBACK_PORTS[output.parent_kind],  # type: ignore[index]
                output.move_pose_feedback.to_arrow(),
                metadata=_action_metadata(output.parent_goal_id),
            )
        if output.child_goal is not None:
            if output.child_goal_id is None:
                raise ValueError("child trajectory goal requires child_goal_id")
            node.send_output(
                self._trajectory_port(TRAJECTORY_GOAL_PORT, output),
                output.child_goal.to_arrow(),
                metadata=_action_metadata(output.child_goal_id),
            )
        if output.child_cancel_goal_id is not None:
            node.send_output(
                self._trajectory_port(TRAJECTORY_CANCEL_PORT, output),
                pa.array([True], type=pa.bool_()),
                metadata=_action_metadata(output.child_cancel_goal_id),
            )
        if output.move_joints_result is not None:
            _require_terminal_parent(output, "move_joints")
            node.send_output(
                "move_joints_result",
                output.move_joints_result.to_arrow(),
                metadata=_action_metadata(output.parent_goal_id, output.parent_goal_status),
            )
        if output.move_pose_result is not None:
            _require_terminal_parent(output)
            node.send_output(
                RESULT_PORTS[output.parent_kind],  # type: ignore[index]
                output.move_pose_result.to_arrow(),
                metadata=_action_metadata(output.parent_goal_id, output.parent_goal_status),
            )

    def _trajectory_port(self, prefix: str, output: MotionServerOutput) -> str:
        if not self.server.config.use_group_trajectory_ports:
            return prefix
        if output.group_name is None:
            raise ValueError(f"per-group {prefix} routing requires a group_name")
        return f"{prefix}/{output.group_name}"


def _decode_goal(
    kind: GoalKind, value: object
) -> MoveJointsGoal | MovePoseGoal | CartesianLineGoal | CartesianDeltaGoal:
    if kind == "move_joints":
        return MoveJointsGoal.from_arrow(value)
    if kind == "move_pose":
        return MovePoseGoal.from_arrow(value)
    if kind == "move_cartesian_line":
        return CartesianLineGoal.from_arrow(value)
    return CartesianDeltaGoal.from_arrow(value)


def _is_trajectory_port(input_id: str, prefix: str) -> bool:
    return input_id == prefix or input_id.startswith(f"{prefix}/")


def run_dora_motion_server(
    config: MotionServerConfig,
    *,
    kinematics: MotionKinematics | None = None,
    node_factory: Callable[[], DoraNodeLike] | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
) -> int:
    backend = kinematics or ForgeKinematicsAdapter(config)
    factory = node_factory
    if factory is None:
        from dora import Node

        factory = Node
    node = factory()
    adapter = MotionServerNode(MotionServer(config, backend))
    for event in node:
        if not adapter.handle_event(node, event, clock()):
            break
    return 0


def _metadata_parameters(event: dict[str, Any]) -> dict[str, Any] | None:
    metadata = event.get("metadata")
    if not isinstance(metadata, dict):
        return None
    parameters = metadata.get("parameters")
    return parameters if isinstance(parameters, dict) else metadata


def _goal_id(event: dict[str, Any]) -> str | None:
    parameters = _metadata_parameters(event)
    if parameters is None or parameters.get("goal_id") is None:
        return None
    goal_id = str(parameters["goal_id"])
    return goal_id if goal_id else None


def _goal_status(event: dict[str, Any]) -> GoalStatus | None:
    parameters = _metadata_parameters(event)
    if parameters is None:
        return None
    status = parameters.get("goal_status")
    return status if status in {"succeeded", "aborted", "canceled"} else None


def _action_metadata(goal_id: str | None, goal_status: GoalStatus | None = None) -> dict[str, Any]:
    if not goal_id:
        raise ValueError("action metadata requires a non-empty goal_id")
    metadata: dict[str, Any] = {"goal_id": goal_id}
    if goal_status is not None:
        metadata["goal_status"] = goal_status
    return metadata


def _require_parent(output: MotionServerOutput, expected_kind: GoalKind | None = None) -> None:
    if output.parent_kind is None or output.parent_goal_id is None:
        raise ValueError("parent feedback requires parent action identity")
    if expected_kind is not None and output.parent_kind != expected_kind:
        raise ValueError(f"{expected_kind} feedback requires {expected_kind} parent identity")


def _require_terminal_parent(
    output: MotionServerOutput, expected_kind: GoalKind | None = None
) -> None:
    _require_parent(output, expected_kind)
    if output.parent_goal_status is None:
        raise ValueError("parent result requires goal_status")


__all__ = ["MotionServerNode", "run_dora_motion_server"]
