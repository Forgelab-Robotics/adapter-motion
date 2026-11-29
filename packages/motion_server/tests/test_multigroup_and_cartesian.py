"""Multi-group concurrency, per-group Dora routing and Cartesian line/delta coverage."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from forge_motion_server.action_endpoint import (
    ACTION_DESCRIPTOR,
    MotionActionEndpoint,
    goal_id_for_key,
)
from forge_motion_server.config import (
    MotionGroupConfig,
    MotionServerConfig,
    motion_server_config_from_mapping,
)
from forge_motion_server.kinematics import (
    CartesianLineOutcome,
    ForgeKinematicsAdapter,
    InverseKinematicsOutcome,
    compose_delta_transform,
    matrix_to_pose,
    pose_to_matrix,
)
from forge_motion_server.models import CartesianDeltaGoal, CartesianLineGoal, Vector3
from forge_motion_server.node import MotionServerNode
from forge_motion_server.server import MotionServer
from forge_motion_server.trajectory import (
    TrajectoryGenerationError,
    plan_waypoint_quintic_trajectory,
)
from forge_msgs import (
    FollowJointTrajectoryFeedback,
    FollowJointTrajectoryResult,
    JointState,
    JointTrajectoryPoint,
    MovePoseGoal,
    MovePoseResult,
    Pose,
)
from forge_tool import (
    ToolContext,
    ToolEndpointError,
    ToolEvent,
    ToolExecutionKey,
    ToolRequest,
)
from scipy.spatial.transform import Rotation

PIPER_URDF = Path(__file__).resolve().parent / "fixtures" / "six_dof_arm.urdf"
PIPER_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
# Measured Piper state already validated by the 6-DoF Cartesian line tests.
PIPER_SEED = (
    0.44497169279595433,
    1.9481539643685906,
    -1.3274799757743672,
    0.0,
    1.0374411606779494,
    2.0162741650739293,
)

RIGHT_JOINTS = ("jr1", "jr2", "jr3")
LEFT_JOINTS = ("jl1", "jl2", "jl3")
WHOLE_JOINTS = RIGHT_JOINTS + LEFT_JOINTS

DUAL_POSES = {
    "right_arm": Pose(x=0.20, y=-0.10, z=0.30),
    "left_arm": Pose(x=0.20, y=0.10, z=0.30),
    "whole_body": Pose(x=0.20, y=0.0, z=0.30),
}
DUAL_POSITIONS = {
    "right_arm": (0.1, 0.2, 0.3),
    "left_arm": (-0.1, 0.2, 0.3),
    "whole_body": (0.1, 0.2, 0.3, -0.1, 0.2, 0.3),
}


# --------------------------------------------------------------------- helpers


class _Clock:
    def __init__(self, step_ns: int = 10_000_000) -> None:
        self._now = 0
        self._step = step_ns

    def next(self) -> int:
        now = self._now
        self._now += self._step
        return now


class _FakeNode:
    def __init__(self) -> None:
        self.sent: list[tuple[str, Any, dict[str, Any] | None]] = []

    def __iter__(self):
        return iter(())

    def send_output(self, output_id: str, value: Any, **kwargs: Any) -> None:
        self.sent.append((output_id, value, kwargs.get("metadata")))

    def ports(self) -> list[str]:
        return [item[0] for item in self.sent]

    def metadata_for(self, port: str) -> dict[str, Any]:
        for output_id, _, metadata in self.sent:
            if output_id == port and metadata is not None:
                return dict(metadata)
        raise AssertionError(f"no {port!r} output was emitted; emitted={self.ports()}")


class _Events:
    def __init__(self) -> None:
        self.items: list[ToolEvent] = []

    async def emit(self, event: ToolEvent) -> None:
        self.items.append(event)


class _DualArmKinematics:
    """Deterministic multi-group stand-in with one constant FK pose per group."""

    def __init__(
        self,
        poses: dict[str, Pose] | None = None,
        positions: dict[str, tuple[float, ...]] | None = None,
    ) -> None:
        self.poses = dict(DUAL_POSES if poses is None else poses)
        self.positions = dict(DUAL_POSITIONS if positions is None else positions)
        self.inverse_calls: list[str] = []
        self.line_calls: list[str] = []

    def validate_positions(self, group_name: str, positions: tuple[float, ...]) -> None:
        if group_name not in self.positions:
            raise ValueError(f"unknown group {group_name!r}")
        if len(positions) != len(self.positions[group_name]):
            raise ValueError("joint count mismatch")

    def clamp_seed(
        self,
        group_name: str,
        positions: tuple[float, ...],
        tolerance_rad: float = 0.05,
    ) -> tuple[float, ...]:
        self.validate_positions(group_name, positions)
        return tuple(float(value) for value in positions)

    def inverse(
        self,
        group_name: str,
        target_pose: Pose,
        seed_positions: tuple[float, ...],
        timeout_ns: int,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
    ) -> InverseKinematicsOutcome:
        self.inverse_calls.append(group_name)
        return InverseKinematicsOutcome(
            status="SUCCESS",
            message="solved",
            positions=self.positions[group_name],
        )

    def forward(self, group_name: str, positions: tuple[float, ...]) -> Pose:
        return self.poses[group_name]

    def forward_matrix(self, group_name: str, positions: tuple[float, ...]) -> np.ndarray:
        return pose_to_matrix(self.poses[group_name])

    def plan_line(
        self,
        group_name: str,
        start_positions: tuple[float, ...],
        target_pose_in_base: np.ndarray,
        **kwargs: Any,
    ) -> CartesianLineOutcome:
        self.line_calls.append(group_name)
        self.validate_positions(group_name, start_positions)
        # Fake plant: reaching the planned line target updates the reported FK pose.
        self.poses[group_name] = matrix_to_pose(target_pose_in_base)
        waypoints = (tuple(float(value) for value in start_positions),) * 2
        return CartesianLineOutcome(
            ok=True,
            error_code=None,
            waypoints=waypoints,
            max_step_dq_rad=0.0,
            failed_fraction=None,
        )


def _group(
    name: str,
    joint_names: tuple[str, ...],
    tip_frame: str,
    **overrides: Any,
) -> MotionGroupConfig:
    values: dict[str, Any] = {
        "name": name,
        "joint_names": joint_names,
        "urdf_path": Path("unused.urdf"),
        "base_frame": "base",
        "tip_frame": tip_frame,
        "max_velocity": (1.0,) * len(joint_names),
        "max_acceleration": (2.0,) * len(joint_names),
        "trajectory_sample_period_ns": 20_000_000,
    }
    values.update(overrides)
    return MotionGroupConfig(**values)


def _dual_groups() -> dict[str, MotionGroupConfig]:
    return {
        "right_arm": _group("right_arm", RIGHT_JOINTS, "right_tcp"),
        "left_arm": _group("left_arm", LEFT_JOINTS, "left_tcp"),
        "whole_body": _group("whole_body", WHOLE_JOINTS, "body_tcp"),
    }


def _dual_config(**overrides: Any) -> MotionServerConfig:
    values: dict[str, Any] = {
        "state_timeout_ns": 200_000_000,
        "planning_timeout_ns": 50_000_000,
        "child_cancel_retry_ns": 20_000_000,
        "child_cancel_timeout_ns": 100_000_000,
        "result_cache_size": 8,
        "use_group_trajectory_ports": True,
    }
    values.update(overrides)
    return MotionServerConfig(groups=_dual_groups(), **values)


def _dual_state(
    right: tuple[float, ...] = (0.1, 0.2, 0.3),
    left: tuple[float, ...] = (-0.1, 0.2, 0.3),
    velocities: tuple[float, ...] | None = None,
) -> JointState:
    return JointState(
        name=list(RIGHT_JOINTS) + list(LEFT_JOINTS),
        position=[float(value) for value in right] + [float(value) for value in left],
        velocity=[0.0] * 6 if velocities is None else [float(value) for value in velocities],
        effort=[],
    )


def _piper_state(
    positions: tuple[float, ...], velocities: tuple[float, ...] | None = None
) -> JointState:
    return JointState(
        name=list(PIPER_JOINTS),
        position=[float(value) for value in positions],
        velocity=[0.0] * 6 if velocities is None else [float(value) for value in velocities],
        effort=[],
    )


STATIONARY_WINDOW_NS = 60_000_000
STATIONARY_FRAME_NS = 30_000_000


def _feed_stationary_window(
    server: MotionServer,
    state: JointState,
    *,
    frames: int = 3,
    frame_ns: int = STATIONARY_FRAME_NS,
) -> int:
    """Feed a continuous stationary history and return the authoritative ``now_ns``.

    An atomic ``move_cartesian_delta`` is only admitted on a full stationary window, so
    every positive delta test starts from a real history instead of a single sample.
    """

    now_ns = 0
    for _ in range(frames):
        server.update_joint_state(state, now_ns)
        now_ns += frame_ns
    return now_ns - frame_ns


def _joint_point(positions: tuple[float, ...], time_ns: int) -> JointTrajectoryPoint:
    return JointTrajectoryPoint(
        positions=[float(value) for value in positions],
        velocities=[0.0] * len(positions),
        accelerations=[],
        effort=[],
        time_from_start_ns=time_ns,
    )


def _child_result(code: str = "SUCCESS", message: str = "done") -> FollowJointTrajectoryResult:
    return FollowJointTrajectoryResult(
        error_code=code,
        message=message,
        elapsed_ns=500_000_000,
        joint_names=[],
        final_position_error=[],
        final_velocity_error=[],
    )


def _state_event(state: JointState) -> dict[str, Any]:
    return {"type": "INPUT", "id": "joint_state", "value": state.to_arrow()}


def _goal_event(port: str, goal_id: str, goal: Any) -> dict[str, Any]:
    return {
        "type": "INPUT",
        "id": port,
        "value": goal.to_arrow(),
        "metadata": {"goal_id": goal_id},
    }


def _result_event(
    port: str, goal_id: str, goal_status: str, result: FollowJointTrajectoryResult
) -> dict[str, Any]:
    return {
        "type": "INPUT",
        "id": port,
        "value": result.to_arrow(),
        "metadata": {"goal_id": goal_id, "goal_status": goal_status},
    }


def _feedback_event(
    port: str, goal_id: str, actual: tuple[float, ...], elapsed_ns: int = 500_000_000
) -> dict[str, Any]:
    point = _joint_point(actual, elapsed_ns)
    feedback = FollowJointTrajectoryFeedback(
        sequence=1,
        point_index=1,
        elapsed_ns=elapsed_ns,
        duration_ns=1_000_000_000,
        desired=point,
        actual=point,
        error=_joint_point(tuple(0.0 for _ in actual), elapsed_ns),
    )
    return {
        "type": "INPUT",
        "id": port,
        "value": feedback.to_arrow(),
        "metadata": {"goal_id": goal_id},
    }


def _line_request(group_name: str, target_pose: Pose, **overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "group_name": group_name,
        "target_pose": {
            "x": target_pose.x,
            "y": target_pose.y,
            "z": target_pose.z,
            "qx": target_pose.qx,
            "qy": target_pose.qy,
            "qz": target_pose.qz,
            "qw": target_pose.qw,
        },
    }
    arguments.update(overrides)
    return arguments


def _operation_context(operation: str, invocation: str) -> ToolContext:
    return ToolContext(
        execution_key=ToolExecutionKey(invocation, "attempt"),
        tool_id=f"motion.{operation}",
        implementation_id="motion",
        endpoint_id="motion.server",
        operation=operation,
    )


def _pose_goal(group_name: str, target_frame: str) -> MovePoseGoal:
    return MovePoseGoal(
        group_name=group_name,
        reference_frame="base",
        target_frame=target_frame,
        target_pose=DUAL_POSES[group_name],
        velocity_scale=0.5,
        acceleration_scale=0.5,
        requested_duration_ns=None,
        position_tolerance_m=0.01,
        orientation_tolerance_rad=0.05,
    )


def _started_child(output: Any) -> str:
    assert output is not None
    rejection = output.move_pose_result
    if rejection is None:
        rejection = output.move_joints_result
    assert output.child_goal is not None, rejection
    assert output.child_goal_id is not None
    return output.child_goal_id


def _final_positions(output: Any) -> tuple[float, ...]:
    assert output.child_goal is not None
    return tuple(output.child_goal.trajectory.points[-1].positions)


# ------------------------------------------------- 1. per-group parallel motion


def test_dual_arm_goals_run_in_parallel_on_group_trajectory_ports() -> None:
    fake = _DualArmKinematics()
    server = MotionServer(_dual_config(), fake)
    adapter = MotionServerNode(server)
    node = _FakeNode()
    clock = _Clock()
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())

    right_goal = CartesianLineGoal(
        group_name="right_arm", target_pose=DUAL_POSES["right_arm"]
    )
    adapter.handle_event(
        node,
        _goal_event("move_cartesian_line_goal", "right-line", right_goal),
        clock.next(),
    )
    adapter.handle_event(
        node,
        _goal_event("move_pose_goal", "left-pose", _pose_goal("left_arm", "left_tcp")),
        clock.next(),
    )

    ports = node.ports()
    assert "move_cartesian_line_feedback" in ports
    assert "move_pose_feedback" in ports
    assert ports.count("trajectory_goal/right_arm") == 1
    assert ports.count("trajectory_goal/left_arm") == 1
    assert "trajectory_goal" not in ports
    assert server.active_goal_ids == {"right_arm": "right-line", "left_arm": "left-pose"}
    assert fake.line_calls == ["right_arm"]
    assert fake.inverse_calls == ["left_arm"]

    right_child = node.metadata_for("trajectory_goal/right_arm")["goal_id"]
    left_child = node.metadata_for("trajectory_goal/left_arm")["goal_id"]
    assert right_child != left_child

    # The right arm terminates while the left arm keeps executing.
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _result_event("trajectory_result/right_arm", right_child, "succeeded", _child_result()),
        clock.next(),
    )
    assert server.active_goal_ids == {"left_arm": "left-pose"}
    terminal = MovePoseResult.from_arrow(node.sent[-1][1])
    assert node.sent[-1][0] == "move_cartesian_line_result"
    assert node.sent[-1][2] == {"goal_id": "right-line", "goal_status": "succeeded"}
    assert terminal.error_code == "SUCCESS"

    # ... and finishes normally afterwards.
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _result_event("trajectory_result/left_arm", left_child, "succeeded", _child_result()),
        clock.next(),
    )
    assert server.active_goal_ids == {}
    assert node.sent[-1][0] == "move_pose_result"
    assert MovePoseResult.from_arrow(node.sent[-1][1]).error_code == "SUCCESS"


def test_group_ports_can_be_disabled_for_flat_backward_compatible_routing() -> None:
    fake = _DualArmKinematics()
    server = MotionServer(_dual_config(use_group_trajectory_ports=False), fake)
    adapter = MotionServerNode(server)
    node = _FakeNode()
    clock = _Clock()
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _goal_event(
            "move_pose_goal", "right", _pose_goal("right_arm", "right_tcp")
        ),
        clock.next(),
    )
    # While the shared flat `trajectory_goal` port is occupied by `right_arm`, a
    # concurrent goal on `left_arm` must be rejected upfront with BUSY instead of
    # colliding on the single downstream trajectory controller.
    adapter.handle_event(
        node,
        _goal_event("move_pose_goal", "left-busy", _pose_goal("left_arm", "left_tcp")),
        clock.next(),
    )
    assert node.sent[-1][0] == "move_pose_result"
    assert node.sent[-1][2] == {"goal_id": "left-busy", "goal_status": "aborted"}
    assert MovePoseResult.from_arrow(node.sent[-1][1]).error_code == "BUSY"

    right_child = node.metadata_for("trajectory_goal")["goal_id"]
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _result_event("trajectory_result", right_child, "succeeded", _child_result()),
        clock.next(),
    )
    assert server.active_goal_ids == {}

    # Once `right_arm` finishes, `left_arm` runs cleanly over the flat port.
    adapter.handle_event(
        node,
        _goal_event("move_pose_goal", "left", _pose_goal("left_arm", "left_tcp")),
        clock.next(),
    )

    ports = node.ports()
    assert ports.count("trajectory_goal") == 2
    assert "trajectory_goal/right_arm" not in ports
    assert "trajectory_goal/left_arm" not in ports


def test_cartesian_delta_goal_and_result_use_their_own_dora_ports() -> None:
    fake = _DualArmKinematics()
    server = MotionServer(_dual_config(), fake)
    adapter = MotionServerNode(server)
    node = _FakeNode()
    # A delta needs a full stationary window, so publish the same rest state three
    # times across 60 ms before asking for the atomic micro-motion.
    for frame_ns in (0, STATIONARY_FRAME_NS, STATIONARY_WINDOW_NS):
        adapter.handle_event(node, _state_event(_dual_state()), frame_ns)
    assert node.sent == []

    delta = CartesianDeltaGoal(
        group_name="right_arm", translation_m=Vector3(z=0.02)
    )
    adapter.handle_event(
        node,
        _goal_event("move_cartesian_delta_goal", "right-delta", delta),
        STATIONARY_WINDOW_NS,
    )

    assert node.ports() == [
        "move_cartesian_delta_feedback",
        "trajectory_goal/right_arm",
    ]
    child = node.metadata_for("trajectory_goal/right_arm")["goal_id"]
    adapter.handle_event(node, _state_event(_dual_state()), 80_000_000)
    adapter.handle_event(
        node,
        _result_event("trajectory_result/right_arm", child, "succeeded", _child_result()),
        100_000_000,
    )
    assert node.sent[-1][0] == "move_cartesian_delta_result"
    assert node.sent[-1][2] == {"goal_id": "right-delta", "goal_status": "succeeded"}


def test_unknown_group_payload_is_reported_on_its_own_result_port() -> None:
    server = MotionServer(_dual_config(), _DualArmKinematics())
    adapter = MotionServerNode(server)
    node = _FakeNode()
    clock = _Clock()
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _goal_event(
            "move_cartesian_line_goal",
            "ghost",
            CartesianLineGoal(group_name="ghost_arm", target_pose=DUAL_POSES["right_arm"]),
        ),
        clock.next(),
    )

    assert node.sent[-1][0] == "move_cartesian_line_result"
    assert node.sent[-1][2] == {"goal_id": "ghost", "goal_status": "aborted"}
    assert MovePoseResult.from_arrow(node.sent[-1][1]).error_code == "INVALID_GROUP"


# ------------------------------------- 2. same-group and overlapping-joint BUSY


def test_endpoint_admits_different_groups_and_rejects_same_group() -> None:
    sent: list[tuple[str, str, str]] = []
    endpoint = MotionActionEndpoint(
        lambda kind, goal_id, goal: sent.append((kind, goal.group_name, goal_id)),
        lambda *args: None,
    )
    asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("right_arm", DUAL_POSES["right_arm"])),
            _operation_context("move_cartesian_line", "right-one"),
            _Events(),
        )
    )
    asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("left_arm", DUAL_POSES["left_arm"])),
            _operation_context("move_cartesian_line", "left-one"),
            _Events(),
        )
    )

    assert [(item[0], item[1]) for item in sent] == [
        ("move_cartesian_line", "right_arm"),
        ("move_cartesian_line", "left_arm"),
    ]
    assert endpoint.active_group_names == ("right_arm", "left_arm")
    assert endpoint.is_group_active("right_arm") is True
    assert endpoint.is_group_active("whole_body") is False

    with pytest.raises(ToolEndpointError) as busy:
        asyncio.run(
            endpoint.start(
                ToolRequest(_line_request("right_arm", DUAL_POSES["right_arm"])),
                _operation_context("move_cartesian_line", "right-two"),
                _Events(),
            )
        )
    assert busy.value.error.code == "RESOURCE_BUSY"
    assert busy.value.error.retryable is True
    assert "already has an active goal" in busy.value.error.message
    assert len(sent) == 2


def test_endpoint_busy_slot_is_released_when_a_group_terminates() -> None:
    endpoint = MotionActionEndpoint(lambda *args: None, lambda *args: None)
    events = _Events()
    context = _operation_context("move_cartesian_line", "right-one")
    accepted = asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("right_arm", DUAL_POSES["right_arm"])), context, events
        )
    )
    assert accepted.details["group_name"] == "right_arm"
    result = MovePoseResult(
        error_code="SUCCESS",
        message="done",
        elapsed_ns=1,
        joint_names=list(RIGHT_JOINTS),
        final_joint_positions=list(DUAL_POSITIONS["right_arm"]),
    )
    asyncio.run(endpoint.handle_result(accepted.details["goal_id"], result, "succeeded"))

    assert endpoint.active_group_names == ()
    again = asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("right_arm", DUAL_POSES["right_arm"])),
            _operation_context("move_cartesian_line", "right-two"),
            _Events(),
        )
    )
    assert again.details["group_name"] == "right_arm"
    assert again.details["idempotent"] is False


def test_server_rejects_same_group_and_shared_joint_group() -> None:
    fake = _DualArmKinematics()
    server = MotionServer(_dual_config(), fake)
    server.update_joint_state(_dual_state(), 0)
    line = CartesianLineGoal(group_name="right_arm", target_pose=DUAL_POSES["right_arm"])
    started = server.accept_move_cartesian_line("right", line, 0)
    assert started is not None and started.child_goal is not None

    duplicate = server.accept_move_cartesian_line("right-2", line, 1)
    assert duplicate is not None
    assert duplicate.move_pose_result.error_code == "BUSY"
    assert "already has an active goal" in duplicate.move_pose_result.message

    overlapping = server.accept_move_cartesian_line(
        "whole",
        CartesianLineGoal(group_name="whole_body", target_pose=DUAL_POSES["whole_body"]),
        2,
    )
    assert overlapping is not None
    assert overlapping.move_pose_result.error_code == "BUSY"
    assert "shares joints" in overlapping.move_pose_result.message
    assert "'jr1'" in overlapping.move_pose_result.message

    independent = server.accept_move_pose("left", _pose_goal("left_arm", "left_tcp"), 3)
    assert independent is not None and independent.child_goal is not None
    assert server.active_goal_ids == {"right_arm": "right", "left_arm": "left"}
    assert server.active_goal_id is None
    assert server.active_child_goal_id is None


def test_endpoint_maps_server_busy_result_to_resource_busy() -> None:
    endpoint = MotionActionEndpoint(lambda *args: None, lambda *args: None)
    key = ToolExecutionKey("whole", "attempt")
    context = ToolContext(
        execution_key=key,
        tool_id="motion.move_cartesian_line",
        implementation_id="motion",
        endpoint_id="motion.server",
        operation="move_cartesian_line",
    )
    accepted = asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("whole_body", DUAL_POSES["whole_body"])),
            context,
            _Events(),
        )
    )
    busy = MovePoseResult(
        error_code="BUSY",
        message="motion group 'whole_body' shares joints ['jr1'] with active group 'right_arm'",
        elapsed_ns=0,
        joint_names=[],
        final_joint_positions=[],
    )
    asyncio.run(endpoint.handle_result(accepted.details["goal_id"], busy, "aborted"))

    response = asyncio.run(endpoint.result(key))
    assert response.status == "available"
    assert response.result is not None
    assert response.result.error is not None
    assert response.result.error.code == "RESOURCE_BUSY"
    assert response.result.error.retryable is True
    assert response.result.outputs["group_name"] == "whole_body"


# ------------------------------------------- 3. straight Cartesian line accuracy


@pytest.fixture
def piper_factory():
    def build(*, planning_timeout_ns: int = 1_000_000_000):
        if not PIPER_URDF.is_file():
            pytest.skip(f"missing Piper URDF fixture at {PIPER_URDF}")
        group = MotionGroupConfig(
            name="right_arm",
            joint_names=PIPER_JOINTS,
            urdf_path=PIPER_URDF,
            base_frame="arm_base",
            tip_frame="tcp",
            max_velocity=(1.5,) * 6,
            max_acceleration=(3.0,) * 6,
            trajectory_sample_period_ns=25_000_000,
            start_velocity_tolerance=0.1,
            final_joint_tolerance=0.03,
            final_position_tolerance_m=0.01,
            final_orientation_tolerance_rad=0.05,
        )
        config = MotionServerConfig(
            groups={"right_arm": group},
            state_timeout_ns=200_000_000,
            planning_timeout_ns=planning_timeout_ns,
        )
        adapter = ForgeKinematicsAdapter(config)
        return MotionServer(config, adapter), adapter

    return build


def _oblique_target(adapter: ForgeKinematicsAdapter, distance_m: float = 0.05) -> np.ndarray:
    start = pose_to_matrix(adapter.forward("right_arm", PIPER_SEED))
    direction = np.array([0.03, 0.02, 0.034], dtype=np.float64)
    direction *= distance_m / float(np.linalg.norm(direction))
    target = start.copy()
    target[:3, 3] += direction
    return target


def test_move_cartesian_line_stays_on_the_ideal_piper_line(piper_factory) -> None:
    server, adapter = piper_factory()
    start_matrix = pose_to_matrix(adapter.forward("right_arm", PIPER_SEED))
    target_matrix = _oblique_target(adapter)
    direction = target_matrix[:3, 3] - start_matrix[:3, 3]
    unit = direction / float(np.linalg.norm(direction))
    goal = CartesianLineGoal(
        group_name="right_arm",
        target_pose=matrix_to_pose(target_matrix),
        step_m=0.005,
        velocity_scale=0.35,
        acceleration_scale=0.35,
        position_tolerance_m=0.002,
        orientation_tolerance_rad=0.08,
    )
    server.update_joint_state(_piper_state(PIPER_SEED), 0)
    started = server.accept_move_cartesian_line("line", goal, 0)

    child = _started_child(started)
    assert child.endswith("/trajectory/1")
    assert started.group_name == "right_arm"
    assert started.move_pose_feedback is not None
    assert started.move_pose_feedback.phase == "WAITING_FOR_CONTROLLER"
    points = started.child_goal.trajectory.points
    assert len(points) >= 3
    assert points[0].positions == pytest.approx(list(PIPER_SEED))
    assert points[0].velocities == pytest.approx([0.0] * 6, abs=1e-12)
    assert points[-1].velocities == pytest.approx([0.0] * 6, abs=1e-12)

    maximum_offset = 0.0
    maximum_angle = 0.0
    for point in points:
        matrix = pose_to_matrix(adapter.forward("right_arm", tuple(point.positions)))
        offset = matrix[:3, 3] - start_matrix[:3, 3]
        along = float(np.dot(offset, unit)) * unit
        maximum_offset = max(maximum_offset, float(np.linalg.norm(offset - along)))
        relative = start_matrix[:3, :3].T @ matrix[:3, :3]
        maximum_angle = max(maximum_angle, float(Rotation.from_matrix(relative).magnitude()))
    assert maximum_offset < 0.0015
    assert maximum_angle < 0.02

    final = pose_to_matrix(adapter.forward("right_arm", tuple(points[-1].positions)))
    assert float(np.linalg.norm(final[:3, 3] - target_matrix[:3, 3])) < 0.005
    assert all(
        abs(velocity) <= 1.5 * 0.35 + 1e-9 for point in points for velocity in point.velocities
    )


def test_move_cartesian_line_reports_ik_failed_for_unreachable_target(piper_factory) -> None:
    server, adapter = piper_factory(planning_timeout_ns=200_000_000)
    target = pose_to_matrix(adapter.forward("right_arm", PIPER_SEED))
    target[0, 3] += 2.0
    server.update_joint_state(_piper_state(PIPER_SEED), 0)

    rejected = server.accept_move_cartesian_line(
        "far",
        CartesianLineGoal(group_name="right_arm", target_pose=matrix_to_pose(target)),
        0,
    )

    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.parent_goal_status == "aborted"
    assert rejected.move_pose_result.error_code == "IK_FAILED"


def test_move_cartesian_line_reports_joint_jump_for_tight_step_limit(piper_factory) -> None:
    server, adapter = piper_factory()
    target = _oblique_target(adapter)
    server.update_joint_state(_piper_state(PIPER_SEED), 0)

    rejected = server.accept_move_cartesian_line(
        "jump",
        CartesianLineGoal(
            group_name="right_arm",
            target_pose=matrix_to_pose(target),
            step_m=0.005,
            max_step_dq_rad=0.0005,
        ),
        0,
    )

    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    assert rejected.move_pose_result.message.startswith("JOINT_JUMP_DETECTED:")


def test_clamp_seed_projects_small_piper_limit_offsets(piper_factory) -> None:
    """Piper `joint3` rests a few milliradians above its URDF upper limit of 0.0."""
    _, adapter = piper_factory()
    out_of_range = list(PIPER_SEED)
    out_of_range[2] = 0.0265

    clamped = adapter.clamp_seed("right_arm", tuple(out_of_range))

    assert clamped[2] == pytest.approx(0.0)
    for index in (0, 1, 3, 4, 5):
        assert clamped[index] == pytest.approx(out_of_range[index])

    wild = list(PIPER_SEED)
    wild[2] = 0.2
    with pytest.raises(ValueError, match="outside the URDF position limits"):
        adapter.clamp_seed("right_arm", tuple(wild))
    with pytest.raises(ValueError, match="finite vector"):
        adapter.clamp_seed("right_arm", PIPER_SEED[:-1])


def test_inverse_seed_tolerates_a_small_piper_limit_offset(piper_factory) -> None:
    """`move_pose` must not fail just because the measured start rests on a soft limit."""

    _, adapter = piper_factory()
    measured = list(PIPER_SEED)
    measured[2] = 0.0265  # above the URDF upper limit of 0.0 for joint3
    clamped = adapter.clamp_seed("right_arm", tuple(measured))
    target_matrix = adapter.forward_matrix("right_arm", clamped)

    result = adapter.inverse(
        "right_arm", matrix_to_pose(target_matrix), tuple(measured), 1_000_000_000, 0.01, 0.05
    )

    assert result.status == "SUCCESS"
    assert result.positions is not None
    achieved = adapter.forward_matrix("right_arm", result.positions)
    np.testing.assert_allclose(
        achieved[:3, 3], target_matrix[:3, 3], atol=0.01, rtol=0.0
    )

    wild = list(PIPER_SEED)
    wild[2] = 0.2
    with pytest.raises(ValueError, match="outside the URDF position limits"):
        adapter.inverse(
            "right_arm", matrix_to_pose(target_matrix), tuple(wild), 1_000_000_000, 0.01, 0.05
        )


def test_move_cartesian_delta_consults_the_kinematic_stationary_gate() -> None:
    """The authoritative window gate also covers the interpolated kinematic history."""

    class _Kinematics(_DualArmKinematics):
        def __init__(self) -> None:
            super().__init__()
            self.updates: list[int] = []
            self.stationary = False
            self.stationary_calls: list[tuple[str, int, int, float, int]] = []

        def update_joint_state(self, state: JointState, now_ns: int) -> None:
            self.updates.append(now_ns)

        def is_stationary(
            self,
            group_name: str,
            *,
            now_ns: int,
            window_ns: int,
            max_abs_velocity: float,
            max_age_ns: int,
        ) -> bool:
            self.stationary_calls.append(
                (group_name, now_ns, window_ns, max_abs_velocity, max_age_ns)
            )
            return self.stationary

    fake = _Kinematics()
    server = MotionServer(_dual_config(), fake)
    now_ns = _feed_stationary_window(server, _dual_state())
    assert fake.updates == [0, STATIONARY_FRAME_NS, STATIONARY_WINDOW_NS]

    goal = CartesianDeltaGoal(group_name="right_arm", translation_m=Vector3(z=0.02))
    rejected = server.accept_move_cartesian_delta("no-tree-window", goal, now_ns)
    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    assert "stationary window" in rejected.move_pose_result.message
    assert fake.stationary_calls == [
        ("right_arm", now_ns, STATIONARY_WINDOW_NS, 0.02, 200_000_000)
    ]

    fake.stationary = True
    started = server.accept_move_cartesian_delta(
        "tree-window", goal, now_ns + STATIONARY_FRAME_NS
    )
    _started_child(started)
    assert len(fake.stationary_calls) == 2


def test_planner_starts_the_trajectory_at_the_measured_state() -> None:
    class _ClampingKinematics(_DualArmKinematics):
        def clamp_seed(
            self,
            group_name: str,
            positions: tuple[float, ...],
            tolerance_rad: float = 0.05,
        ) -> tuple[float, ...]:
            self.validate_positions(group_name, positions)
            return tuple(
                0.0 if index == 0 else float(value) for index, value in enumerate(positions)
            )

    fake = _ClampingKinematics()
    server = MotionServer(_dual_config(), fake)
    measured = (0.05, 0.2, 0.3)
    server.update_joint_state(_dual_state(right=measured), 0)
    started = server.accept_move_cartesian_line(
        "clamped",
        CartesianLineGoal(group_name="right_arm", target_pose=DUAL_POSES["right_arm"]),
        0,
    )

    _started_child(started)
    points = started.child_goal.trajectory.points
    # The clamped value is only an IK seed; the controller starts where the robot is.
    assert points[0].positions == pytest.approx(list(measured))
    assert fake.line_calls == ["right_arm"]


# ------------------------------------------ 4. atomic relative Cartesian deltas


@pytest.mark.parametrize(
    ("translation", "frame", "expected"),
    [
        (Vector3(z=0.03), "base", (0.0, 0.0, 0.03)),
        (Vector3(x=0.04), "base", (0.04, 0.0, 0.0)),
    ],
)
def test_move_cartesian_delta_base_frame(
    piper_factory, translation: Vector3, frame: str, expected: tuple[float, float, float]
) -> None:
    server, adapter = piper_factory()
    start_matrix = pose_to_matrix(adapter.forward("right_arm", PIPER_SEED))
    now_ns = _feed_stationary_window(server, _piper_state(PIPER_SEED))
    goal = CartesianDeltaGoal(
        group_name="right_arm", translation_m=translation, translation_frame=frame
    )
    started = server.accept_move_cartesian_delta("delta", goal, now_ns)

    _started_child(started)
    final = pose_to_matrix(adapter.forward("right_arm", _final_positions(started)))
    displacement = final[:3, 3] - start_matrix[:3, 3]
    np.testing.assert_allclose(displacement, expected, atol=0.005, rtol=0.0)
    # Orientation is preserved for a pure base translation.
    relative = start_matrix[:3, :3].T @ final[:3, :3]
    assert float(Rotation.from_matrix(relative).magnitude()) < 0.02


def test_move_cartesian_delta_tool_frame_translation(piper_factory) -> None:
    server, adapter = piper_factory()
    start_matrix = pose_to_matrix(adapter.forward("right_arm", PIPER_SEED))
    now_ns = _feed_stationary_window(server, _piper_state(PIPER_SEED))
    goal = CartesianDeltaGoal(
        group_name="right_arm",
        translation_m=Vector3(z=0.03),
        translation_frame="tcp",
        rotation_frame="base",
    )
    started = server.accept_move_cartesian_delta("tool-delta", goal, now_ns)

    _started_child(started)
    final = pose_to_matrix(adapter.forward("right_arm", _final_positions(started)))
    expected = start_matrix[:3, :3] @ np.array([0.0, 0.0, 0.03])
    np.testing.assert_allclose(final[:3, 3] - start_matrix[:3, 3], expected, atol=0.005, rtol=0.0)


def test_move_cartesian_delta_requires_a_stationary_start(piper_factory) -> None:
    server, _ = piper_factory()
    server.update_joint_state(_piper_state(PIPER_SEED, (0.4, 0.0, 0.0, 0.0, 0.0, 0.0)), 0)
    rejected = server.accept_move_cartesian_delta(
        "moving", CartesianDeltaGoal(group_name="right_arm", translation_m=Vector3(z=0.02)), 0
    )

    assert rejected is not None
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    assert "start velocity tolerance" in rejected.move_pose_result.message
    assert "joint1" in rejected.move_pose_result.message


def test_move_cartesian_delta_rejects_a_single_sample(piper_factory) -> None:
    """No single-sample fallback: one instantaneous still reading is not a window."""

    server, _ = piper_factory()
    server.update_joint_state(_piper_state(PIPER_SEED), 0)

    rejected = server.accept_move_cartesian_delta(
        "single", CartesianDeltaGoal(group_name="right_arm", translation_m=Vector3(z=0.02)), 0
    )

    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.parent_goal_status == "aborted"
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    message = rejected.move_pose_result.message
    assert "stationary window" in message
    assert f"delta_stationary_window_ns={STATIONARY_WINDOW_NS}" in message
    assert "delta_stationary_max_velocity=0.02" in message


def test_move_cartesian_delta_rejects_a_history_shorter_than_the_window(piper_factory) -> None:
    server, _ = piper_factory()
    server.update_joint_state(_piper_state(PIPER_SEED), 0)
    server.update_joint_state(_piper_state(PIPER_SEED), 30_000_000)

    rejected = server.accept_move_cartesian_delta(
        "short",
        CartesianDeltaGoal(group_name="right_arm", translation_m=Vector3(z=0.02)),
        30_000_000,
    )

    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    assert "stationary window" in rejected.move_pose_result.message


def test_move_cartesian_delta_rejects_a_damped_oscillation_turnaround(piper_factory) -> None:
    """The latest sample is still, but the arm was moving 30 ms ago inside the window."""

    server, _ = piper_factory()
    server.update_joint_state(_piper_state(PIPER_SEED), 0)
    server.update_joint_state(
        _piper_state(PIPER_SEED, (0.08, 0.0, 0.0, 0.0, 0.0, 0.0)), 30_000_000
    )
    server.update_joint_state(_piper_state(PIPER_SEED), 60_000_000)
    rejected = server.accept_move_cartesian_delta(
        "oscillation",
        CartesianDeltaGoal(group_name="right_arm", translation_m=Vector3(z=0.02)),
        60_000_000,
    )

    assert rejected is not None
    assert rejected.child_goal is None
    assert rejected.move_pose_result.error_code == "PLANNING_FAILED"
    message = rejected.move_pose_result.message
    assert "stationary window" in message
    assert "joint1" in message


def test_move_cartesian_delta_rejects_unknown_delta_frames(piper_factory) -> None:
    server, _ = piper_factory()
    server.update_joint_state(_piper_state(PIPER_SEED), 0)

    rejected = server.accept_move_cartesian_delta(
        "frame",
        CartesianDeltaGoal(
            group_name="right_arm",
            translation_m=Vector3(z=0.02),
            translation_frame="world",
        ),
        0,
    )

    assert rejected is not None
    assert rejected.move_pose_result.error_code == "INVALID_FRAME"
    assert "world" in rejected.move_pose_result.message


def test_compose_delta_transform_frame_conventions() -> None:
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("z", math.pi / 2).as_matrix()
    start[:3, 3] = [0.3, 0.1, 0.2]

    base = compose_delta_transform(
        start, (0.01, 0.0, 0.0), (0.0, 0.0, 0.0), translation_in_base=True, rotation_in_base=True
    )
    np.testing.assert_allclose(base[:3, 3], [0.31, 0.1, 0.2], atol=1e-12, rtol=0.0)

    tool = compose_delta_transform(
        start, (0.01, 0.0, 0.0), (0.0, 0.0, 0.0), translation_in_base=False, rotation_in_base=False
    )
    # A 90 deg tool yaw maps the tool +X delta onto base +Y.
    np.testing.assert_allclose(tool[:3, 3], [0.3, 0.11, 0.2], atol=1e-12, rtol=0.0)

    base_rotation = compose_delta_transform(
        start,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, math.pi / 2),
        translation_in_base=True,
        rotation_in_base=True,
    )
    np.testing.assert_allclose(base_rotation[:3, 3], [0.3, 0.1, 0.2], atol=1e-12, rtol=0.0)
    assert Rotation.from_matrix(base_rotation[:3, :3]).magnitude() == pytest.approx(math.pi)

    tool_rotation = compose_delta_transform(
        start,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, math.pi / 2),
        translation_in_base=True,
        rotation_in_base=False,
    )
    assert Rotation.from_matrix(tool_rotation[:3, :3]).magnitude() == pytest.approx(math.pi)

    with pytest.raises(ValueError):
        compose_delta_transform(
            np.eye(3),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            translation_in_base=True,
            rotation_in_base=True,
        )


# ------------------------------------------------- 5. per-group cancel isolation


def test_cancel_cancels_only_the_canceled_group() -> None:
    fake = _DualArmKinematics()
    server = MotionServer(_dual_config(), fake)
    adapter = MotionServerNode(server)
    node = _FakeNode()
    clock = _Clock()
    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _goal_event("move_pose_goal", "right", _pose_goal("right_arm", "right_tcp")),
        clock.next(),
    )
    adapter.handle_event(
        node,
        _goal_event("move_pose_goal", "left", _pose_goal("left_arm", "left_tcp")),
        clock.next(),
    )
    right_child = node.metadata_for("trajectory_goal/right_arm")["goal_id"]
    left_child = node.metadata_for("trajectory_goal/left_arm")["goal_id"]

    adapter.handle_event(
        node,
        {
            "type": "INPUT",
            "id": "move_pose_cancel",
            "value": pa.array([True], type=pa.bool_()),
            "metadata": {"goal_id": "right"},
        },
        clock.next(),
    )

    assert node.ports().count("trajectory_cancel/right_arm") == 1
    assert "trajectory_cancel/left_arm" not in node.ports()
    assert node.metadata_for("trajectory_cancel/right_arm")["goal_id"] == right_child
    # Cancellation is admitted, not terminal: the canceled group keeps its slot
    # until its child trajectory action confirms termination.
    assert server.active_goal_ids == {"right_arm": "right", "left_arm": "left"}

    adapter.handle_event(
        node,
        _feedback_event("trajectory_feedback/left_arm", left_child, DUAL_POSITIONS["left_arm"]),
        clock.next(),
    )
    assert node.sent[-1][0] == "move_pose_feedback"
    assert server.active_goal_ids == {"right_arm": "right", "left_arm": "left"}

    adapter.handle_event(
        node,
        _result_event(
            "trajectory_result/right_arm", right_child, "canceled", _child_result("CANCELED")
        ),
        clock.next(),
    )
    assert node.sent[-1][0] == "move_pose_result"
    assert node.sent[-1][2] == {"goal_id": "right", "goal_status": "canceled"}
    assert MovePoseResult.from_arrow(node.sent[-1][1]).error_code == "CANCELED"
    assert server.active_goal_ids == {"left_arm": "left"}

    adapter.handle_event(node, _state_event(_dual_state()), clock.next())
    adapter.handle_event(
        node,
        _result_event("trajectory_result/left_arm", left_child, "succeeded", _child_result()),
        clock.next(),
    )
    assert server.active_goal_ids == {}
    assert node.sent[-1][2] == {"goal_id": "left", "goal_status": "succeeded"}
    assert MovePoseResult.from_arrow(node.sent[-1][1]).error_code == "SUCCESS"
    assert "trajectory_cancel/left_arm" not in node.ports()


# ------------------------------------------------------- wire format / contracts


def test_cartesian_line_goal_wire_round_trip() -> None:
    goal = CartesianLineGoal(
        group_name="right_arm",
        target_pose=Pose(x=0.32, y=-0.18, z=0.04, qx=0.0, qy=1.0, qz=0.0, qw=0.0),
        reference_frame="base_link",
        target_frame="right_tcp",
        step_m=0.004,
        step_rad=0.04,
        max_step_dq_rad=0.12,
        velocity_scale=0.3,
        acceleration_scale=0.25,
        position_tolerance_m=0.003,
        orientation_tolerance_rad=0.06,
        requested_duration_ns=1_500_000_000,
    )

    encoded = goal.to_arrow()

    assert isinstance(encoded, pa.Array)
    assert encoded.type == pa.string()
    assert len(encoded) == 1
    text = encoded[0].as_py()
    assert text == json.dumps(json.loads(text), separators=(",", ":"))
    assert " " not in text
    assert json.loads(text)["target_pose"] == {
        "x": 0.32,
        "y": -0.18,
        "z": 0.04,
        "qx": 0.0,
        "qy": 1.0,
        "qz": 0.0,
        "qw": 0.0,
    }
    assert CartesianLineGoal.from_arrow(encoded) == goal


def test_cartesian_delta_goal_wire_round_trip() -> None:
    goal = CartesianDeltaGoal(
        group_name="left_arm",
        translation_m=Vector3(x=0.01, y=-0.02, z=0.03),
        translation_frame="tcp",
        rotation_frame="base",
        axis_angle_rad=Vector3(z=0.05),
        velocity_scale=0.25,
    )

    encoded = goal.to_arrow()
    decoded = CartesianDeltaGoal.from_arrow(encoded)

    assert decoded == goal
    assert decoded.axis_angle_rad is not None
    assert decoded.axis_angle_rad.as_tuple() == pytest.approx((0.0, 0.0, 0.05))
    default = CartesianDeltaGoal(group_name="left_arm", translation_m=Vector3(z=0.01))
    assert default.axis_angle_rad is None
    assert CartesianDeltaGoal.from_arrow(default.to_arrow()).axis_angle_rad is None
    assert default.translation_frame == "base"
    assert default.rotation_frame == "tcp"


def test_cartesian_goal_wire_rejects_malformed_payloads() -> None:
    with pytest.raises(ValueError):
        CartesianLineGoal.from_arrow(pa.array(["{not-json"], type=pa.string()))
    with pytest.raises(ValueError):
        CartesianLineGoal.from_arrow(pa.array(['{"group_name": "a"}'], type=pa.string()))
    with pytest.raises(ValueError):
        CartesianLineGoal.from_arrow(pa.array(['["not-an-object"]'], type=pa.string()))
    with pytest.raises(ValueError):
        CartesianLineGoal.from_arrow(pa.array([], type=pa.string()))
    with pytest.raises(ValueError):
        CartesianDeltaGoal.from_arrow(
            pa.array(['{"group_name":"a","translation_m":{"x":0,"y":0}}'], type=pa.string())
        )
    with pytest.raises(ValueError):
        CartesianDeltaGoal(
            group_name="a", translation_m=Vector3(z=0.01), velocity_scale=1.5
        )


def test_endpoint_parses_cartesian_arguments_and_defaults() -> None:
    sent: list[tuple[str, Any]] = []
    endpoint = MotionActionEndpoint(
        lambda kind, goal_id, goal: sent.append((kind, goal)), lambda *args: None
    )
    accepted = asyncio.run(
        endpoint.start(
            ToolRequest(_line_request("right_arm", DUAL_POSES["right_arm"])),
            _operation_context("move_cartesian_line", "line"),
            _Events(),
        )
    )

    goal = sent[0][1]
    assert isinstance(goal, CartesianLineGoal)
    assert goal.reference_frame is None
    assert goal.target_frame is None
    assert goal.step_m == pytest.approx(0.005)
    assert goal.step_rad == pytest.approx(0.05)
    assert goal.max_step_dq_rad == pytest.approx(0.15)
    assert goal.velocity_scale == pytest.approx(0.35)
    assert goal.acceleration_scale == pytest.approx(0.35)
    assert goal.position_tolerance_m == pytest.approx(0.004)
    assert goal.orientation_tolerance_rad == pytest.approx(0.08)
    assert goal.requested_duration_ns is None
    assert accepted.details == {
        "goal_id": goal_id_for_key(ToolExecutionKey("line", "attempt")),
        "group_name": "right_arm",
        "idempotent": False,
    }

    delta = asyncio.run(
        endpoint.start(
            ToolRequest(
                {
                    "group_name": "left_arm",
                    "translation_m": {"x": 0.0, "y": 0.0, "z": 0.02},
                }
            ),
            _operation_context("move_cartesian_delta", "delta"),
            _Events(),
        )
    )
    delta_goal = sent[1][1]
    assert isinstance(delta_goal, CartesianDeltaGoal)
    assert delta_goal.translation_frame == "base"
    assert delta_goal.rotation_frame == "tcp"
    assert delta_goal.axis_angle_rad is None
    assert delta_goal.velocity_scale == pytest.approx(0.30)
    assert delta.details["group_name"] == "left_arm"


def test_endpoint_rejects_invalid_cartesian_arguments() -> None:
    endpoint = MotionActionEndpoint(lambda *args: None, lambda *args: None)

    def reject(arguments: dict[str, Any], operation: str, invocation: str) -> str:
        with pytest.raises(ToolEndpointError) as captured:
            asyncio.run(
                endpoint.start(
                    ToolRequest(arguments),
                    _operation_context(operation, invocation),
                    _Events(),
                )
            )
        return captured.value.error.code

    assert reject({}, "move_cartesian_line", "missing") == "MOTION_INVALID_GOAL"
    assert (
        reject(
            _line_request("right_arm", DUAL_POSES["right_arm"], velocity_scale=1.5),
            "move_cartesian_line",
            "scale",
        )
        == "MOTION_INVALID_GOAL"
    )
    assert (
        reject(
            _line_request("right_arm", DUAL_POSES["right_arm"], step_m=0.0),
            "move_cartesian_line",
            "step",
        )
        == "MOTION_INVALID_GOAL"
    )
    assert (
        reject(
            _line_request("right_arm", DUAL_POSES["right_arm"], unexpected=True),
            "move_cartesian_line",
            "extra",
        )
        == "MOTION_INVALID_GOAL"
    )
    assert (
        reject(
            {
                "group_name": "right_arm",
                "translation_m": {"x": 0.0, "y": 0.0},
            },
            "move_cartesian_delta",
            "vector",
        )
        == "MOTION_INVALID_GOAL"
    )
    assert (
        reject(
            {
                "group_name": "right_arm",
                "translation_m": {"x": 0.0, "y": 0.0, "z": "inf"},
            },
            "move_cartesian_delta",
            "non-numeric",
        )
        == "MOTION_INVALID_GOAL"
    )


def test_endpoint_rejects_non_finite_cartesian_numbers() -> None:
    """`ToolRequest` already rejects non-finite JSON numbers, so drive the endpoint directly."""
    endpoint = MotionActionEndpoint(lambda *args: None, lambda *args: None)
    request = SimpleNamespace(
        arguments={
            "group_name": "right_arm",
            "translation_m": {"x": 0.0, "y": 0.0, "z": float("inf")},
        }
    )

    with pytest.raises(ToolEndpointError) as captured:
        asyncio.run(
            endpoint.start(
                request,  # type: ignore[arg-type]
                _operation_context("move_cartesian_delta", "non-finite"),
                _Events(),
            )
        )

    assert captured.value.error.code == "MOTION_INVALID_GOAL"
    assert "finite" in captured.value.error.message


def test_action_descriptor_keeps_four_cancellable_actions() -> None:
    assert ACTION_DESCRIPTOR.endpoint_id == "motion.server"
    assert {operation.name for operation in ACTION_DESCRIPTOR.operations} == {
        "move_joints",
        "move_pose",
        "move_cartesian_line",
        "move_cartesian_delta",
    }
    assert all(operation.max_concurrency == 8 for operation in ACTION_DESCRIPTOR.operations)
    assert all(operation.cancellable for operation in ACTION_DESCRIPTOR.operations)


# ---------------------------------------------------- trajectory parameterization


def _joint_polyline_distance(waypoints: tuple[tuple[float, ...], ...], q: Any) -> float:
    point = np.asarray(q, dtype=np.float64)
    best = math.inf
    for lower, upper in zip(waypoints, waypoints[1:], strict=False):
        start = np.asarray(lower, dtype=np.float64)
        end = np.asarray(upper, dtype=np.float64)
        direction = end - start
        length_squared = float(direction @ direction)
        if length_squared == 0.0:
            best = min(best, float(np.linalg.norm(point - start)))
            continue
        alpha = float(np.clip((point - start) @ direction / length_squared, 0.0, 1.0))
        best = min(best, float(np.linalg.norm(point - (start + alpha * direction))))
    return best


def test_waypoint_quintic_trajectory_follows_the_path_inside_limits() -> None:
    waypoints = ((0.0, 0.0), (0.1, -0.05), (0.2, 0.1), (0.3, 0.05))
    planned = plan_waypoint_quintic_trajectory(
        joint_names=("j1", "j2"),
        waypoints_q=waypoints,
        max_velocity=(1.0, 1.0),
        max_acceleration=(2.0, 2.0),
        velocity_scale=0.5,
        acceleration_scale=0.5,
        sample_period_ns=10_000_000,
        requested_duration_ns=None,
    )

    points = planned.trajectory.points
    assert points[0].positions == pytest.approx(list(waypoints[0]))
    assert points[-1].positions == pytest.approx(list(waypoints[-1]))
    assert points[0].velocities == pytest.approx([0.0, 0.0], abs=1e-12)
    assert points[-1].velocities == pytest.approx([0.0, 0.0], abs=1e-12)
    assert points[-1].time_from_start_ns == planned.duration_ns
    assert all(
        earlier.time_from_start_ns < later.time_from_start_ns
        for earlier, later in zip(points, points[1:], strict=False)
    )
    for point in points:
        assert _joint_polyline_distance(waypoints, point.positions) < 1e-9
        assert all(abs(velocity) <= 1.0 * 0.5 + 1e-9 for velocity in point.velocities)

    pairs = list(zip(waypoints, waypoints[1:], strict=False))
    segments = len(waypoints) - 1
    peak = [
        segments * max(abs(upper[index] - lower[index]) for lower, upper in pairs)
        for index in range(2)
    ]
    duration_s = planned.duration_ns / 1_000_000_000.0
    for index, (velocity, acceleration) in enumerate(zip((1.0, 1.0), (2.0, 2.0), strict=True)):
        assert peak[index] * 1.875 / duration_s <= velocity * 0.5 + 1e-9
        assert (
            peak[index] * (10.0 / math.sqrt(3.0)) / duration_s**2
            <= acceleration * 0.5 + 1e-9
        )


def test_waypoint_quintic_trajectory_validates_the_path() -> None:
    with pytest.raises(TrajectoryGenerationError, match="at least two"):
        plan_waypoint_quintic_trajectory(
            joint_names=("j1",),
            waypoints_q=((0.0,),),
            max_velocity=(1.0,),
            max_acceleration=(1.0,),
            velocity_scale=0.5,
            acceleration_scale=0.5,
            sample_period_ns=10_000_000,
            requested_duration_ns=None,
        )
    with pytest.raises(TrajectoryGenerationError, match="match the non-empty joint group"):
        plan_waypoint_quintic_trajectory(
            joint_names=("j1", "j2"),
            waypoints_q=((0.0, 0.0), (0.1,)),
            max_velocity=(1.0, 1.0),
            max_acceleration=(1.0, 1.0),
            velocity_scale=0.5,
            acceleration_scale=0.5,
            sample_period_ns=10_000_000,
            requested_duration_ns=None,
        )
    with pytest.raises(TrajectoryGenerationError, match="below feasible minimum"):
        plan_waypoint_quintic_trajectory(
            joint_names=("j1",),
            waypoints_q=((0.0,), (1.0,)),
            max_velocity=(1.0,),
            max_acceleration=(1.0,),
            velocity_scale=1.0,
            acceleration_scale=1.0,
            sample_period_ns=10_000_000,
            requested_duration_ns=1,
        )
    hold = plan_waypoint_quintic_trajectory(
        joint_names=("j1",),
        waypoints_q=((0.2,), (0.2,)),
        max_velocity=(1.0,),
        max_acceleration=(1.0,),
        velocity_scale=1.0,
        acceleration_scale=1.0,
        sample_period_ns=10_000_000,
        requested_duration_ns=None,
    )
    assert hold.duration_ns == 10_000_000
    assert len(hold.trajectory.points) == 2
    assert all(not point.accelerations for point in hold.trajectory.points)


# ------------------------------------------------------------- configuration


def test_group_trajectory_port_defaults_to_false_until_opted_in() -> None:
    single = MotionServerConfig(groups={"right_arm": _group("right_arm", RIGHT_JOINTS, "tcp")})
    assert single.use_group_trajectory_ports is False

    dual_default = MotionServerConfig(
        groups={
            "right_arm": _group("right_arm", RIGHT_JOINTS, "right_tcp"),
            "left_arm": _group("left_arm", LEFT_JOINTS, "left_tcp"),
        }
    )
    assert dual_default.use_group_trajectory_ports is False

    dual_opted_in = MotionServerConfig(
        groups={
            "right_arm": _group("right_arm", RIGHT_JOINTS, "right_tcp"),
            "left_arm": _group("left_arm", LEFT_JOINTS, "left_tcp"),
        },
        use_group_trajectory_ports=True,
    )
    assert dual_opted_in.use_group_trajectory_ports is True

    flat = MotionServerConfig(
        groups={
            "right_arm": _group("right_arm", RIGHT_JOINTS, "right_tcp"),
            "left_arm": _group("left_arm", LEFT_JOINTS, "left_tcp"),
        },
        use_group_trajectory_ports=False,
    )
    assert flat.use_group_trajectory_ports is False

    with pytest.raises(ValueError, match="must be a boolean"):
        MotionServerConfig(
            groups={"right_arm": _group("right_arm", RIGHT_JOINTS, "tcp")},
            use_group_trajectory_ports="yes",  # type: ignore[arg-type]
        )


def test_config_parses_the_group_trajectory_port_switch() -> None:
    mapping: dict[str, Any] = {
        "use_group_trajectory_ports": False,
        "groups": {
            "arm": {
                "joint_names": ["j1", "j2"],
                "urdf_path": "robot.urdf",
                "base_frame": "base",
                "tip_frame": "tcp",
                "max_velocity": {"j1": 1.0, "j2": 2.0},
                "max_acceleration": {"j1": 3.0, "j2": 4.0},
            }
        },
    }
    config = motion_server_config_from_mapping(mapping)
    assert config.use_group_trajectory_ports is False

    mapping["use_group_trajectory_ports"] = "nope"
    with pytest.raises(ValueError, match="must be a boolean"):
        motion_server_config_from_mapping(mapping)
