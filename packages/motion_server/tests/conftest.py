from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from forge_motion_server.config import MotionGroupConfig, MotionServerConfig
from forge_motion_server.kinematics import (
    CartesianLineOutcome,
    ForgeKinematicsAdapter,
    InverseKinematicsOutcome,
    pose_to_matrix,
)
from forge_motion_server.server import MotionServer
from forge_msgs import MoveJointsGoal, MovePoseGoal, Pose


class FakeKinematics:
    def __init__(self) -> None:
        self.inverse_outcome = InverseKinematicsOutcome(
            status="SUCCESS",
            message="solved",
            positions=(0.2, -0.1, 0.3),
        )
        self.inverse_calls = 0
        self.line_calls = 0

    def validate_positions(self, group_name: str, positions: tuple[float, ...]) -> None:
        if group_name != "arm":
            raise ValueError("unknown group")
        if len(positions) != 3 or any(abs(value) > 2.0 for value in positions):
            raise ValueError("position outside fake joint limits")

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
        self.inverse_calls += 1
        return self.inverse_outcome

    def forward(self, group_name: str, positions: tuple[float, ...]) -> Pose:
        return Pose(x=positions[0], y=positions[1], z=positions[2])

    def forward_matrix(self, group_name: str, positions: tuple[float, ...]) -> np.ndarray:
        return pose_to_matrix(self.forward(group_name, positions))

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
        self.line_calls += 1
        self.validate_positions(group_name, start_positions)
        waypoints = (tuple(float(value) for value in start_positions),) * 2
        return CartesianLineOutcome(
            ok=True,
            error_code=None,
            waypoints=waypoints,
            max_step_dq_rad=0.0,
            failed_fraction=None,
        )


@pytest.fixture
def adapter() -> ForgeKinematicsAdapter:
    """Real six-joint bounded arm used by the IK, Cartesian and preflight suites."""
    group = MotionGroupConfig(
        name="piper_arm",
        joint_names=tuple(f"joint{i}" for i in range(1, 7)),
        urdf_path=Path(__file__).parent / "fixtures" / "bounded_arm.urdf",
        base_frame="arm_base",
        tip_frame="tcp",
        max_velocity=(1.5,) * 6,
        max_acceleration=(3.0,) * 6,
        ik_max_solution_joint_displacement=8.0,
    )
    return ForgeKinematicsAdapter(MotionServerConfig(groups={"piper_arm": group}))


@pytest.fixture
def group_config() -> MotionGroupConfig:
    return MotionGroupConfig(
        name="arm",
        joint_names=("j1", "j2", "j3"),
        urdf_path=Path("unused.urdf"),
        base_frame="base",
        tip_frame="tcp",
        max_velocity=(1.0, 1.0, 1.0),
        max_acceleration=(2.0, 2.0, 2.0),
        trajectory_sample_period_ns=20_000_000,
        start_velocity_tolerance=0.1,
        final_joint_tolerance=0.03,
        final_position_tolerance_m=0.02,
        final_orientation_tolerance_rad=0.05,
    )


@pytest.fixture
def server_config(group_config: MotionGroupConfig) -> MotionServerConfig:
    return MotionServerConfig(
        groups={"arm": group_config},
        state_timeout_ns=200_000_000,
        planning_timeout_ns=50_000_000,
        child_cancel_retry_ns=20_000_000,
        child_cancel_timeout_ns=100_000_000,
        result_cache_size=4,
    )


@pytest.fixture
def fake_kinematics() -> FakeKinematics:
    return FakeKinematics()


@pytest.fixture
def server(server_config: MotionServerConfig, fake_kinematics: FakeKinematics) -> MotionServer:
    return MotionServer(server_config, fake_kinematics)


@pytest.fixture
def joints_goal() -> MoveJointsGoal:
    return MoveJointsGoal(
        group_name="arm",
        joint_names=["j1", "j2", "j3"],
        positions=[0.3, -0.2, 0.1],
        velocity_scale=0.8,
        acceleration_scale=0.7,
        requested_duration_ns=None,
    )


@pytest.fixture
def pose_goal() -> MovePoseGoal:
    return MovePoseGoal(
        group_name="arm",
        reference_frame="base",
        target_frame="tcp",
        target_pose=Pose(x=0.2, y=-0.1, z=0.3),
        velocity_scale=0.8,
        acceleration_scale=0.7,
        requested_duration_ns=None,
        position_tolerance_m=0.02,
        orientation_tolerance_rad=0.05,
    )
