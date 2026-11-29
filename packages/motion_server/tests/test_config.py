from __future__ import annotations

from pathlib import Path

import pytest
from forge_motion_server.config import (
    MotionGroupConfig,
    MotionServerConfig,
    load_config,
    motion_server_config_from_mapping,
)


def test_omitted_ik_settings_load_the_validated_defaults() -> None:
    mapping = _mapping()
    mapping.pop("planning_timeout_ms")
    config = motion_server_config_from_mapping(mapping)
    group = config.groups["arm"]
    assert config.planning_timeout_ns == 1_000_000_000
    assert MotionServerConfig(groups=config.groups).planning_timeout_ns == 1_000_000_000
    assert group.ik_position_tolerance_scale == 0.5
    assert group.ik_position_tolerance_max_m == 0.002
    assert group.ik_orientation_weight == 0.01
    assert group.ik_damping == 0.1
    assert group.ik_max_attempts == 12
    assert group.ik_attempt_timeout_ms == 80
    assert group.ik_seed_perturbation_rad == 0.35
    assert group.delta_stationary_window_ns == 60_000_000
    assert group.delta_stationary_max_velocity == 0.02


def test_group_parses_and_validates_the_delta_stationary_window() -> None:
    mapping = _mapping()
    mapping["groups"]["arm"].update(
        {
            "delta_stationary_window_ms": 80,
            "delta_stationary_max_velocity": 0.01,
        }
    )
    group = motion_server_config_from_mapping(mapping).groups["arm"]
    assert group.delta_stationary_window_ns == 80_000_000
    assert group.delta_stationary_max_velocity == 0.01

    bad_window = _mapping()
    bad_window["groups"]["arm"]["delta_stationary_window_ms"] = 0
    with pytest.raises(ValueError, match="delta_stationary_window_ms"):
        motion_server_config_from_mapping(bad_window)

    bad_velocity = _mapping()
    bad_velocity["groups"]["arm"]["delta_stationary_max_velocity"] = -0.5
    with pytest.raises(ValueError, match="delta_stationary_max_velocity"):
        motion_server_config_from_mapping(bad_velocity)

    unknown = _mapping()
    unknown["groups"]["arm"]["delta_stationary_window"] = 1
    with pytest.raises(ValueError, match="unknown group"):
        motion_server_config_from_mapping(unknown)


def test_group_config_rejects_invalid_delta_stationary_values() -> None:
    config = motion_server_config_from_mapping(_mapping())
    group = config.groups["arm"]
    with pytest.raises(ValueError, match="delta_stationary_window_ns"):
        MotionGroupConfig(
            name=group.name,
            joint_names=group.joint_names,
            urdf_path=group.urdf_path,
            base_frame=group.base_frame,
            tip_frame=group.tip_frame,
            max_velocity=group.max_velocity,
            max_acceleration=group.max_acceleration,
            delta_stationary_window_ns=0,
        )
    with pytest.raises(ValueError, match="delta_stationary_max_velocity"):
        MotionGroupConfig(
            name=group.name,
            joint_names=group.joint_names,
            urdf_path=group.urdf_path,
            base_frame=group.base_frame,
            tip_frame=group.tip_frame,
            max_velocity=group.max_velocity,
            max_acceleration=group.max_acceleration,
            delta_stationary_max_velocity=-0.01,
        )
    # A zero threshold is meaningful: it demands a perfect standstill.
    still = MotionGroupConfig(
        name=group.name,
        joint_names=group.joint_names,
        urdf_path=group.urdf_path,
        base_frame=group.base_frame,
        tip_frame=group.tip_frame,
        max_velocity=group.max_velocity,
        max_acceleration=group.max_acceleration,
        delta_stationary_max_velocity=0.0,
    )
    assert still.delta_stationary_max_velocity == 0.0


def test_explicit_ik_settings_override_defaults() -> None:
    mapping = _mapping()
    settings = {
        "ik_position_tolerance_scale": 0.25,
        "ik_position_tolerance_max_m": 0.001,
        "ik_orientation_weight": 0.04,
        "ik_damping": 0.05,
        "ik_max_attempts": 3,
        "ik_attempt_timeout_ms": 25,
        "ik_seed_perturbation_rad": 0.1,
    }
    mapping["groups"]["arm"].update(settings)
    config = motion_server_config_from_mapping(mapping)
    assert config.planning_timeout_ns == 75_000_000
    for name, value in settings.items():
        assert getattr(config.groups["arm"], name) == value


def _mapping() -> dict:
    return {
        "state_timeout_ms": 150,
        "planning_timeout_ms": 75,
        "execution_timeout_margin_ms": 1500,
        "final_state_timeout_ms": 250,
        "child_cancel_retry_ms": 80,
        "child_cancel_timeout_ms": 500,
        "result_cache_size": 16,
        "groups": {
            "arm": {
                "joint_names": ["j1", "j2"],
                "urdf_path": "robot.urdf",
                "base_frame": "base",
                "tip_frame": "tcp",
                "max_velocity": {"j1": 1.0, "j2": 2.0},
                "max_acceleration": {"j1": 3.0, "j2": 4.0},
                "trajectory_sample_period_ms": 25,
            }
        },
    }


def test_config_preserves_joint_order_and_resolves_urdf(tmp_path: Path) -> None:
    config = motion_server_config_from_mapping(_mapping(), base_path=tmp_path)
    group = config.groups["arm"]

    assert group.joint_names == ("j1", "j2")
    assert group.max_velocity == (1.0, 2.0)
    assert group.max_acceleration == (3.0, 4.0)
    assert group.urdf_path == (tmp_path / "robot.urdf").resolve()
    assert group.trajectory_sample_period_ns == 25_000_000
    assert config.state_timeout_ns == 150_000_000
    assert config.execution_timeout_margin_ns == 1_500_000_000
    assert config.final_state_timeout_ns == 250_000_000
    assert config.child_cancel_retry_ns == 80_000_000


def test_config_rejects_unknown_and_incomplete_limit_maps() -> None:
    mapping = _mapping()
    mapping["unexpected"] = True
    with pytest.raises(ValueError, match="unknown motion server"):
        motion_server_config_from_mapping(mapping)

    mapping = _mapping()
    del mapping["groups"]["arm"]["max_velocity"]["j2"]
    with pytest.raises(ValueError, match="missing=.*j2"):
        motion_server_config_from_mapping(mapping)

    mapping = _mapping()
    mapping["child_cancel_retry_ms"] = mapping["child_cancel_timeout_ms"]
    with pytest.raises(ValueError, match="retry_ns must be less"):
        motion_server_config_from_mapping(mapping)


def test_load_config_uses_file_directory_for_relative_urdf(tmp_path: Path) -> None:
    path = tmp_path / "motion.yaml"
    path.write_text(
        """
groups:
  arm:
    joint_names: [j1]
    urdf_path: assets/robot.urdf
    base_frame: base
    tip_frame: tcp
    max_velocity: {j1: 1.0}
    max_acceleration: {j1: 2.0}
""".strip(),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.groups["arm"].urdf_path == (tmp_path / "assets/robot.urdf").resolve()


def test_repo_root_config_example_yaml_loads_cleanly() -> None:
    from forge_motion_server.kinematics import ForgeKinematicsAdapter

    repo_root = Path(__file__).resolve().parents[3]
    example_path = repo_root / "config.example.yaml"
    assert example_path.is_file()

    config = load_config(example_path)

    assert config.state_timeout_ns == 200_000_000
    assert config.planning_timeout_ns == 1_000_000_000
    assert config.execution_timeout_margin_ns == 2_000_000_000
    assert config.final_state_timeout_ns == 200_000_000
    assert config.child_cancel_retry_ns == 100_000_000
    assert config.child_cancel_timeout_ns == 1_000_000_000
    assert config.result_cache_size == 128
    assert config.use_group_trajectory_ports is False
    assert "right_arm" in config.groups
    group = config.groups["right_arm"]
    assert group.urdf_path.is_file()
    assert group.ik_max_attempts == 12
    assert group.delta_stationary_window_ns == 60_000_000
    assert group.delta_stationary_max_velocity == 0.02
    # Verify the referenced URDF and frames also construct a live kinematic adapter.
    adapter = ForgeKinematicsAdapter(config)
    assert adapter.forward("right_arm", (0.0,) * 6) is not None
