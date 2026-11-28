from __future__ import annotations

import pytest
from forge_motion_server.state_cache import JointStateCache
from forge_msgs import JointState


def _state(
    positions: tuple[float, ...] = (0.0, 0.0),
    velocities: tuple[float, ...] | None = None,
    names: tuple[str, ...] = ("j1", "j2"),
) -> JointState:
    return JointState(
        name=list(names),
        position=[float(value) for value in positions],
        velocity=[] if velocities is None else [float(value) for value in velocities],
        effort=[],
    )


def test_cache_reorders_extra_joints_and_estimates_velocity() -> None:
    cache = JointStateCache()
    cache.update(
        JointState(
            name=["extra", "j2", "j1"],
            position=[4.0, 0.0, 0.0],
            velocity=[],
            effort=[],
        ),
        0,
    )
    cache.update(
        JointState(
            name=["j2", "j1", "extra"],
            position=[-0.1, 0.2, 4.0],
            velocity=[],
            effort=[],
        ),
        100_000_000,
    )

    snapshot = cache.snapshot(("j1", "j2"), 100_000_000, 200_000_000)

    assert snapshot is not None
    assert snapshot.positions == (0.2, -0.1)
    assert snapshot.velocities == pytest.approx((2.0, -1.0))
    assert snapshot.version == 2


def test_cache_rejects_missing_and_stale_state() -> None:
    cache = JointStateCache()
    cache.update(
        JointState(name=["j1"], position=[0.0], velocity=[0.0], effort=[]),
        10,
    )

    with pytest.raises(ValueError, match="missing"):
        cache.snapshot(("j1", "j2"), 10, 100)
    assert cache.snapshot(("j1",), 111, 100) is None


def test_cache_buffers_a_bounded_history() -> None:
    cache = JointStateCache(history_duration_ns=100_000_000, max_frames=3)
    for now_ns in (0, 50_000_000, 100_000_000, 200_000_000, 250_000_000):
        cache.update(_state(), now_ns)
    assert cache.sample_count == 2
    assert cache.history_duration_ns == 100_000_000

    capped = JointStateCache(max_frames=2)
    for now_ns in (0, 10, 20, 30):
        capped.update(_state(), now_ns)
    assert capped.sample_count == 2

    with pytest.raises(ValueError, match="history_duration_ns"):
        JointStateCache(history_duration_ns=0)
    with pytest.raises(ValueError, match="max_frames"):
        JointStateCache(max_frames=1)


def test_cache_requires_a_continuous_stationary_window() -> None:
    cache = JointStateCache()
    cache.update(_state(), 0)
    # A single sample can never certify a 60 ms standstill.
    assert cache.is_stationary(("j1", "j2"), now_ns=0) is False
    # A history shorter than the window is not enough either.
    cache.update(_state(), 30_000_000)
    assert cache.is_stationary(("j1", "j2"), now_ns=30_000_000) is False
    # Three frames spanning 60 ms are.
    cache.update(_state(), 60_000_000)
    assert cache.is_stationary(("j1", "j2"), now_ns=60_000_000) is True
    assert cache.moving_joints(("j1", "j2"), now_ns=60_000_000) == ()

    with pytest.raises(ValueError, match="joint_names"):
        cache.is_stationary((), now_ns=60_000_000)
    with pytest.raises(ValueError, match="window_ns"):
        cache.is_stationary(("j1",), now_ns=60_000_000, window_ns=0)
    with pytest.raises(TypeError, match="max_abs_velocity"):
        cache.is_stationary(("j1",), now_ns=60_000_000, max_abs_velocity="fast")
    with pytest.raises(ValueError, match="max_abs_velocity"):
        cache.is_stationary(("j1",), now_ns=60_000_000, max_abs_velocity=-1.0)


def test_cache_stationary_window_rejects_a_damped_oscillation_turnaround() -> None:
    cache = JointStateCache()
    cache.update(_state(), 0)
    cache.update(_state(velocities=(0.08, 0.0)), 30_000_000)
    cache.update(_state(), 60_000_000)

    # The latest sample is still, so a single-sample check would have said "go".
    snapshot = cache.snapshot(("j1", "j2"), 60_000_000, 200_000_000)
    assert snapshot is not None
    assert snapshot.velocities == pytest.approx((0.0, 0.0))
    assert cache.is_stationary(("j1", "j2"), now_ns=60_000_000) is False
    assert cache.moving_joints(("j1", "j2"), now_ns=60_000_000) == ("j1",)

    # Only a window that has fully drained the moving sample certifies stillness.
    cache.update(_state(), 90_000_000)
    assert cache.is_stationary(("j1", "j2"), now_ns=90_000_000) is False
    assert (
        cache.is_stationary(("j1", "j2"), now_ns=90_000_000, window_ns=30_000_000) is True
    )


def test_cache_stationary_window_rejects_stale_and_unknown_state() -> None:
    cache = JointStateCache()
    cache.update(_state(), 0)
    cache.update(_state(), 30_000_000)
    cache.update(_state(), 60_000_000)

    assert cache.is_stationary(("j1",), now_ns=60_000_000, max_age_ns=10_000_000) is True
    assert cache.is_stationary(("j1",), now_ns=1_000_000_000) is False
    # A joint the buffered state never reported cannot be certified still.
    assert cache.is_stationary(("j1", "j9"), now_ns=60_000_000) is False
    assert cache.moving_joints(("j1", "j9"), now_ns=60_000_000) == ("j9",)


def test_cache_stationary_window_is_anchored_on_the_latest_sample() -> None:
    """A 75 ms old but still state must keep its whole 60 ms window.

    ``robot_router`` forwards a 2.76 MB camera frame at 15 Hz, so the newest proprio
    state is legitimately 45-80 ms old while ``max_age_ns`` (200 ms) certifies it as
    live; anchoring the window on ``now_ns`` would shrink the covered span.
    """

    cache = JointStateCache()
    for now_ns in (0, 20_000_000, 40_000_000, 60_000_000):
        cache.update(_state(), now_ns)

    assert (
        cache.is_stationary(
            ("j1", "j2"),
            now_ns=135_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is True
    )
    assert cache.moving_joints(("j1", "j2"), now_ns=135_000_000) == ()
    # 205 ms of age exceeds max_age_ns: freshness, not the anchor, must reject it.
    assert (
        cache.is_stationary(
            ("j1", "j2"),
            now_ns=265_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is False
    )


def test_cache_stationary_window_keeps_a_straddling_sample() -> None:
    """Samples at 0 ms and 65 ms still cover a full 60 ms window."""

    cache = JointStateCache()
    cache.update(_state(), 0)
    cache.update(_state(), 65_000_000)

    assert (
        cache.is_stationary(
            ("j1", "j2"),
            now_ns=80_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is True
    )
    assert cache.moving_joints(("j1", "j2"), now_ns=80_000_000) == ()

    moving = JointStateCache()
    moving.update(_state(velocities=(0.08, 0.0)), 0)
    moving.update(_state(), 65_000_000)
    assert (
        moving.is_stationary(
            ("j1", "j2"),
            now_ns=80_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is False
    )
    # The straddling 0 ms sample is the offender, so the diagnostic must name it.
    assert moving.moving_joints(("j1", "j2"), now_ns=80_000_000) == ("j1",)


def test_cache_finite_difference_uses_a_ten_millisecond_reference() -> None:
    """A 0.2 ms burst twin must not turn a one-LSB toggle into 0.1 rad/s."""

    cache = JointStateCache()
    cache.update(_state(), 0)
    cache.update(_state(positions=(0.00002, 0.0)), 200_000)
    cache.update(_state(), 20_000_000)

    snapshot = cache.snapshot(("j1", "j2"), 20_000_000, 200_000_000)
    assert snapshot is not None
    # Differentiating against the 0.2 ms twin would report -0.1 rad/s instead.
    assert snapshot.velocities[0] == pytest.approx(-0.00002 / 0.0198)
    assert snapshot.velocities[1] == pytest.approx(0.0)


def test_cache_stationary_window_survives_the_dual_bus_burst_cadence() -> None:
    cache = JointStateCache()
    timestamps_ns = (
        0,
        200_000,
        20_000_000,
        20_200_000,
        40_000_000,
        40_200_000,
        60_000_000,
        60_200_000,
    )
    positions = (
        (0.0, 0.0),
        (0.00002, 0.0),
        (0.0, 0.0),
        (0.00002, 0.0),
        (0.0, 0.0),
        (0.00002, 0.0),
        (0.0, 0.0),
        (0.00002, 0.0),
    )
    for received_ns, position in zip(timestamps_ns, positions, strict=True):
        cache.update(_state(positions=position), received_ns)

    assert (
        cache.is_stationary(
            ("j1", "j2"),
            now_ns=60_200_000,
            window_ns=40_000_000,
            max_abs_velocity=0.002,
        )
        is True
    )
    assert (
        cache.moving_joints(("j1", "j2"), now_ns=60_200_000, window_ns=40_000_000)
        == ()
    )


def test_cache_and_compat_tree_buffer_reject_late_burst_with_moving_pre_horizon_anchor() -> None:
    """A sub-ms dual-bus burst near end must still inspect the pre-horizon anchor."""
    from pathlib import Path

    from forge_kinematics import RobotModel
    from forge_motion_server._compat_tree_buffer import KinematicTreeBuffer

    # Moving sample at t=0 ms, followed by a two-sample burst at t=65.0 ms and t=65.2 ms.
    # For window_ns=60 ms -> horizon=5.2 ms, len(overlapping)==2 ([65.0 ms, 65.2 ms]),
    # yet overlapping[0] > horizon, so the pre-horizon anchor at t=0 ms MUST be checked.
    cache = JointStateCache()
    cache.update(_state(velocities=(0.08, 0.0)), 0)
    cache.update(_state(velocities=(0.0, 0.0)), 65_000_000)
    cache.update(_state(velocities=(0.0, 0.0)), 65_200_000)

    assert (
        cache.is_stationary(
            ("j1", "j2"),
            now_ns=70_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is False
    )
    assert (
        cache.moving_joints(
            ("j1", "j2"),
            now_ns=70_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        == ("j1",)
    )

    # Also verify a gap wider than max(max_age_ns, window_ns) between the anchor and
    # the late burst is rejected even if all velocities are zero.
    gapped = JointStateCache()
    gapped.update(_state(velocities=(0.0, 0.0)), 0)
    gapped.update(_state(velocities=(0.0, 0.0)), 300_000_000)
    gapped.update(_state(velocities=(0.0, 0.0)), 300_200_000)
    assert (
        gapped.is_stationary(
            ("j1", "j2"),
            now_ns=305_000_000,
            window_ns=60_000_000,
            max_age_ns=100_000_000,
        )
        is False
    )

    # Identical verification on _compat_tree_buffer.KinematicTreeBuffer.
    urdf_path = Path(__file__).parent / "fixtures" / "bounded_arm.urdf"
    model = RobotModel.from_urdf(urdf_path)
    joint_names = tuple(f"joint{i}" for i in range(1, 7))
    tree = KinematicTreeBuffer(model)
    tree.update(
        JointState(
            name=list(joint_names),
            position=[0.0] * 6,
            velocity=[0.08, 0.0, 0.0, 0.0, 0.0, 0.0],
            effort=[],
        ),
        received_mono_ns=0,
    )
    tree.update(
        JointState(
            name=list(joint_names),
            position=[0.0] * 6,
            velocity=[0.0] * 6,
            effort=[],
        ),
        received_mono_ns=65_000_000,
    )
    tree.update(
        JointState(
            name=list(joint_names),
            position=[0.0] * 6,
            velocity=[0.0] * 6,
            effort=[],
        ),
        received_mono_ns=65_200_000,
    )
    assert (
        tree.is_stationary(
            joint_names,
            now_mono_ns=70_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is False
    )
    assert (
        tree.stationary_since_ns(
            joint_names,
            now_mono_ns=70_000_000,
            window_ns=60_000_000,
            max_abs_velocity=0.02,
            max_age_ns=200_000_000,
        )
        is None
    )

    # When the pre-horizon anchor at t=0 ms was also still, stationary_since_ns <= end - window_ns.
    still_tree = KinematicTreeBuffer(model)
    for t_ns in (0, 65_000_000, 65_200_000):
        still_tree.update(
            JointState(
                name=list(joint_names),
                position=[0.0] * 6,
                velocity=[0.0] * 6,
                effort=[],
            ),
            received_mono_ns=t_ns,
        )
    assert (
        still_tree.is_stationary(
            joint_names,
            now_mono_ns=70_000_000,
            window_ns=60_000_000,
            max_age_ns=200_000_000,
        )
        is True
    )
    since = still_tree.stationary_since_ns(
        joint_names,
        now_mono_ns=70_000_000,
        window_ns=60_000_000,
        max_abs_velocity=0.02,
        max_age_ns=200_000_000,
    )
    assert since == 0
    assert since <= 65_200_000 - 60_000_000
