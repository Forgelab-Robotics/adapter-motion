from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from forge_msgs import JointTrajectory, JointTrajectoryPoint

# Peak magnitudes of the normalized quintic progress function u(tau) and its
# derivatives on tau in [0, 1]. They turn a path length into an exact bound.
_MAX_QUINTIC_VELOCITY = 1.875
_MAX_QUINTIC_ACCELERATION = 10.0 / math.sqrt(3.0)


class TrajectoryGenerationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PlannedTrajectory:
    trajectory: JointTrajectory
    duration_ns: int
    minimum_duration_ns: int


def plan_quintic_trajectory(
    *,
    joint_names: tuple[str, ...],
    start_positions: tuple[float, ...],
    target_positions: tuple[float, ...],
    max_velocity: tuple[float, ...],
    max_acceleration: tuple[float, ...],
    velocity_scale: float,
    acceleration_scale: float,
    sample_period_ns: int,
    requested_duration_ns: int | None,
    max_points: int = 10_000,
) -> PlannedTrajectory:
    size = len(joint_names)
    vectors = (start_positions, target_positions, max_velocity, max_acceleration)
    if size == 0 or any(len(vector) != size for vector in vectors):
        raise TrajectoryGenerationError("trajectory vectors must match the non-empty joint group")
    _validate_scales(velocity_scale, acceleration_scale)
    _validate_sampling(sample_period_ns, max_points)

    minimum_s = 0.0
    deltas: list[float] = []
    for start, target, velocity, acceleration in zip(
        start_positions,
        target_positions,
        max_velocity,
        max_acceleration,
        strict=True,
    ):
        values = (start, target, velocity, acceleration)
        if any(not math.isfinite(value) for value in values):
            raise TrajectoryGenerationError("trajectory inputs must be finite")
        if velocity <= 0.0 or acceleration <= 0.0:
            raise TrajectoryGenerationError(
                "joint velocity and acceleration limits must be positive"
            )
        delta = target - start
        distance = abs(delta)
        deltas.append(delta)
        velocity_duration = _MAX_QUINTIC_VELOCITY * distance / (velocity * velocity_scale)
        acceleration_duration = math.sqrt(
            _MAX_QUINTIC_ACCELERATION * distance / (acceleration * acceleration_scale)
        )
        minimum_s = max(minimum_s, velocity_duration, acceleration_duration)

    duration_ns, segment_count = _resolve_duration(
        minimum_s=minimum_s,
        requested_duration_ns=requested_duration_ns,
        sample_period_ns=sample_period_ns,
        max_points=max_points,
    )
    duration_s = duration_ns / 1_000_000_000.0
    points: list[JointTrajectoryPoint] = []
    previous_time = -1
    for index in range(segment_count + 1):
        time_ns = duration_ns if index == segment_count else index * duration_ns // segment_count
        if time_ns <= previous_time:
            raise TrajectoryGenerationError("trajectory sample times are not strictly increasing")
        previous_time = time_ns
        tau = index / segment_count
        scale = _quintic_position_scale(tau)
        scale_rate = _quintic_velocity_scale(tau) / duration_s
        points.append(
            JointTrajectoryPoint(
                positions=[
                    start + scale * delta
                    for start, delta in zip(start_positions, deltas, strict=True)
                ],
                velocities=[scale_rate * delta for delta in deltas],
                accelerations=[],
                effort=[],
                time_from_start_ns=time_ns,
            )
        )
    return PlannedTrajectory(
        trajectory=JointTrajectory(joint_names=list(joint_names), points=points),
        duration_ns=duration_ns,
        minimum_duration_ns=_minimum_duration_ns(minimum_s, sample_period_ns),
    )


def plan_waypoint_quintic_trajectory(
    *,
    joint_names: tuple[str, ...],
    waypoints_q: Sequence[Sequence[float]],
    max_velocity: tuple[float, ...],
    max_acceleration: tuple[float, ...],
    velocity_scale: float,
    acceleration_scale: float,
    sample_period_ns: int,
    requested_duration_ns: int | None,
    max_points: int = 10_000,
) -> PlannedTrajectory:
    """Time-parameterize a dense joint waypoint path without discarding it.

    The planned Cartesian line is a piecewise-linear joint path
    ``q(u)`` with ``u = 0..1``. Instead of collapsing it into one joint-space
    straight line, the quintic progress function ``u(tau)`` is sampled and each
    sample is taken from the matching path segment, so the executed joint path
    stays on the planned straight line:

    ``q(u) = q_k + frac * (q_{k+1} - q_k)`` for ``u * N == k + frac``

    With ``dq/du = N * (q_{k+1} - q_k)`` and ``du/dt = u'(tau) / duration`` the
    exact chain rule gives ``dq/dt = (dq/du) * (du/dt)``. The duration is chosen
    so the peak velocity and acceleration stay inside the scaled joint limits.
    """

    size = len(joint_names)
    if size == 0:
        raise TrajectoryGenerationError("trajectory vectors must match the non-empty joint group")
    path = tuple(tuple(float(value) for value in waypoint) for waypoint in waypoints_q)
    if len(path) < 2:
        raise TrajectoryGenerationError("waypoint path must contain at least two configurations")
    if any(len(waypoint) != size for waypoint in path):
        raise TrajectoryGenerationError("trajectory vectors must match the non-empty joint group")
    if len(max_velocity) != size or len(max_acceleration) != size:
        raise TrajectoryGenerationError("trajectory vectors must match the non-empty joint group")
    if any(not math.isfinite(value) for waypoint in path for value in waypoint):
        raise TrajectoryGenerationError("trajectory inputs must be finite")
    _validate_scales(velocity_scale, acceleration_scale)
    _validate_sampling(sample_period_ns, max_points)

    segments = [
        tuple(target - start for start, target in zip(lower, upper, strict=True))
        for lower, upper in zip(path, path[1:], strict=False)
    ]
    path_segments = len(segments)
    # dq/du for the fastest joint over the whole path.
    peak_du = [
        path_segments * max(abs(segment[index]) for segment in segments)
        for index in range(size)
    ]
    minimum_s = 0.0
    for index, (velocity, acceleration) in enumerate(
        zip(max_velocity, max_acceleration, strict=True)
    ):
        if not math.isfinite(velocity) or not math.isfinite(acceleration):
            raise TrajectoryGenerationError("trajectory inputs must be finite")
        if velocity <= 0.0 or acceleration <= 0.0:
            raise TrajectoryGenerationError(
                "joint velocity and acceleration limits must be positive"
            )
        velocity_duration = _MAX_QUINTIC_VELOCITY * peak_du[index] / (
            velocity * velocity_scale
        )
        acceleration_duration = math.sqrt(
            _MAX_QUINTIC_ACCELERATION * peak_du[index] / (acceleration * acceleration_scale)
        )
        minimum_s = max(minimum_s, velocity_duration, acceleration_duration)

    duration_ns, segment_count = _resolve_duration(
        minimum_s=minimum_s,
        requested_duration_ns=requested_duration_ns,
        sample_period_ns=sample_period_ns,
        max_points=max_points,
    )
    duration_s = duration_ns / 1_000_000_000.0
    points: list[JointTrajectoryPoint] = []
    previous_time = -1
    for index in range(segment_count + 1):
        time_ns = duration_ns if index == segment_count else index * duration_ns // segment_count
        if time_ns <= previous_time:
            raise TrajectoryGenerationError("trajectory sample times are not strictly increasing")
        previous_time = time_ns
        tau = index / segment_count
        progress = min(1.0, max(0.0, _quintic_position_scale(tau)))
        scaled = progress * path_segments
        segment_index = min(path_segments - 1, int(scaled))
        fraction = min(1.0, max(0.0, scaled - segment_index))
        segment = segments[segment_index]
        progress_rate = _quintic_velocity_scale(tau) / duration_s
        points.append(
            JointTrajectoryPoint(
                positions=[
                    lower + fraction * delta
                    for lower, delta in zip(path[segment_index], segment, strict=True)
                ],
                velocities=[path_segments * delta * progress_rate for delta in segment],
                accelerations=[],
                effort=[],
                time_from_start_ns=time_ns,
            )
        )
    return PlannedTrajectory(
        trajectory=JointTrajectory(joint_names=list(joint_names), points=points),
        duration_ns=duration_ns,
        minimum_duration_ns=_minimum_duration_ns(minimum_s, sample_period_ns),
    )


def _validate_scales(velocity_scale: float, acceleration_scale: float) -> None:
    if not 0.0 < velocity_scale <= 1.0 or not 0.0 < acceleration_scale <= 1.0:
        raise TrajectoryGenerationError("trajectory scales must be in the interval (0, 1]")


def _validate_sampling(sample_period_ns: int, max_points: int) -> None:
    if sample_period_ns <= 0 or max_points < 2:
        raise TrajectoryGenerationError("sample period and max_points must be positive")


def _minimum_duration_ns(minimum_s: float, sample_period_ns: int) -> int:
    return max(sample_period_ns, math.ceil(minimum_s * 1_000_000_000.0))


def _resolve_duration(
    *,
    minimum_s: float,
    requested_duration_ns: int | None,
    sample_period_ns: int,
    max_points: int,
) -> tuple[int, int]:
    minimum_duration_ns = _minimum_duration_ns(minimum_s, sample_period_ns)
    if requested_duration_ns is None:
        duration_ns = minimum_duration_ns
    else:
        if requested_duration_ns < minimum_duration_ns:
            raise TrajectoryGenerationError(
                f"requested duration {requested_duration_ns} ns is below feasible minimum "
                f"{minimum_duration_ns} ns"
            )
        duration_ns = requested_duration_ns
    segment_count = max(1, math.ceil(duration_ns / sample_period_ns))
    if segment_count + 1 > max_points:
        raise TrajectoryGenerationError(
            f"trajectory requires {segment_count + 1} points, exceeding limit {max_points}"
        )
    return duration_ns, segment_count


def _quintic_position_scale(tau: float) -> float:
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def _quintic_velocity_scale(tau: float) -> float:
    return 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4


__all__ = [
    "PlannedTrajectory",
    "TrajectoryGenerationError",
    "plan_quintic_trajectory",
    "plan_waypoint_quintic_trajectory",
]
