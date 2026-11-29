from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from numbers import Real

from forge_msgs import JointState

_NS_PER_S = 1_000_000_000
# ``robot_router`` forwards both 50 Hz CAN buses (``can0`` + ``can1``, each ticking on
# ``dora/timer/millis/20``) as two ``proprio_state`` messages only a few hundred
# microseconds apart. Differencing across that sub-millisecond gap amplifies a one-LSB
# encoder toggle by ~100x, so a finite difference is always taken against a reference
# sample at least half a servo period old.
_MIN_VELOCITY_DIFF_NS = 10_000_000
_MAX_VELOCITY_DIFF_NS = 500_000_000
_MIN_MAX_FRAMES = 2


@dataclass(frozen=True, slots=True)
class JointStateSnapshot:
    joint_names: tuple[str, ...]
    positions: tuple[float, ...]
    velocities: tuple[float, ...]
    received_ns: int
    version: int


@dataclass(frozen=True, slots=True)
class _TimedSample:
    """One immutable buffered joint state with its reception instant."""

    received_ns: int
    positions: dict[str, float]
    velocities: dict[str, float]


def _as_ns(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer nanosecond timestamp")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


class JointStateCache:
    """Fresh named robot state cache shared by configured motion groups.

    The latest state answers freshness queries, and a bounded history answers the
    authoritative continuous stationary-window gate that an atomic Cartesian delta
    requires. The window semantics deliberately match ``KinematicTreeBuffer``: a
    single sample, a window shorter than the requested span, or any sample inside the
    window whose joint velocity exceeds the threshold all fail the gate.
    """

    def __init__(
        self,
        history_duration_ns: int = 2_000_000_000,
        max_frames: int = 256,
    ) -> None:
        history_duration_ns = _as_ns(history_duration_ns, "history_duration_ns")
        if history_duration_ns <= 0:
            raise ValueError("history_duration_ns must be greater than zero")
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise TypeError("max_frames must be an integer")
        if max_frames < _MIN_MAX_FRAMES:
            raise ValueError(f"max_frames must be at least {_MIN_MAX_FRAMES}")
        self._history_duration_ns = history_duration_ns
        self._max_frames = max_frames
        self._samples: deque[_TimedSample] = deque()
        self._positions: dict[str, float] = {}
        self._velocities: dict[str, float] = {}
        self._received_ns: int | None = None
        self._version = 0

    @property
    def received_ns(self) -> int | None:
        return self._received_ns

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def history_duration_ns(self) -> int:
        return self._history_duration_ns

    def update(self, state: JointState, now_ns: int) -> None:
        if now_ns < 0:
            raise ValueError("now_ns must be non-negative")
        if self._received_ns is not None and now_ns < self._received_ns:
            raise ValueError("now_ns must be monotonic")
        names = tuple(state.name)
        if len(set(names)) != len(names):
            raise ValueError("JointState names must be unique")
        if not state.position:
            raise ValueError("JointState.position must be complete")
        positions = dict(zip(state.name, state.position, strict=True))
        if any(not math.isfinite(float(value)) for value in positions.values()):
            raise ValueError("JointState positions must be finite")

        velocities: dict[str, float]
        if state.velocity:
            velocities = {
                name: float(value) for name, value in zip(state.name, state.velocity, strict=True)
            }
            if any(not math.isfinite(value) for value in velocities.values()):
                raise ValueError("JointState velocities must be finite")
        else:
            # Resolved against ``self._samples`` before the cache is mutated below, so
            # the reference is never the sample being added.
            velocities = self._finite_difference(positions, now_ns)

        self._positions = {name: float(value) for name, value in positions.items()}
        self._velocities = velocities
        self._received_ns = now_ns
        self._samples.append(
            _TimedSample(
                received_ns=now_ns,
                positions=dict(self._positions),
                velocities=dict(velocities),
            )
        )
        self._prune(now_ns)
        self._version += 1

    def _finite_difference(
        self, positions: dict[str, float], received_ns: int
    ) -> dict[str, float]:
        """Estimate velocities against a buffered reference at least 10 ms older.

        The newest sample is skipped whenever it is younger than
        :data:`_MIN_VELOCITY_DIFF_NS`: the two CAN buses of a dual-arm cell arrive a
        few hundred microseconds apart and differencing across that gap amplifies a
        one-LSB encoder toggle by two orders of magnitude. While the cache is still
        filling, or when every sample is younger than the floor, the newest sample is
        used; a non-positive or absurdly wide interval yields a still estimate.
        """

        zeros = {name: 0.0 for name in positions}
        if not self._samples:
            return zeros
        reference = self._velocity_reference(received_ns)
        dt_ns = received_ns - reference.received_ns
        if dt_ns <= 0 or dt_ns > _MAX_VELOCITY_DIFF_NS:
            return zeros
        dt_s = dt_ns / _NS_PER_S
        return {
            name: (float(position) - reference.positions[name]) / dt_s
            if name in reference.positions
            else 0.0
            for name, position in positions.items()
        }

    def _velocity_reference(self, received_ns: int) -> _TimedSample:
        """Newest buffered sample at least :data:`_MIN_VELOCITY_DIFF_NS` older."""

        for sample in reversed(self._samples):
            if received_ns - sample.received_ns >= _MIN_VELOCITY_DIFF_NS:
                return sample
        return self._samples[-1]

    def _prune(self, now_ns: int) -> None:
        horizon = now_ns - self._history_duration_ns
        while self._samples and self._samples[0].received_ns < horizon:
            self._samples.popleft()
        while len(self._samples) > self._max_frames:
            self._samples.popleft()

    def snapshot(
        self,
        joint_names: tuple[str, ...],
        now_ns: int,
        timeout_ns: int,
    ) -> JointStateSnapshot | None:
        if self._received_ns is None or now_ns - self._received_ns > timeout_ns:
            return None
        missing = [name for name in joint_names if name not in self._positions]
        if missing:
            raise ValueError(f"JointState is missing configured joints: {missing}")
        return JointStateSnapshot(
            joint_names=joint_names,
            positions=tuple(self._positions[name] for name in joint_names),
            velocities=tuple(self._velocities[name] for name in joint_names),
            received_ns=self._received_ns,
            version=self._version,
        )

    # --------------------------------------------------------- stationary gate

    def is_stationary(
        self,
        joint_names: tuple[str, ...],
        *,
        now_ns: int,
        window_ns: int = 60_000_000,
        max_abs_velocity: float = 0.02,
        max_age_ns: int = 200_000_000,
    ) -> bool:
        """Return whether every listed joint stayed still across the whole window.

        The check is deliberately identical to ``KinematicTreeBuffer.is_stationary``:
        the latest sample must be fresh, the buffer must already reach back over the
        whole window, at least two samples must fall inside it, and every listed joint
        must expose a finite in-tolerance velocity in every one of those samples.

        The window is anchored on the latest sample instead of ``now_ns``: while
        ``robot_router`` forwards a 2.76 MB camera frame the freshest proprio state is
        legitimately 45-80 ms old under a 200 ms ``max_age_ns``, and slicing
        ``[now - window, now]`` shrinks the covered span to ``60 ms - age`` and would
        reject a completely still robot for want of samples.
        """

        names = tuple(joint_names)
        if not names:
            raise ValueError("joint_names must not be empty")
        now, window, max_age, threshold = _stationary_limits(
            now_ns, window_ns, max_age_ns, max_abs_velocity
        )
        overlapping = self._window_samples(now, window, max_age)
        if overlapping is None:
            return False
        for sample in overlapping:
            for name in names:
                velocity = sample.velocities.get(name)
                if velocity is None or not math.isfinite(velocity):
                    return False
                if abs(velocity) > threshold:
                    return False
        return True

    def moving_joints(
        self,
        joint_names: tuple[str, ...],
        *,
        now_ns: int,
        window_ns: int = 60_000_000,
        max_abs_velocity: float = 0.02,
        max_age_ns: int = 200_000_000,
    ) -> tuple[str, ...]:
        """Return the listed joints that violated the window velocity threshold.

        The inspected samples are exactly the ones :meth:`is_stationary` gates on, so a
        rejected standstill always names its offenders, including the sample that
        straddles the anchored window horizon.
        """

        names = tuple(joint_names)
        if not names:
            raise ValueError("joint_names must not be empty")
        _now, window, max_age, threshold = _stationary_limits(
            now_ns, window_ns, max_age_ns, max_abs_velocity
        )
        if not self._samples:
            return ()
        overlapping = _anchored_window(self._samples, window, max_age)
        if overlapping is None:
            return ()
        moving: set[str] = set()
        for sample in overlapping:
            for name in names:
                velocity = sample.velocities.get(name)
                if (
                    velocity is None
                    or not math.isfinite(velocity)
                    or abs(velocity) > threshold
                ):
                    moving.add(name)
        return tuple(name for name in names if name in moving)

    def _window_samples(
        self, now_ns: int, window_ns: int, max_age_ns: int
    ) -> tuple[_TimedSample, ...] | None:
        """Return the anchored stillness window, or ``None`` when it is unusable."""

        if not self._samples:
            return None
        latest = self._samples[-1]
        age = now_ns - latest.received_ns
        if age < 0 or age > max_age_ns:
            return None
        return _anchored_window(self._samples, window_ns, max_age_ns)


def _anchored_window(
    samples: deque[_TimedSample], window_ns: int, max_age_ns: int
) -> tuple[_TimedSample, ...] | None:
    """Return the samples covering the window that ends at the newest sample.

    ``None`` means the buffer cannot certify a continuous span: the buffered history
    is shorter than the requested window, fewer than two samples cover it, or adjacent
    samples exceed the cadence ceiling. Whenever the earliest sample inside
    ``[horizon, end]`` landed strictly after ``horizon`` (including dual-bus sub-ms
    sample bursts near ``end``), the newest sample before ``horizon`` is prepended so
    the full ``window_ns`` span is certified continuously.
    """

    latest = samples[-1]
    end = latest.received_ns
    horizon = end - window_ns
    if samples[0].received_ns > horizon:
        return None
    overlapping = tuple(
        sample for sample in samples if horizon <= sample.received_ns <= end
    )
    # A hole wider than both the freshness tolerance and the certified window itself
    # would mean the span was never observed continuously. Gaps inside the window are
    # always narrower than the window, so this guard never rejects the denser cadence
    # that a tighter ``max_age_ns`` legitimately permits.
    cadence_limit = max(max_age_ns, window_ns)
    if overlapping and overlapping[0].received_ns > horizon:
        anchor = next(
            (sample for sample in reversed(samples) if sample.received_ns < horizon),
            None,
        )
        if (
            anchor is None
            or overlapping[0].received_ns - anchor.received_ns > cadence_limit
        ):
            return None
        overlapping = (anchor, *overlapping)
    if len(overlapping) < 2:
        return None
    if any(
        later.received_ns - earlier.received_ns > cadence_limit
        for earlier, later in zip(overlapping, overlapping[1:], strict=False)
    ):
        return None
    return overlapping


def _stationary_limits(
    now_ns: int,
    window_ns: int,
    max_age_ns: int,
    max_abs_velocity: float,
) -> tuple[int, int, int, float]:
    now = _as_ns(now_ns, "now_ns")
    window = _as_ns(window_ns, "window_ns")
    if window <= 0:
        raise ValueError("window_ns must be greater than zero")
    max_age = _as_ns(max_age_ns, "max_age_ns")
    if isinstance(max_abs_velocity, bool) or not isinstance(max_abs_velocity, Real):
        raise TypeError("max_abs_velocity must be a real number")
    threshold = float(max_abs_velocity)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("max_abs_velocity must be finite and non-negative")
    return now, window, max_age, threshold


__all__ = ["JointStateCache", "JointStateSnapshot"]
