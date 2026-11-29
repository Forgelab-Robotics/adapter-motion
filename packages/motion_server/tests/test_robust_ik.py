import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from forge_motion_server.config import MotionGroupConfig, MotionServerConfig
from forge_motion_server.kinematics import ForgeKinematicsAdapter, pose_to_matrix
from forge_motion_server.robust_ik import _midpoint_seed
from forge_msgs import Pose

SEED = (
    0.44497169279595433,
    1.9481539643685906,
    -1.3274799757743672,
    0.0,
    1.0374411606779494,
    2.0162741650739293,
)
TARGET = Pose(x=0.3224, y=0.1559, z=0.0964, qx=0, qy=1, qz=0, qw=0)


def test_recorded_lift_reaches_original_goal_inside_hard_limits(adapter):
    result = adapter.inverse("piper_arm", TARGET, SEED, 1_000_000_000, 0.005, 0.15)
    assert result.status == "SUCCESS"
    rt = adapter._runtime("piper_arm")
    assert np.all(np.array(result.positions) >= rt.group.lower_limits)
    assert np.all(np.array(result.positions) <= rt.group.upper_limits)
    assert result.diagnostics["position_tolerance_m"] == 0.002
    assert result.diagnostics["attempts"][-1]["position_error_m"] <= 0.002
    assert result.diagnostics["attempts"][-1]["orientation_error_rad"] <= 0.15


def test_candidate_rejection_automatically_tries_other_numerical_solver(adapter):
    solver = adapter._runtime("piper_arm").solver
    observed = []

    def valid(q):
        observed.append(q.copy())
        return len(observed) > 1

    result = solver.solve(pose_to_matrix(TARGET), SEED, 0.002, 0.15, 1.0, validator=valid)
    assert result.positions is not None
    assert len(observed) >= 2
    assert result.diagnostics["attempts"][0]["status"] == "REJECTED_BY_VALIDATOR"
    assert result.diagnostics["attempts"][-1]["solver"] == "bounded"


def test_alternate_seeds_cannot_bypass_original_measured_displacement_bound(adapter):
    rt = adapter._runtime("piper_arm")
    rt.solver.config = replace(rt.config, ik_max_solution_joint_displacement=0.01)
    result = rt.solver.solve(pose_to_matrix(TARGET), SEED, 0.002, 0.15, 0.2)
    assert result.positions is None


def test_unreachable_target_has_finite_search_and_no_approximate_motion(adapter):
    solver = adapter._runtime("piper_arm").solver
    target = pose_to_matrix(TARGET)
    target[0, 3] = 2.0
    began = time.monotonic()
    result = solver.solve(target, SEED, 0.002, 0.15, 0.15)
    assert result.positions is None
    assert result.diagnostics["attempt_count"] <= 12
    assert time.monotonic() - began < 0.4
    assert "global unreachability is not established" in result.message


def test_invalid_measured_state_is_never_projected(adapter):
    solver = adapter._runtime("piper_arm").solver
    seed = np.array(SEED)
    seed[4] = 3.0
    with pytest.raises(ValueError):
        solver.solve(pose_to_matrix(TARGET), seed, 0.002, 0.15, 1.0)


# ---------------------------------------------------------------------------
# Full-range wrist-branch seeds
# ---------------------------------------------------------------------------
#: A ``joint4`` / ``joint6`` wrist-flipped configuration far from :data:`SEED` (the measured
#: state of the parked cell): ``joint4 = +1.456`` against ``0.0`` and ``joint6 = +0.059``
#: against ``+2.016``, so no ``0.35 rad`` local perturbation can reach its solution branch.
WRIST_FLIP_Q = (
    -2.4311,
    1.6168,
    -1.5838,
    1.4559,
    0.3158,
    0.0591,
)


class _ScriptedRng:
    """RNG double: zeros for the local perturbations, one known full-range seed."""

    def __init__(self, seed: np.ndarray) -> None:
        self.seed = np.asarray(seed, dtype=np.float64)
        self.uniform_calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.normal_calls = 0

    def normal(self, loc: float, scale: float, size: int) -> np.ndarray:
        self.normal_calls += 1
        return np.zeros(size, dtype=np.float64)

    def uniform(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        self.uniform_calls.append(
            (
                np.asarray(low, dtype=np.float64).copy(),
                np.asarray(high, dtype=np.float64).copy(),
            )
        )
        return self.seed.copy()


@pytest.fixture
def scripted_rng(monkeypatch: pytest.MonkeyPatch) -> _ScriptedRng:
    scripted = _ScriptedRng(np.asarray(WRIST_FLIP_Q, dtype=np.float64))
    monkeypatch.setattr(np.random, "default_rng", lambda seed: scripted)
    return scripted


def _solve_wrist_flip(adapter, *, max_attempts: int, timeout_s: float):
    runtime = adapter._runtime("piper_arm")
    runtime.solver.config = replace(runtime.config, ik_max_attempts=max_attempts)
    runtime.solver.cached = None
    target = runtime.group.forward(np.asarray(WRIST_FLIP_Q, dtype=np.float64))
    return runtime.solver.solve(target, SEED, 0.002, 0.15, timeout_s)


def test_ik_default_attempt_budget_reaches_the_full_range_seed_phase() -> None:
    """The shipped default must cover ``index >= FULL_RANGE_SEED_INDEX``."""

    from forge_motion_server.robust_ik import FULL_RANGE_SEED_INDEX

    config = MotionGroupConfig(
        name="arm",
        joint_names=("j1",),
        urdf_path=Path("unused.urdf"),
        base_frame="base",
        tip_frame="tcp",
        max_velocity=(1.0,),
        max_acceleration=(2.0,),
    )

    assert config.ik_max_attempts == 12
    assert config.ik_max_attempts > FULL_RANGE_SEED_INDEX


def test_local_seeds_alone_cannot_reach_a_wrist_branch_flip(adapter, scripted_rng):
    """A budget that stops before index 4 never draws a full-range seed at all."""

    result = _solve_wrist_flip(adapter, max_attempts=4, timeout_s=0.5)

    assert result.positions is None
    assert result.status == "NO_SOLUTION"
    assert scripted_rng.uniform_calls == []
    # Only the deterministic solvers plus the centre seed were tried.
    assert result.diagnostics["attempt_count"] == 4


def test_full_range_uniform_seed_crosses_the_wrist_branch_flip(adapter, scripted_rng):
    """Index 4 onward samples ``uniform(lower_limits, upper_limits)`` and finds the branch."""

    result = _solve_wrist_flip(adapter, max_attempts=12, timeout_s=1.0)

    assert result.positions is not None, result.diagnostics
    assert result.status == "SUCCESS"
    # The first full-range seed (candidate 8 = index 4 after the three solvers and the
    # centre seed) is the one that crosses the flip: zero residual on the target branch.
    assert result.diagnostics["attempts"][-1]["solver"] == "bounded_seed"
    assert result.diagnostics["attempts"][-1]["position_error_m"] <= 0.002
    assert result.diagnostics["attempts"][-1]["orientation_error_rad"] <= 0.15
    np.testing.assert_allclose(result.positions, WRIST_FLIP_Q, atol=1e-6)  # type: ignore[arg-type]
    # Every draw used the complete configured joint range, not a local ball.
    assert len(scripted_rng.uniform_calls) == 8
    for low, high in scripted_rng.uniform_calls:
        np.testing.assert_array_equal(low, adapter._runtime("piper_arm").group.lower_limits)
        np.testing.assert_array_equal(
            high, adapter._runtime("piper_arm").group.upper_limits
        )
    # Exactly the three documented local perturbations ran before the full-range phase.
    assert scripted_rng.normal_calls == 3


def test_continuous_joint_urdf_succeeds_across_all_twelve_attempts(tmp_path: Path) -> None:
    """A ``<joint type="continuous">`` (unbounded +/-inf) must not overflow or produce NaN."""

    bounded_urdf = (Path(__file__).parent / "fixtures" / "bounded_arm.urdf").read_text(
        encoding="utf-8"
    )
    continuous_urdf = bounded_urdf.replace(
        '<joint name="joint6" type="revolute">',
        '<joint name="joint6" type="continuous">',
    ).replace(
        '    <limit lower="-2.09439" upper="2.09439" effort="100" velocity="3" />\n'
        "  </joint>\n"
        '  <joint name="tcp_joint"',
        '  </joint>\n  <joint name="tcp_joint"',
    )
    urdf_file = tmp_path / "continuous_wrist_arm.urdf"
    urdf_file.write_text(continuous_urdf, encoding="utf-8")

    group = MotionGroupConfig(
        name="continuous_arm",
        joint_names=tuple(f"joint{i}" for i in range(1, 7)),
        urdf_path=urdf_file,
        base_frame="arm_base",
        tip_frame="tcp",
        max_velocity=(1.5,) * 6,
        max_acceleration=(3.0,) * 6,
    )
    cont_adapter = ForgeKinematicsAdapter(
        MotionServerConfig(groups={"continuous_arm": group})
    )
    runtime = cont_adapter._runtime("continuous_arm")
    assert not np.isfinite(runtime.group.lower_limits[-1])
    assert not np.isfinite(runtime.group.upper_limits[-1])
    assert runtime.config.ik_max_attempts == 12

    seed = (*SEED[:5], 4.2)
    target_q = np.array([0.32, 1.82, -1.25, 0.12, 0.95, 4.6], dtype=np.float64)
    target = runtime.group.forward(target_q)

    # Reject the first 11 attempts via validator so every single seed family --
    # deterministic solvers, index==0 midpoint, local perturbations, and index>=4
    # full-range uniform draws -- executes through Pinocchio without OverflowError/ValueError,
    # and the 12th attempt succeeds cleanly.
    attempted = 0

    def accept_twelfth(_q: np.ndarray) -> bool:
        nonlocal attempted
        attempted += 1
        return attempted >= 12

    exhausted_to_twelfth = runtime.solver.solve(
        target, seed, 0.002, 0.15, 2.0, validator=accept_twelfth
    )
    assert len(exhausted_to_twelfth.diagnostics["attempts"]) == 12

    runtime.solver.cached = None
    solved = runtime.solver.solve(target, seed, 0.002, 0.15, 2.0)
    assert solved.status == "SUCCESS"
    assert solved.positions is not None
    assert np.all(np.isfinite(solved.positions))


def test_midpoint_seed_and_target_matrix_validation(adapter) -> None:
    original = np.array([0.5, -0.5, 1.2, -1.2], dtype=float)
    lower = np.array([-1.0, 0.0, -np.inf, -np.inf], dtype=float)
    upper = np.array([1.0, np.inf, 0.5, np.inf], dtype=float)
    midpoint = _midpoint_seed(original, lower, upper)
    np.testing.assert_allclose(midpoint, np.array([0.0, 0.0, 0.5, -1.2]))

    solver = adapter._runtime("piper_arm").solver
    with pytest.raises(ValueError, match="finite \\(4, 4\\) matrix"):
        solver.solve(np.eye(3), SEED, 0.002, 0.15, 0.5)
    bad = np.eye(4)
    bad[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite \\(4, 4\\) matrix"):
        solver.solve(bad, SEED, 0.002, 0.15, 0.5)
