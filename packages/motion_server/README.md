# Forge Motion Server

[English](./README.md) | [简体中文](./README_zh.md)

A Dora-native multi-group motion action server. It validates fresh robot state, plans smooth joint
trajectories (or straight Cartesian line and atomic relative-delta paths), delegates execution
through one `FollowJointTrajectory` action per joint group, propagates cancel and feedback per
group, and verifies final joint or Cartesian residuals.

The server never emits `JointCommand`; actuator-facing execution remains the responsibility of a
joint trajectory controller.

## Architecture

```text
MoveJoints / MovePose / MoveCartesianLine / MoveCartesianDelta
        -> MotionServer (one independent execution slot per configured group)
        -> FollowJointTrajectory  (trajectory_goal or trajectory_goal/<group_name>)
        -> JointTrajectoryController (shared flat port or one instance per group)
        -> JointCommand
        -> robot driver
```

`MovePose` uses `forge-kinematics` with the latest complete joint state as its IK seed. FK and IK use
the exact configured `base_frame -> tip_frame` relationship; the server never applies implicit tool
length compensation.

## Dora ports

Inputs:

- `tick`
- `joint_state`: `forge_msgs.JointState`
- `move_joints_goal`, `move_joints_cancel`
- `move_pose_goal`, `move_pose_cancel`
- `move_cartesian_line_goal`, `move_cartesian_line_cancel`
- `move_cartesian_delta_goal`, `move_cartesian_delta_cancel`
- `trajectory_feedback[/<group_name>]`, `trajectory_result[/<group_name>]` from the child controllers

Outputs:

- `move_joints_feedback`, `move_joints_result`
- `move_pose_feedback`, `move_pose_result`
- `move_cartesian_line_feedback`, `move_cartesian_line_result`
- `move_cartesian_delta_feedback`, `move_cartesian_delta_result`
- `trajectory_goal`, `trajectory_cancel` when `use_group_trajectory_ports` is `false` (default)
- `trajectory_goal/<group_name>`, `trajectory_cancel/<group_name>` when `use_group_trajectory_ports` is `true`

Every Action event uses Dora `goal_id` metadata. Results additionally carry lowercase
`goal_status = succeeded | aborted | canceled`. Outbound Dora metadata is flat, while inbound
handling accepts both flat metadata and a `parameters` envelope for compatibility.

`use_group_trajectory_ports` is `false` by default for 100% backward compatibility with existing
single-controller dataflows using flat `trajectory_goal` / `trajectory_cancel` ports. Opt in by
setting `use_group_trajectory_ports: true` when multiple groups route to separate controllers (for
example `trajectory_goal/right_arm` and `trajectory_goal/left_arm`). Inbound
`trajectory_feedback[/<group_name>]` and `trajectory_result[/<group_name>]` are always accepted with
or without the group suffix; child goal IDs identify the owning group.

## Multi-group concurrency

Each configured group owns one execution slot, so `right_arm` and `left_arm` execute at the same
time and cancel independently:

- a second goal for a group that is already executing is rejected with `BUSY`;
- a goal for a group whose joints overlap an executing group (for example `whole_body` sharing
  joints with `right_arm`) is also rejected with `BUSY`, with the shared joint names in the message;
- independent groups are admitted concurrently, and every feedback/result/tick output carries the
  owning `group_name` so the Dora adapter can route it to the matching ports.

The Tool endpoint mirrors the same rule per `group_name` and maps `Move*Result.error_code == "BUSY"`
on the Dora wire to `ToolError.code == "RESOURCE_BUSY"` (`retryable=True`) at the Tool SPI layer
(while preserving `"BUSY"` in `outputs.motion_result.error_code`) so Tool callers never confuse a
transient group/joint contention with a permanent failure.

## Operations

### `move_joints`

Complete, exactly ordered joint target for one group.

### `move_pose`

Cartesian pose target resolved with bounded multi-seed IK, then executed as one synchronized quintic
joint trajectory.

### `move_cartesian_line`

A straight Cartesian segment from the measured TCP pose to `target_pose`:

- the segment is interpolated with `5 mm` position steps (`step_m`) and `Slerp` orientation steps
  (`step_rad`);
- every waypoint is solved with `forge_kinematics.plan_cartesian_line`, whose only IK seed is the
  previous waypoint, so a singular branch flip is rejected as `JOINT_JUMP_DETECTED` before any
  physical motion;
- the dense waypoint path is kept and time-parameterized by a quintic normalized arc progress
  (`plan_waypoint_quintic_trajectory`), using the exact chain rule
  `dq/dt = (dq/du) * (du/dt)` and a duration chosen from the scaled joint velocity and acceleration
  limits;
- waypoint numerical acceptance (`1 mm`, `0.01 rad`) is tighter than the physical completion
  tolerance so per-waypoint error cannot bow the executed path.

`JOINT_JUMP_DETECTED` is not a valid `forge_msgs.MovePoseResult.error_code`, so the Dora wire carries
`PLANNING_FAILED` with a `JOINT_JUMP_DETECTED: ...` message prefix; the Tool endpoint maps that prefix
back to `JOINT_JUMP_DETECTED` (non-retryable) for callers.

### `move_cartesian_delta`

An atomic relative micro-motion for low-level primitives:

- the measured start transform is composed with `translation_m` and `axis_angle_rad` while the group
  execution slot is held, so no other motion can slip into the measure-then-plan window;
- `translation_frame` / `rotation_frame` accept `"base"` (or the configured `base_frame`) and
  `"tcp"` (or the configured `tip_frame`); anything else is `INVALID_FRAME`. Base-frame deltas are
  left-multiplied, tool-frame deltas are right-multiplied;
- the start state must pass both instantaneous and continuous stillness checks: any joint above
  `start_velocity_tolerance` or violating the continuous stationary window
  (`delta_stationary_window_ms`, default `60` ms, with every buffered sample at or below
  `delta_stationary_max_velocity`, default `0.02` rad/s) rejects the goal with `PLANNING_FAILED`;
- the resulting target is executed as the same validated straight line.

Only geometric motion is exposed; this package provides no grasp, gripper, or tool-specific concept.

## Core behavior

- one active motion goal **per group**, independent across disjoint groups;
- complete, exactly ordered joint goals; partial-joint goals are rejected;
- fresh complete state is required (`JointState` joint names must be unique), while incoming
  `JointState` may contain extra/reordered joints;
- a measured start joint that is a few milliradians outside the URDF range (for example Piper
  `joint3` at rest) is clamped within `0.05 rad` for the IK seed while the trajectory still starts at
  the measured state; anything further outside the range is `JOINT_LIMIT_VIOLATION`;
- a goal is rejected if measured start velocity exceeds the configured tolerance;
- URDF position limits (including bounded revolute/prismatic and unbounded `continuous` joints) are
  authoritative through `forge-kinematics`;
- velocity and acceleration limits come from motion configuration;
- synchronized quintic time scaling generates complete positions and velocities with zero endpoint
  velocity and acceleration;
- a requested duration below the feasible minimum is rejected rather than silently changed;
- cancel is retried to close goal/cancel delivery races and becomes terminal only after the child
  trajectory action reports canceled;
- child rejection and child execution failure map to distinct parent error codes;
- missing child results trigger bounded execution timeout and downward cancellation;
- child success enters a short settling window so a final `JointState` arriving on another Dora edge
  can be used before joint or FK pose residual validation;
- BUSY, active duplicate, same-ID conflict, bounded result cache, and terminal retry semantics match
  the Forge joint trajectory controller.

This package does not provide collision checking, a planning scene, OMPL, streaming servo control,
or hard real-time motor control.

## IK, stationary-window, and routing defaults

When omitted from YAML, `MotionServerConfig` and `MotionGroupConfig` use these defaults:

| Setting | Scope | Default | Meaning |
| --- | --- | ---: | --- |
| `planning_timeout_ms` | server | `1000` | Total budget for one IK request or one Cartesian line |
| `use_group_trajectory_ports` | server | `false` | Opt-in per-group `trajectory_goal/<group_name>` / `trajectory_cancel/<group_name>` ports (`false` keeps flat ports) |
| `ik_position_tolerance_scale` | group | `0.5` | Numerical position tolerance / physical completion tolerance |
| `ik_position_tolerance_max_m` | group | `0.002` | Upper bound on numerical position tolerance |
| `ik_orientation_weight` | group | `0.01` | Orientation cost weight; acceptance still uses the requested angular tolerance |
| `ik_damping` | group | `0.1` | Primary DLS damping |
| `ik_max_attempts` | group | `12` | Maximum numerical searches before any trajectory is sent (reaches full-range seeds at index >= 4) |
| `ik_attempt_timeout_ms` | group | `80` | Budget per numerical search; successful searches return immediately |
| `ik_seed_perturbation_rad` | group | `0.35` | Local alternate-seed Gaussian perturbation scale (rad) |
| `delta_stationary_window_ms` | group | `60` | Continuous stationary history window (ms) required before admitting `move_cartesian_delta` |
| `delta_stationary_max_velocity` | group | `0.02` | Maximum joint speed (rad/s or m/s) permitted across `delta_stationary_window_ms` for `move_cartesian_delta` |

Numerical position tolerance is the smaller of the scaled completion tolerance and the configured
cap. Physical completion and requested orientation tolerance remain separate acceptance checks.
Explicit settings override the defaults; robot-specific velocity, acceleration and URDF limits
remain explicit.

The search starts with DLS, then bounded nonlinear least squares, higher damping
(`max(0.1, 2 * ik_damping)`), a midpoint seed (or measured-state fallback on unbounded axes), three
local Gaussian perturbations, and full-range uniform seeds (`[-pi, +pi]` around the measured state
for `continuous` joints). Every accepted candidate is independently checked by FK against the
requested tolerances and hard joint limits. Alternate seeds cannot bypass displacement limits
relative to the original measured state. No approximate out-of-tolerance candidate is executed. An
exhausted local search is not a proof of global unreachability.

The optional hardware-free preflight helper uses the same solver for sequential application
waypoints and sampled TCP-height checks. Its JSON-lines entrypoint is
`python -m forge_motion_server.route_preflight --config motion_server.yaml`. It is not a Dora Node
or a collision planner. See the bounded IK and route tests under `tests/` and
`../../scripts/benchmark_ik.py` for offline validation.

## Run

```bash
forge-motion-server --config ../../config.example.yaml
```

```yaml
use_group_trajectory_ports: false  # default false (flat ports); set true for trajectory_goal/<group>
groups:
  right_arm:
    joint_names: [joint1, joint2, joint3, joint4, joint5, joint6]
    urdf_path: packages/motion_server/tests/fixtures/six_dof_arm.urdf
    base_frame: arm_base
    tip_frame: tcp
    max_velocity: {joint1: 1.5, joint2: 1.5, joint3: 1.5, joint4: 1.5, joint5: 1.5, joint6: 1.5}
    max_acceleration: {joint1: 3.0, joint2: 3.0, joint3: 3.0, joint4: 3.0, joint5: 3.0, joint6: 3.0}
  # left_arm:
  #   ...
```

See [../../config.example.yaml](../../config.example.yaml) for the complete annotated configuration
reference covering every server and group parameter, and
[../../examples/piper_fake_plant/](../../examples/piper_fake_plant/) for a four-process Dora smoke
using Piper URDF FK/IK, the Forge joint trajectory controller, and a fake position plant.

## Tool policy node

The Motion Action policy node exposes
`motion.server/move_joints|move_pose|move_cartesian_line|move_cartesian_delta` through the Forge
Tool protocol without changing `MotionServer` semantics:

```text
Forge Action Tool Wire
        -> MotionActionEndpoint (one concurrency slot per group_name)
        -> Dora Motion Action goals/cancels
        -> MotionServer
             -> IK, straight-line and delta planning
             -> FollowJointTrajectory orchestration per group
             -> settling and residual validation
```

`MotionActionEndpoint` is a protocol adapter: it owns Tool request parsing,
`(invocation_id, attempt_id)` lifecycle, status/result/cancel/event mapping, and conversion to Dora
Motion goals. It does not perform FK, IK, trajectory planning, controller orchestration, or final
residual validation. Those remain exclusively in `MotionServer`.

The existing Dora Motion Action is retained as a separate process boundary so native Dora callers
can use `MotionServer` without Forge Tool/Gateway dependencies. This is a deployment decision, not a
different layering model.

```bash
forge-motion-action-policy
```

It implements start, cancel, status, result, and rate-limited events while delegating all planning
and execution to the existing `MotionServer` Dora actions. A second goal for a group that is already
executing returns retryable `RESOURCE_BUSY`; the same error is produced when `MotionServer` answers
`BUSY` because another group shares joints with the requested one.

See [TOOL_ENDPOINTS.md](TOOL_ENDPOINTS.md) for the Action descriptor, strict arguments, error-code
mapping, outputs, and ToolSpec examples.

## Tests

```bash
pytest
```

`tests/test_multigroup_and_cartesian.py` covers concurrent dual-arm execution on group trajectory
ports, flat-port backward compatibility, same-group and shared-joint rejection, straight-line
accuracy on the Piper URDF (`< 1.5 mm` deviation from the ideal 3D line, `< 0.02 rad` orientation
error), unreachable and singular line rejection, base/tool-frame relative deltas and stationary
windows, per-group cancel isolation, the JSON wire codec, and waypoint quintic parameterization.
