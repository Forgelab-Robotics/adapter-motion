# Motion Tool Endpoints

This package provides only the `motion.server` Action endpoint (served by `motion_action_policy` /
`forge-motion-action-policy`). Relative-to-absolute pose query resolution belongs to a separate
Query policy provider rather than `motion.server`.

## `motion.server`

Descriptor: cancellable Action operations `move_joints`, `move_pose`, `move_cartesian_line`, and
`move_cartesian_delta`, status supported, `max_concurrency = 8` per operation. Execution admission
is enforced independently per `group_name` (one active motion per group); `max_concurrency = 8`
bounds concurrent multi-group fan-out across distinct groups.

`move_joints` inputs:

- `group_name`, complete ordered `joint_names`, finite `positions`
- positive `velocity_scale`, `acceleration_scale`
- optional positive `requested_duration_ms`

`move_pose` inputs:

- `group_name`, `reference_frame`, `target_frame`
- `target_pose` with exactly `x,y,z,qx,qy,qz,qw`
- positive `velocity_scale`, `acceleration_scale`
- positive `position_tolerance_m`, `orientation_tolerance_rad`
- optional positive `requested_duration_ms`

`move_cartesian_line` inputs:

- `group_name`
- `target_pose` with exactly `x,y,z,qx,qy,qz,qw`
- optional `reference_frame`, `target_frame` (default to the group `base_frame` / `tip_frame`; any
  other value is rejected by `MotionServer` as `INVALID_FRAME`)
- optional positive `step_m` (`0.005`), `step_rad` (`0.05`), `max_step_dq_rad` (`0.15`)
- optional positive `velocity_scale` (`0.35`), `acceleration_scale` (`0.35`)
- optional positive `position_tolerance_m` (`0.004`), `orientation_tolerance_rad` (`0.08`)
- optional positive `requested_duration_ms`

`move_cartesian_delta` inputs:

- `group_name`
- `translation_m` with exactly `x,y,z` (metres)
- optional `translation_frame` (`"base"`), `rotation_frame` (`"tcp"`); each accepts `"base"` or the
  configured `base_frame`, and `"tcp"` or the configured `tip_frame`
- optional `axis_angle_rad` with exactly `x,y,z` (radians, rotation vector)
- optional positive `step_m` (`0.005`), `step_rad` (`0.05`), `max_step_dq_rad` (`0.15`)
- optional positive `velocity_scale` (`0.30`), `acceleration_scale` (`0.30`)
- optional positive `position_tolerance_m` (`0.004`), `orientation_tolerance_rad` (`0.08`)
- optional positive `requested_duration_ms`

Both Cartesian operations are purely geometric: no grasp, gripper, or tool-specific argument exists.

## Idempotency, per-group admission, and error-code mapping

The endpoint maps `(invocation_id, attempt_id)` deterministically to a bounded `goal_id`.
Duplicate starts observed by the endpoint with identical arguments are effect-idempotent; reusing an
execution key with different arguments fails with `FORGE_EXECUTION_CONFLICT`. Concurrent goals for
the same `group_name` are rejected at admission with retryable `RESOURCE_BUSY`; concurrent goals for
different groups are admitted in parallel.

Terminal results are cached in an LRU table (`outputs` carries `goal_id`, `group_name`, and the
serialized Dora result under `outputs.motion_result`). Domain error codes from `MotionServer` such
as `INVALID_GROUP`, `INVALID_FRAME`, `NO_FRESH_ROBOT_STATE`, `PLANNING_FAILED`, `IK_FAILED`, and
`CANCELED` pass through directly, with two explicit wire-to-SPI mappings:

| Dora wire (`Move*Result.error_code`) | Tool SPI (`ToolError.code`) | `retryable` | Preserved raw Dora code |
| --- | --- | --- | --- |
| `BUSY` (same-group race or shared joints across groups) | `RESOURCE_BUSY` | `True` | `outputs.motion_result.error_code == "BUSY"` |
| `PLANNING_FAILED` with message prefix `JOINT_JUMP_DETECTED:` | `JOINT_JUMP_DETECTED` | `False` | `outputs.motion_result.error_code == "PLANNING_FAILED"` |

- **`BUSY -> RESOURCE_BUSY` disclosure**: `MotionServer` emits `MoveJointsResult.error_code == "BUSY"`
  or `MovePoseResult.error_code == "BUSY"` on the Dora wire, whereas the Forge Tool SPI layer speaks
  the shared resource vocabulary `ToolError.code == "RESOURCE_BUSY"` (`retryable=True`). The raw
  Dora result inside `ToolResult.outputs["motion_result"]["error_code"]` preserves `"BUSY"`.
- **`JOINT_JUMP_DETECTED`**: `JOINT_JUMP_DETECTED` is not in the `forge_msgs.MovePoseResult` enum,
  so the Dora wire carries `PLANNING_FAILED` with a `JOINT_JUMP_DETECTED: ...` message prefix and
  the Tool SPI layer restores `ToolError.code == "JOINT_JUMP_DETECTED"` (`retryable=False`).

Feedback is emitted as low-rate `progress` events (10 Hz by default). Authoritative completion is
always available through Action `status` and `result`; events are advisory.

On policy shutdown (`STOP` / `begin_shutdown()`), admission closes before every unconfirmed active
goal across all active groups receives a best-effort cancel request. `ActionShutdownOutcome`
populates `active_goal_ids` with all unconfirmed active goal IDs (and `active_goal_id` when exactly
one goal is active), and reports `cancel_requested=True` only when every unconfirmed active goal had
its cancel request sent without transport failure. Cancel admission is not terminal confirmation: if
the node exits before `MotionServer` terminal results arrive, `motion_action_policy` logs an
ambiguous shutdown warning naming every unconfirmed goal ID, and the outcome must never be treated
as confirmed stopped or cancelled.

## Endpoint and domain-service boundary

`MotionActionEndpoint` is the Forge Action SPI adapter. It validates the Tool wire shape and owns
Tool execution bookkeeping, but delegates every accepted physical goal to the existing Dora-native
`MotionServer`. IK, planning, controller execution, settling, and residual validation must not move
into the endpoint adapter or the Agent Skill.

The two layers intentionally retain different protocol state:

- Endpoint `_executions` cache: the Forge `status/result` view keyed by `ToolExecutionKey`, plus the
  `group_name -> ToolExecutionKey` admission map.
- `MotionServer` result cache: authoritative Dora Motion Action replay keyed by `(kind, goal_id)`,
  plus the `group_name -> active goal` execution map.
- Endpoint `RESOURCE_BUSY`: a fast Forge admission precheck that mirrors the active motion of each
  `group_name` known to this endpoint instance.
- `MotionServer` `BUSY` (mapped to `RESOURCE_BUSY` at the Tool SPI): the authoritative motion-domain
  decision, covering joint overlap between configured groups and goals submitted by native Dora
  callers that bypass the Tool endpoint.

Endpoint argument checks cover the strict Tool schema and conversion to `forge_msgs` / local goal
types. Configured groups, joint ordering, frames, live robot state, continuous stationary windows,
reachability, singular-path rejection, and planning constraints are validated authoritatively by
`MotionServer`.

## ToolSpec examples

```json
{
  "tool_id": "motion.move_pose",
  "implementation": {
    "endpoint_id": "motion.server",
    "operation": "move_pose",
    "semantics": "action"
  },
  "completion": {"type": "endpoint_result", "status": "succeeded"}
}
```

```json
{
  "tool_id": "motion.move_cartesian_line",
  "implementation": {
    "endpoint_id": "motion.server",
    "operation": "move_cartesian_line",
    "semantics": "action"
  },
  "completion": {"type": "endpoint_result", "status": "succeeded"}
}
```

```json
{
  "tool_id": "motion.move_cartesian_delta",
  "implementation": {
    "endpoint_id": "motion.server",
    "operation": "move_cartesian_delta",
    "semantics": "action"
  },
  "completion": {"type": "endpoint_result", "status": "succeeded"}
}
```

The endpoint node registers one descriptor and renews one endpoint-level Gateway lease. It does not
register one lease per operation.
