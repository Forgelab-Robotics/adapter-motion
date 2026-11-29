"""Forge Action ToolEndpoint SPI adapter over injected Motion goal/cancel senders.

The surrounding policy runner currently supplies Dora senders, but this module owns no
Dora transport, IK, planning, controller orchestration, or residual validation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from forge_msgs import (
    MoveJointsFeedback,
    MoveJointsGoal,
    MoveJointsResult,
    MovePoseFeedback,
    MovePoseGoal,
    MovePoseResult,
    Pose,
)
from forge_tool import (
    TOOL_ENDPOINT_PROTOCOL,
    ToolAccepted,
    ToolContext,
    ToolControlResponse,
    ToolEndpointDescriptor,
    ToolEndpointError,
    ToolError,
    ToolEvent,
    ToolEventEmitter,
    ToolExecutionKey,
    ToolExecutionStatus,
    ToolOperationDescriptor,
    ToolRequest,
    ToolResult,
    ToolResultResponse,
)

from .models import CartesianDeltaGoal, CartesianLineGoal, Vector3

ACTION_ENDPOINT_ID = "motion.server"
OPERATION_MAX_CONCURRENCY = 8
logger = logging.getLogger(__name__)
ACTION_DESCRIPTOR = ToolEndpointDescriptor(
    protocol_version=TOOL_ENDPOINT_PROTOCOL,
    endpoint_id=ACTION_ENDPOINT_ID,
    operations=(
        ToolOperationDescriptor(
            name="move_joints",
            semantics="action",
            cancellable=True,
            status_supported=True,
            max_concurrency=OPERATION_MAX_CONCURRENCY,
        ),
        ToolOperationDescriptor(
            name="move_pose",
            semantics="action",
            cancellable=True,
            status_supported=True,
            max_concurrency=OPERATION_MAX_CONCURRENCY,
        ),
        ToolOperationDescriptor(
            name="move_cartesian_line",
            semantics="action",
            cancellable=True,
            status_supported=True,
            max_concurrency=OPERATION_MAX_CONCURRENCY,
        ),
        ToolOperationDescriptor(
            name="move_cartesian_delta",
            semantics="action",
            cancellable=True,
            status_supported=True,
            max_concurrency=OPERATION_MAX_CONCURRENCY,
        ),
    ),
)

ActionKind = Literal[
    "move_joints",
    "move_pose",
    "move_cartesian_line",
    "move_cartesian_delta",
]
ParentGoal = MoveJointsGoal | MovePoseGoal | CartesianLineGoal | CartesianDeltaGoal
GoalSender = Callable[[ActionKind, str, ParentGoal], None]
CancelSender = Callable[[ActionKind, str], None]


def goal_id_for_key(key: ToolExecutionKey) -> str:
    """Create the bounded MotionServer goal identity for one Tool attempt."""
    digest = hashlib.sha256(
        f"{key.invocation_id}\0{key.attempt_id}".encode()
    ).hexdigest()
    return f"tool-{digest}"


def _endpoint_error(code: str, message: str, *, retryable: bool = False) -> ToolEndpointError:
    return ToolEndpointError(ToolError(code=code, message=message, retryable=retryable))


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _endpoint_error("MOTION_INVALID_GOAL", f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise _endpoint_error("MOTION_INVALID_GOAL", f"{name} must be {qualifier}")
    return result


def _optional_duration_ns(value: Any) -> int | None:
    if value is None:
        return None
    milliseconds = _number(value, "requested_duration_ms", positive=True)
    return int(round(milliseconds * 1_000_000))


def _strict(arguments: Mapping[str, Any], required: set[str], optional: set[str]) -> None:
    missing = sorted(required - set(arguments))
    unexpected = sorted(set(arguments) - required - optional)
    if missing or unexpected:
        raise _endpoint_error(
            "MOTION_INVALID_GOAL",
            f"invalid arguments: missing={missing}, unexpected={unexpected}",
        )


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _endpoint_error("MOTION_INVALID_GOAL", f"{name} must be a non-empty string")
    return value


def _optional_string(value: Any, name: str) -> str | None:
    return None if value is None else _string(value, name)


def _float_list(value: Any, name: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise _endpoint_error("MOTION_INVALID_GOAL", f"{name} must be a non-empty array")
    return [_number(item, name) for item in value]


def _pose(value: Any) -> Pose:
    fields = {"x", "y", "z", "qx", "qy", "qz", "qw"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise _endpoint_error(
            "MOTION_INVALID_GOAL",
            "target_pose must contain exactly x, y, z, qx, qy, qz, qw",
        )
    return Pose(**{name: _number(value[name], f"target_pose.{name}") for name in fields})


def _vector3(value: Any, name: str) -> Vector3:
    fields = {"x", "y", "z"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise _endpoint_error("MOTION_INVALID_GOAL", f"{name} must contain exactly x, y, z")
    return Vector3(**{field: _number(value[field], f"{name}.{field}") for field in fields})


def _goal(kind: ActionKind, arguments: Mapping[str, Any]) -> ParentGoal:
    common_optional = {"requested_duration_ms"}
    if kind == "move_joints":
        required = {
            "group_name",
            "joint_names",
            "positions",
            "velocity_scale",
            "acceleration_scale",
        }
        _strict(arguments, required, common_optional)
        names = arguments["joint_names"]
        if not isinstance(names, list) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise _endpoint_error(
                "MOTION_INVALID_GOAL", "joint_names must be a non-empty string array"
            )
        positions = _float_list(arguments["positions"], "positions")
        if len(names) != len(positions):
            raise _endpoint_error(
                "MOTION_INVALID_GOAL", "joint_names and positions lengths must match"
            )
        return MoveJointsGoal(
            group_name=_string(arguments["group_name"], "group_name"),
            joint_names=names,
            positions=positions,
            velocity_scale=_number(arguments["velocity_scale"], "velocity_scale", positive=True),
            acceleration_scale=_number(
                arguments["acceleration_scale"], "acceleration_scale", positive=True
            ),
            requested_duration_ns=_optional_duration_ns(arguments.get("requested_duration_ms")),
        )

    if kind == "move_pose":
        required = {
            "group_name",
            "reference_frame",
            "target_frame",
            "target_pose",
            "velocity_scale",
            "acceleration_scale",
            "position_tolerance_m",
            "orientation_tolerance_rad",
        }
        _strict(arguments, required, common_optional)
        return MovePoseGoal(
            group_name=_string(arguments["group_name"], "group_name"),
            reference_frame=_string(arguments["reference_frame"], "reference_frame"),
            target_frame=_string(arguments["target_frame"], "target_frame"),
            target_pose=_pose(arguments["target_pose"]),
            velocity_scale=_number(arguments["velocity_scale"], "velocity_scale", positive=True),
            acceleration_scale=_number(
                arguments["acceleration_scale"], "acceleration_scale", positive=True
            ),
            requested_duration_ns=_optional_duration_ns(arguments.get("requested_duration_ms")),
            position_tolerance_m=_number(
                arguments["position_tolerance_m"], "position_tolerance_m", positive=True
            ),
            orientation_tolerance_rad=_number(
                arguments["orientation_tolerance_rad"],
                "orientation_tolerance_rad",
                positive=True,
            ),
        )

    cartesian_optional = {
        "step_m",
        "step_rad",
        "max_step_dq_rad",
        "velocity_scale",
        "acceleration_scale",
        "position_tolerance_m",
        "orientation_tolerance_rad",
        "requested_duration_ms",
    }
    if kind == "move_cartesian_line":
        _strict(
            arguments,
            {"group_name", "target_pose"},
            cartesian_optional | {"reference_frame", "target_frame"},
        )
        return CartesianLineGoal(
            group_name=_string(arguments["group_name"], "group_name"),
            target_pose=_pose(arguments["target_pose"]),
            reference_frame=_optional_string(arguments.get("reference_frame"), "reference_frame"),
            target_frame=_optional_string(arguments.get("target_frame"), "target_frame"),
            step_m=_number(arguments.get("step_m", 0.005), "step_m", positive=True),
            step_rad=_number(arguments.get("step_rad", 0.05), "step_rad", positive=True),
            max_step_dq_rad=_number(
                arguments.get("max_step_dq_rad", 0.15), "max_step_dq_rad", positive=True
            ),
            velocity_scale=_number(
                arguments.get("velocity_scale", 0.35), "velocity_scale", positive=True
            ),
            acceleration_scale=_number(
                arguments.get("acceleration_scale", 0.35), "acceleration_scale", positive=True
            ),
            position_tolerance_m=_number(
                arguments.get("position_tolerance_m", 0.004),
                "position_tolerance_m",
                positive=True,
            ),
            orientation_tolerance_rad=_number(
                arguments.get("orientation_tolerance_rad", 0.08),
                "orientation_tolerance_rad",
                positive=True,
            ),
            requested_duration_ns=_optional_duration_ns(arguments.get("requested_duration_ms")),
        )

    _strict(
        arguments,
        {"group_name", "translation_m"},
        cartesian_optional | {"translation_frame", "rotation_frame", "axis_angle_rad"},
    )
    axis_angle = arguments.get("axis_angle_rad")
    return CartesianDeltaGoal(
        group_name=_string(arguments["group_name"], "group_name"),
        translation_m=_vector3(arguments["translation_m"], "translation_m"),
        translation_frame=_string(
            arguments.get("translation_frame", "base"), "translation_frame"
        ),
        rotation_frame=_string(arguments.get("rotation_frame", "tcp"), "rotation_frame"),
        axis_angle_rad=None if axis_angle is None else _vector3(axis_angle, "axis_angle_rad"),
        step_m=_number(arguments.get("step_m", 0.005), "step_m", positive=True),
        step_rad=_number(arguments.get("step_rad", 0.05), "step_rad", positive=True),
        max_step_dq_rad=_number(
            arguments.get("max_step_dq_rad", 0.15), "max_step_dq_rad", positive=True
        ),
        velocity_scale=_number(
            arguments.get("velocity_scale", 0.30), "velocity_scale", positive=True
        ),
        acceleration_scale=_number(
            arguments.get("acceleration_scale", 0.30), "acceleration_scale", positive=True
        ),
        position_tolerance_m=_number(
            arguments.get("position_tolerance_m", 0.004),
            "position_tolerance_m",
            positive=True,
        ),
        orientation_tolerance_rad=_number(
            arguments.get("orientation_tolerance_rad", 0.08),
            "orientation_tolerance_rad",
            positive=True,
        ),
        requested_duration_ns=_optional_duration_ns(arguments.get("requested_duration_ms")),
    )


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _terminal_error(code: str, message: str) -> ToolError:
    """Map one MotionServer terminal result onto a Forge Tool error."""
    if message.startswith("JOINT_JUMP_DETECTED:"):
        # A singular Cartesian path is a deterministic planning rejection, not a busy retry.
        return ToolError(code="JOINT_JUMP_DETECTED", message=message, retryable=False)
    if code == "BUSY":
        # MotionServer keeps the Forge 2.x motion-domain code; the Tool layer speaks
        # the shared primitive resource vocabulary.
        return ToolError(code="RESOURCE_BUSY", message=message, retryable=True)
    return ToolError(code=code, message=message, retryable=False)


@dataclass(slots=True)
class _Execution:
    key: ToolExecutionKey
    kind: ActionKind
    group_name: str
    goal_id: str
    arguments_json: str
    emitter: ToolEventEmitter
    phase: str = "accepted"
    result: ToolResult | None = None
    last_event_ns: int | None = None


@dataclass(frozen=True, slots=True)
class ActionShutdownOutcome:
    """Best-effort shutdown state; cancellation admission is not terminal confirmation."""

    active_goal_id: str | None
    cancel_requested: bool
    terminal_confirmed: bool
    active_goal_ids: tuple[str, ...] = ()


class MotionActionEndpoint:
    """Action SPI implementation with one independent concurrency slot per motion group.

    Two different groups may execute simultaneously (for example ``right_arm`` and
    ``left_arm``); a second goal for a group that is already executing is rejected
    with ``RESOURCE_BUSY`` (retryable). Retrying one ``ToolExecutionKey`` with
    identical arguments is idempotent and never resends.
    """

    def __init__(
        self,
        send_goal: GoalSender,
        send_cancel: CancelSender,
        *,
        result_cache_size: int = 128,
        feedback_interval_ms: int = 100,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        epoch_ms: Callable[[], int] = lambda: time.time_ns() // 1_000_000,
    ) -> None:
        if result_cache_size < 1 or feedback_interval_ms < 1:
            raise ValueError("cache size and feedback interval must be positive")
        self._send_goal = send_goal
        self._send_cancel = send_cancel
        self._result_cache_size = result_cache_size
        self._feedback_interval_ns = feedback_interval_ms * 1_000_000
        self._clock_ns = clock_ns
        self._epoch_ms = epoch_ms
        self._executions: OrderedDict[ToolExecutionKey, _Execution] = OrderedDict()
        self._by_goal_id: dict[str, ToolExecutionKey] = {}
        self._active_by_group: dict[str, ToolExecutionKey] = {}
        self._accepting = True

    @property
    def active_group_names(self) -> tuple[str, ...]:
        """Return the motion groups that currently hold an execution slot."""
        return tuple(self._active_by_group)

    def is_group_active(self, group_name: str) -> bool:
        """Report whether one motion group currently has an active execution."""
        return group_name in self._active_by_group

    def group_for_goal(self, goal_id: str) -> str | None:
        """Return the motion group that owns one goal ID, if it is still retained."""
        key = self._by_goal_id.get(goal_id)
        if key is None:
            return None
        execution = self._executions.get(key)
        return None if execution is None else execution.group_name

    async def start(
        self,
        request: ToolRequest,
        context: ToolContext,
        events: ToolEventEmitter,
    ) -> ToolAccepted:
        kind = context.operation
        if kind not in (
            "move_joints",
            "move_pose",
            "move_cartesian_line",
            "move_cartesian_delta",
        ):
            raise _endpoint_error("FORGE_PROTOCOL_UNKNOWN_OPERATION", f"unknown operation {kind!r}")
        if not self._accepting:
            raise _endpoint_error(
                "FORGE_ENDPOINT_STOPPING",
                "motion Action endpoint is shutting down and no longer accepts goals",
                retryable=True,
            )
        if context.deadline_ms is not None and self._epoch_ms() >= context.deadline_ms:
            raise _endpoint_error(
                "FORGE_DEADLINE_EXCEEDED",
                "the Tool invocation deadline has expired",
            )
        key = context.execution_key
        arguments_json = json.dumps(request.arguments, sort_keys=True, separators=(",", ":"))
        existing = self._executions.get(key)
        if existing is not None:
            if existing.kind != kind or existing.arguments_json != arguments_json:
                raise _endpoint_error(
                    "FORGE_EXECUTION_CONFLICT",
                    "execution key was already used with different action arguments",
                )
            return ToolAccepted(
                details={
                    "goal_id": existing.goal_id,
                    "group_name": existing.group_name,
                    "idempotent": True,
                }
            )
        try:
            goal = _goal(kind, request.arguments)
        except ToolEndpointError:
            raise
        except (TypeError, ValueError) as exc:
            raise _endpoint_error("MOTION_INVALID_GOAL", str(exc)) from exc
        group_name = goal.group_name
        active = self._active_by_group.get(group_name)
        if active is not None:
            raise _endpoint_error(
                "RESOURCE_BUSY",
                f"motion group {group_name!r} already has an active goal",
                retryable=True,
            )
        goal_id = goal_id_for_key(key)
        execution = _Execution(key, kind, group_name, goal_id, arguments_json, events)
        self._executions[key] = execution
        self._by_goal_id[goal_id] = key
        self._active_by_group[group_name] = key
        try:
            self._send_goal(kind, goal_id, goal)
        except Exception:
            self._executions.pop(key, None)
            self._by_goal_id.pop(goal_id, None)
            self._active_by_group.pop(group_name, None)
            raise
        execution.phase = "running"
        return ToolAccepted(
            details={
                "goal_id": goal_id,
                "group_name": group_name,
                "idempotent": False,
            }
        )

    def begin_shutdown(self) -> ActionShutdownOutcome:
        """Stop admission and request cancellation without claiming terminal completion."""
        self._accepting = False
        active = [
            self._executions[key]
            for key in self._active_by_group.values()
            if key in self._executions
        ]
        if not active:
            return ActionShutdownOutcome(
                active_goal_id=None,
                cancel_requested=False,
                terminal_confirmed=True,
                active_goal_ids=(),
            )
        goal_ids = tuple(
            execution.goal_id for execution in active if execution.result is None
        )
        unconfirmed_count = 0
        all_cancels_sent = True
        for execution in active:
            if execution.result is not None:
                continue
            unconfirmed_count += 1
            if execution.phase == "stopping":
                continue
            try:
                self._send_cancel(execution.kind, execution.goal_id)
            except Exception:
                logger.exception("failed to request cancellation during Action endpoint shutdown")
                all_cancels_sent = False
                continue
            execution.phase = "stopping"
        return ActionShutdownOutcome(
            active_goal_id=goal_ids[0] if len(goal_ids) == 1 else None,
            cancel_requested=bool(unconfirmed_count > 0 and all_cancels_sent),
            terminal_confirmed=unconfirmed_count == 0,
            active_goal_ids=goal_ids,
        )

    async def cancel(
        self, key: ToolExecutionKey, reason: str | None = None
    ) -> ToolControlResponse:
        execution = self._executions.get(key)
        if execution is None:
            return ToolControlResponse(
                command="cancel",
                status="rejected",
                error=ToolError(
                    code="FORGE_EXECUTION_NOT_FOUND",
                    message="execution key is unknown",
                ),
            )
        if execution.result is not None:
            return ToolControlResponse(command="cancel", status="terminal")
        if execution.phase != "stopping":
            self._send_cancel(execution.kind, execution.goal_id)
            execution.phase = "stopping"
        return ToolControlResponse(
            command="cancel",
            status="accepted",
            details={
                "goal_id": execution.goal_id,
                "group_name": execution.group_name,
                "reason": reason,
            },
        )

    async def status(self, key: ToolExecutionKey) -> ToolExecutionStatus:
        execution = self._executions.get(key)
        if execution is None:
            return ToolExecutionStatus(
                phase="unknown",
                error=ToolError(
                    code="FORGE_EXECUTION_NOT_FOUND",
                    message="execution key is unknown or its result expired",
                ),
            )
        return ToolExecutionStatus(
            phase=execution.phase,  # type: ignore[arg-type]
            error=execution.result.error
            if execution.phase in ("failed", "unknown") and execution.result is not None
            else None,
            details={
                "goal_id": execution.goal_id,
                "group_name": execution.group_name,
                "operation": execution.kind,
            },
        )

    async def result(self, key: ToolExecutionKey) -> ToolResultResponse:
        execution = self._executions.get(key)
        if execution is None:
            return ToolResultResponse(status="not_found")
        if execution.result is None:
            return ToolResultResponse(status="pending")
        return ToolResultResponse(status="available", result=execution.result)

    async def handle_feedback(
        self, goal_id: str, feedback: MoveJointsFeedback | MovePoseFeedback
    ) -> None:
        execution = self._execution_for_goal(goal_id)
        if execution is None or execution.result is not None:
            return
        now_ns = self._clock_ns()
        if (
            execution.last_event_ns is not None
            and now_ns - execution.last_event_ns < self._feedback_interval_ns
        ):
            return
        execution.last_event_ns = now_ns
        event = ToolEvent(
            type="progress",
            data={
                "goal_id": goal_id,
                "group_name": execution.group_name,
                "phase": feedback.phase,
                "progress": feedback.progress,
                "elapsed_ms": feedback.elapsed_ns / 1_000_000,
                "message": feedback.message,
            },
        )
        try:
            await execution.emitter.emit(event)
        except Exception:
            logger.exception("failed to emit advisory motion progress event")

    async def handle_result(
        self,
        goal_id: str,
        result: MoveJointsResult | MovePoseResult,
        goal_status: str,
    ) -> None:
        execution = self._execution_for_goal(goal_id)
        if execution is None or execution.result is not None:
            return
        outputs = {
            "goal_id": goal_id,
            "group_name": execution.group_name,
            "motion_result": _jsonable(result),
        }
        code = result.error_code
        if goal_status == "succeeded" and code == "SUCCESS":
            execution.phase = "completed"
            execution.result = ToolResult(status="succeeded", outputs=outputs)
            event_type = "executor_completed"
        elif goal_status == "canceled" or code == "CANCELED":
            execution.phase = "cancelled"
            execution.result = ToolResult(status="cancelled", outputs=outputs)
            event_type = "cancelled"
        else:
            error = _terminal_error(code, result.message)
            execution.phase = "failed"
            execution.result = ToolResult(status="failed", outputs=outputs, error=error)
            event_type = "executor_failed"
            code = error.code
        if self._active_by_group.get(execution.group_name) == execution.key:
            del self._active_by_group[execution.group_name]
        try:
            await execution.emitter.emit(
                ToolEvent(type=event_type, data={"goal_id": goal_id, "error_code": code})
            )
        except Exception:
            logger.exception("failed to emit advisory motion terminal event")
        self._executions.move_to_end(execution.key)
        self._trim_cache()

    def _execution_for_goal(self, goal_id: str) -> _Execution | None:
        key = self._by_goal_id.get(goal_id)
        return None if key is None else self._executions.get(key)

    def _trim_cache(self) -> None:
        terminal = sum(item.result is not None for item in self._executions.values())
        while terminal > self._result_cache_size:
            key, execution = next(
                (key, item) for key, item in self._executions.items() if item.result is not None
            )
            self._executions.pop(key)
            self._by_goal_id.pop(execution.goal_id, None)
            terminal -= 1


__all__ = [
    "ACTION_DESCRIPTOR",
    "ACTION_ENDPOINT_ID",
    "ActionShutdownOutcome",
    "MotionActionEndpoint",
    "goal_id_for_key",
]
