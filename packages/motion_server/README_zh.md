# Forge Motion Server（多组运动服务器）

[English](./README.md) | [简体中文](./README_zh.md)

Dora 原生的多组运动 Action 服务器。它校验新鲜的机器人状态，规划平滑的关节轨迹（以及笛卡尔直线与原子相对微动
路径），按关节组委托 `FollowJointTrajectory` 执行，按组透传取消与反馈，并对最终关节或笛卡尔残差做权威校
验。

本节点不直接发送 `JointCommand`；面向执行器的控制仍由关节轨迹控制器负责。

## 架构

```text
MoveJoints / MovePose / MoveCartesianLine / MoveCartesianDelta
        -> MotionServer（每个配置组一个独立执行槽位）
        -> FollowJointTrajectory  (trajectory_goal 或 trajectory_goal/<group_name>)
        -> JointTrajectoryController（共享扁平端口或每组一个实例）
        -> JointCommand
        -> robot driver
```

`MovePose` 使用 `forge-kinematics`，以最新完整关节状态作为 IK 初值。FK/IK 严格使用配置的
`base_frame -> tip_frame` 关系，服务器不会施加隐式工具长度补偿。

## Dora 端口

输入：

- `tick`
- `joint_state`：`forge_msgs.JointState`
- `move_joints_goal`、`move_joints_cancel`
- `move_pose_goal`、`move_pose_cancel`
- `move_cartesian_line_goal`、`move_cartesian_line_cancel`
- `move_cartesian_delta_goal`、`move_cartesian_delta_cancel`
- `trajectory_feedback[/<group_name>]`、`trajectory_result[/<group_name>]`（来自子控制器）

输出：

- `move_joints_feedback`、`move_joints_result`
- `move_pose_feedback`、`move_pose_result`
- `move_cartesian_line_feedback`、`move_cartesian_line_result`
- `move_cartesian_delta_feedback`、`move_cartesian_delta_result`
- `use_group_trajectory_ports` 为 `false`（默认）时：`trajectory_goal`、`trajectory_cancel`
- `use_group_trajectory_ports` 为 `true` 时：`trajectory_goal/<group_name>`、`trajectory_cancel/<group_name>`

所有 Action 事件都携带 Dora `goal_id` 元数据；终态结果额外携带小写
`goal_status = succeeded | aborted | canceled`。出站元数据采用扁平键值，入站同时兼容扁平元数据与
`parameters` 信封。

`use_group_trajectory_ports` 默认值为 `false`，确保与既有单控制器扁平端口（`trajectory_goal` /
`trajectory_cancel`）部署 100% 向后兼容；当多组需要路由至独立控制器（例如双臂场景的
`trajectory_goal/right_arm` 与 `trajectory_goal/left_arm`）时，显式配置
`use_group_trajectory_ports: true` 即可启用按组端口。入站 `trajectory_feedback[/<group_name>]` 与
`trajectory_result[/<group_name>]` 无论是否带组后缀均被接受，由子 `goal_id` 决定所属运动组。

## 多组并发

每个配置组拥有一个独立执行槽位，因此互不相交的组（如 `right_arm` 与 `left_arm`）可并发执行并独立取消：

- 同一组已有执行中的目标时，新目标以 `BUSY` 拒绝；
- 与执行中组共享关节的组（例如 `whole_body` 与 `right_arm` 共享关节）同样以 `BUSY` 拒绝，并在消息中列出
  共享关节名；
- 相互独立的组并发接纳，每条反馈/结果/tick 输出都携带所属 `group_name`，供 Dora 适配层路由到对应端口。

Tool 端点按 `group_name` 维护同等并发门禁，并将 Dora 线路上的 `Move*Result.error_code == "BUSY"` 映射为
Tool SPI 层的 `ToolError.code == "RESOURCE_BUSY"`（`retryable=True`），同时在
`outputs.motion_result.error_code` 中保留原始 `"BUSY"`，使 Tool 调用方能够明确区分瞬态资源繁忙与永久失
败。

## 操作

### `move_joints`

单个组的完整、严格有序关节目标。

### `move_pose`

通过有界多初值 IK 求解笛卡尔位姿目标，再以同步五次关节轨迹执行。

### `move_cartesian_line`

从实测 TCP 位姿到 `target_pose` 的笛卡尔直线段：

- 位移按 `5 mm` 步长（`step_m`）插值，姿态按 `Slerp` 步长（`step_rad`）插值；
- 每个路径点由 `forge_kinematics.plan_cartesian_line` 求解，且唯一初值为上一路径点，奇异分支翻转会在任
  何物理运动下发前以 `JOINT_JUMP_DETECTED` 拒绝；
- 保留稠密路径点，并用归一化五次弧长进度做时间参数化（`plan_waypoint_quintic_trajectory`），严格按链式
  法则 `dq/dt = (dq/du) * (du/dt)` 计算速度，再由缩放后的关节速度/加速度上限反解时长；
- 路径点数值接受门限（`1 mm`、`0.01 rad`）严于物理到位容差，防止逐点误差将轨迹“弓弯”。

由于 `JOINT_JUMP_DETECTED` 不在 `forge_msgs.MovePoseResult.error_code` 枚举中，Dora 线路上承载
`PLANNING_FAILED` 且消息以 `JOINT_JUMP_DETECTED: ` 开头；Tool 端点将该前缀还原为不可重试的
`JOINT_JUMP_DETECTED`。

### `move_cartesian_delta`

面向低层原语的原子相对微动：

- 在持有该组执行槽位期间，将实测起始变换与 `translation_m`、`axis_angle_rad` 复合，消除“先测再规划”的竞
  态窗口；
- `translation_frame` / `rotation_frame` 接受 `"base"`（或配置的 `base_frame`）与 `"tcp"`（或配置的
  `tip_frame`），其余返回 `INVALID_FRAME`；基座系增量左乘，工具系增量右乘；
- 起始状态必须同时通过瞬时与连续静止窗口检查：任一关节速度超过 `start_velocity_tolerance`，或未能在连续
  `delta_stationary_window_ms`（默认 `60` ms）历史窗口内保持所有采样速度不超过
  `delta_stationary_max_velocity`（默认 `0.02` rad/s），均以 `PLANNING_FAILED` 拒绝；
- 复合得到的目标位姿随后按同一条经过校验的笛卡尔直线执行。

本包只暴露纯几何运动，不包含抓取、夹爪或特定工具语义。

## 核心行为

- 每个组一个活动目标，不相交组之间完全独立；
- 关节目标必须完整且顺序精确匹配，部分关节目标直接拒绝；
- 要求新鲜完整状态（`JointState` 关节名必须唯一），入站 `JointState` 允许包含额外或乱序关节；
- 实测起始关节若仅超出 URDF 限位几毫弧度（如静止时的编码器零偏），会在 `0.05 rad` 内夹紧作为 IK 初值，而
  轨迹仍从实测状态起步；超出该范围返回 `JOINT_LIMIT_VIOLATION`；
- 实测起始速度超过配置容差时拒绝目标；
- URDF 位置限位（含有限位旋转/移动关节与无界 `continuous` 连续旋转关节）通过 `forge-kinematics` 权威校
  验；
- 速度与加速度上限来自运动组配置；
- 同步五次时间缩放生成完整位置与速度，且起止端点速度、加速度均为零；
- 低于可行最小时长的 `requested_duration` 会被拒绝而不会静默改写；
- 取消会周期重试以闭合“目标/取消”投递竞态，仅在子轨迹 Action 确认 canceled 后进入终态；
- 子控制器拒绝与子执行失败映射为不同的父错误码；
- 子结果缺失会触发有界执行超时并向下发起取消；
- 子成功后进入短暂 settling 窗口，等待最新 `JointState` 完成关节或 FK 位姿残差校验；
- `BUSY`、活动重复、同 ID 冲突、有界结果缓存与终态重放语义与 Forge 关节轨迹控制器保持一致。

本包不提供碰撞检测、规划场景、OMPL、流式伺服控制或硬实时电机控制。

## IK、静止窗口与路由默认值

YAML 省略可选字段时，`MotionServerConfig` 与 `MotionGroupConfig` 使用以下默认值：

| 配置项 | 作用域 | 默认值 | 含义 |
| --- | --- | ---: | --- |
| `planning_timeout_ms` | server | `1000` | 单次 IK 请求或单条笛卡尔直线的总预算（ms） |
| `use_group_trajectory_ports` | server | `false` | 按组子轨迹端口开关（默认 `false` 保持扁平端口；`true` 启用 `trajectory_goal/<group_name>`） |
| `ik_position_tolerance_scale` | group | `0.5` | 数值位置容差与物理到位容差的比例 |
| `ik_position_tolerance_max_m` | group | `0.002` | 数值位置容差上限（m） |
| `ik_orientation_weight` | group | `0.01` | 姿态代价权重；候选接受仍校验请求姿态容差 |
| `ik_damping` | group | `0.1` | 主 DLS 阻尼系数 |
| `ik_max_attempts` | group | `12` | 下发轨迹前的最大数值搜索次数（覆盖 `index >= 4` 的全域均匀初值采样） |
| `ik_attempt_timeout_ms` | group | `80` | 单次数值搜索预算（ms）；成功即提前返回 |
| `ik_seed_perturbation_rad` | group | `0.35` | 局部分支备用初值高斯扰动标准差（rad） |
| `delta_stationary_window_ms` | group | `60` | 接纳 `move_cartesian_delta` 前要求的连续静止历史窗口（ms） |
| `delta_stationary_max_velocity` | group | `0.02` | `delta_stationary_window_ms` 内允许的最大关节角速度/线速度（rad/s 或 m/s） |

数值位置容差取“缩放后的到位容差”与“配置上限”中的较小值；物理到位容差与请求姿态容差仍作为独立判据。显式
配置可覆盖上述默认值，机器人特定的速度、加速度与 URDF 限位必须显式提供。

IK 搜索依次尝试主 DLS、有界非线性最小二乘、加倍阻尼 DLS（`max(0.1, 2 * ik_damping)`）、区间中点初值（无
界轴回退至实测角）、三次局部高斯扰动，以及全域均匀采样初值（对 `continuous` 无界关节采样实测角周围
`[-pi, +pi]`）。每个候选解均经独立 FK 复核请求容差、硬限位及相对原始实测状态的位移上限；超差近似解绝不
执行。有界搜索耗尽不等同于全局不可达证明。

可选免硬件预检工具复用同一求解器检查顺序路径点与采样 TCP 高度，JSON-lines 入口为
`python -m forge_motion_server.route_preflight --config motion_server.yaml`。它不是生产 Dora 节点，也不
提供碰撞规划。离线验证见 `tests/` 与 `../../scripts/benchmark_ik.py`。

## 运行

```bash
forge-motion-server --config ../../config.example.yaml
```

```yaml
use_group_trajectory_ports: false  # 默认 false（扁平端口）；设为 true 启用 trajectory_goal/<group>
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

完整带注释的参数说明见仓库根目录 [../../config.example.yaml](../../config.example.yaml)；四进程 Dora 联
调示例（Piper URDF FK/IK + Forge 关节轨迹控制器 + 仿真被控对象）见
[../../examples/piper_fake_plant/](../../examples/piper_fake_plant/)。

## Tool 策略节点

Motion Action 策略节点通过 Forge Tool 协议暴露
`motion.server/move_joints|move_pose|move_cartesian_line|move_cartesian_delta`，不改变 `MotionServer`
领域语义：

```text
Forge Action Tool Wire
        -> MotionActionEndpoint（每个 group_name 一个并发槽位）
        -> Dora Motion Action 目标/取消
        -> MotionServer
             -> IK、直线与相对微动规划
             -> 按组 FollowJointTrajectory 编排
             -> settling 与残差校验
```

`MotionActionEndpoint` 仅负责协议适配：Tool 入参解析、`(invocation_id, attempt_id)` 生命周期、
status/result/cancel/event 映射及 Dora Motion 目标转换。FK、IK、轨迹规划、控制器编排和最终残差校验完全
保留在 `MotionServer` 中。

Dora Motion Action 仍作为独立进程边界保留，使原生 Dora 调用方无需依赖 Forge Tool/Gateway 即可直接使用
`MotionServer`。

```bash
forge-motion-action-policy
```

同一 `group_name` 已有活动目标时返回可重试的 `RESOURCE_BUSY`；当 `MotionServer` 因跨组共享关节返回
`BUSY` 时，端点同样将其映射为可重试的 `RESOURCE_BUSY`。

Action 描述符、严格入参、错误码映射、输出结构与 ToolSpec 示例详见 [TOOL_ENDPOINTS.md](TOOL_ENDPOINTS.md)。

## 测试

```bash
pytest
```

`tests/test_multigroup_and_cartesian.py` 覆盖双臂按组轨迹端口并发执行、扁平端口向后兼容、同组与共享关节
拒绝、Piper URDF 直线精度（偏离理想三维直线 `< 1.5 mm`、姿态误差 `< 0.02 rad`）、不可达与奇异直线拒绝、
基座系/工具系相对微动与连续静止窗口、按组取消隔离、JSON 线路编解码及路径点五次时间参数化。
