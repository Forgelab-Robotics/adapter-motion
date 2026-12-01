# Forge Motion

[English](README.md) | [简体中文](README_zh.md)

## 节点接口与接线

动作策略接收运动 Tool 调用，运动服务器结合关节状态规划轨迹，下发到轨迹控制器，再把执行进度返回策略。

| 运行入口 | 输入 | 输出 | 常见上游类型 | 常见下游类型 |
| --- | --- | --- | --- | --- |
| `forge-motion-action-policy` | `tick`, `tool_in`, `<operation>_feedback`, `<operation>_result` | `tool_out`, `<operation>_goal`, `<operation>_cancel` | Gateway / 规划器 | Gateway / 规划器 |
| `forge-motion-server` | `tick`, `joint_state`, `<operation>_goal`, `<operation>_cancel`, `trajectory_feedback`, `trajectory_result` | `trajectory_goal`, `trajectory_cancel`, `<operation>_feedback`, `<operation>_result` | 策略 / 控制器 / 机器人 | 控制器 / 策略 |

命令定义 · [pyproject.toml](packages/motion_server/pyproject.toml) (`forge-motion-server`, `forge-motion-action-policy`)

端口定义 · [action_endpoint.py](packages/motion_server/src/forge_motion_server/action_endpoint.py) · [node.py](packages/motion_server/src/forge_motion_server/node.py) · [policy_main.py](packages/motion_server/src/forge_motion_server/policy_main.py) · [policy_nodes.py](packages/motion_server/src/forge_motion_server/policy_nodes.py)

示例接线

- [examples/piper_fake_plant/dataflow.smoke.yaml](examples/piper_fake_plant/dataflow.smoke.yaml) — `motion_action_client/move_joints_goal` → `motion_server/move_joints_goal` · `motion_server/trajectory_goal` → `joint_trajectory_controller/trajectory_goal`

### Endpoint 注册与 Tool 映射

提供节点通过 `tool_out` 通告描述符，从 `tool_in` 接收 Gateway 消息。对外 Tool ID 由部署 profile 的 `tools.specs` 配置。

| Endpoint | Operation | 语义 | 功能 |
| --- | --- | --- | --- |
| `motion.server` | `move_joints` | Action | 规划并执行关节目标。 |
| `motion.server` | `move_pose` | Action | 规划并执行末端位姿目标。 |
| `motion.server` | `move_cartesian_line` | Action | 沿笛卡尔直线运动。 |
| `motion.server` | `move_cartesian_delta` | Action | 执行相对笛卡尔位移。 |

描述符与注册实现 · [action_endpoint.py](packages/motion_server/src/forge_motion_server/action_endpoint.py) · [endpoint_lease.py](packages/motion_server/src/forge_motion_server/endpoint_lease.py) · [policy_nodes.py](packages/motion_server/src/forge_motion_server/policy_nodes.py)

| 示例 profile 中的 Tool ID | Endpoint / operation | 映射来源 |
| --- | --- | --- |
| `motion.move_pose` | `motion.server / move_pose` | [adapter-franka-fr3 / gateway.yaml](https://github.com/PhyAgentOS/adapter-franka-fr3/blob/764d8c71a597da6b7a695d7ccce03359ebffc985/examples/03_workflows/paos_move_arm_by_ee/skill/profiles/franka_fake/gateway.yaml) |

请求与返回契约 · [TOOL_ENDPOINTS.md](packages/motion_server/TOOL_ENDPOINTS.md)

### 版本适用范围

| 分支 | 运行环境 | 对应版本源码 |
| --- | --- | --- |
| `master` | Forge 2.x | [pyproject.toml](packages/motion_server/pyproject.toml) · [接口实现](packages/motion_server/src/forge_motion_server/action_endpoint.py) |
| `stable/1.x` | Forge 1.x | [pyproject.toml](https://github.com/PhyAgentOS/operator-motion/blob/85f48e253af1f9fbcc0953f1291b548921154f22/packages/motion_server/pyproject.toml) · [接口实现](https://github.com/PhyAgentOS/operator-motion/blob/85f48e253af1f9fbcc0953f1291b548921154f22/packages/motion_server/src/forge_motion_server/action_endpoint.py) |

`stable/1.x` 的 `motion.server` 仅提供 `move_joints` 和 `move_pose`。两个笛卡尔操作与分组轨迹端口适用于默认分支。

## BREAKING CHANGE：Forge 2.x / Dora 1.x 迁移

本次从 Forge 1.x / Dora 0.4.x 升级需要协同部署。节点对接前必须对齐 Forge 包、Dora CLI/coordinator/daemon、本节点及上下游节点的版本；不支持在 Forge 1.x 部署中只替换单个节点。可执行产物也需要使用匹配环境重新构建和部署。仍使用旧技术栈的部署请保留在 `stable/1.x`。

本轮验证的 Python 基线为 `forge-msgs==2.1.0`、`Pillow==13.0.0`、`forge-common==2.1.0`、按需使用的 `forge-robot` / `forge-policy` / `forge-kinematics` / `forge-tool` 为 `2.0.0`，以及 `dora-rs==1.0.1`。同时遵守本仓库的 Python 和 SDK 平台要求。Forge 各包族独立发布，无需强行使用同一个版本号。Rust 节点继续使用已发布的 `forge_msgs` crate `2.0.0` 和 Dora `1.0.1`；Python Msgs `2.1.0` 不要求升级到尚未发布的 Rust `2.1.0`。消息命名空间 `forge_msgs.v1` 保持不变。

这里的 breaking change 指旧技术栈的部署迁移，不代表真机、真实模型或长时间运行已完成验收。实际测试和未完成项见[本轮验证报告](migration/msgs-2.1.0-report.json)。

面向 Forge 机器人的 Dora 原生多组运动规划与执行编排。

```text
操作 / 应用目标
        -> MoveJoints / MovePose / MoveCartesianLine / MoveCartesianDelta
        -> MotionServer（每个配置组一个独立执行槽位）
        -> FollowJointTrajectory（trajectory_goal 或 trajectory_goal/<group_name>）
        -> 面向执行器的控制器
```

仓库是由可独立安装的运动包组成的 uv 工作区，当前提供 `forge-motion-server`；
轨迹处理、碰撞检查、规划场景和流式伺服仅在确有额外使用方时再抽成共享包。

## Node、Endpoint 与 Tool API

| 项目 | 当前实现 |
| --- | --- |
| 生产 Node | 2：`motion_server` 与 `motion_action_policy`；源码命令分别为 `forge-motion-server`、`forge-motion-action-policy` |
| 辅助程序 | fake plant 等示例不计入生产 Node 数 |
| Tool 接入方式 | Dora `ToolMessage` provider；通过 Gateway 暴露调用入口 |
| 直接 HTTP Tool API | 0；本 Node 不监听 HTTP，调用地址属于 Gateway |
| Endpoint 数 | 1：`motion.server`；provider 是 `motion_action_policy`，不是 `motion_server` |
| operation 数 | 4：`move_joints`、`move_pose`、`move_cartesian_line`、`move_cartesian_delta`（均为 Action，可取消、可查状态；各 descriptor 声明 `max_concurrency = 8`，按 `group_name` 独立占用单槽位） |
| Gateway Tool 数 | 由部署 `tools.specs` 决定；例如 `robot-control-sim` 绑定 `sim.set_joint_positions` 与 `sim.move_eef`，部署也可绑定 `move_cartesian_line` 与 `move_cartesian_delta` |

| 示例 Tool ID | Endpoint / operation | provider Node |
| --- | --- | --- |
| `sim.set_joint_positions` | `motion.server / move_joints` | `motion_action_policy` |
| `sim.move_eef` | `motion.server / move_pose` | `motion_action_policy` |
| `motion.move_cartesian_line` | `motion.server / move_cartesian_line` | `motion_action_policy` |
| `motion.move_cartesian_delta` | `motion.server / move_cartesian_delta` | `motion_action_policy` |

```text
Gateway -> motion_action_policy -> motion_server -> joint_trajectory_controller -> Adapter / simulator
```

`motion_action_policy` 负责 Tool 生命周期、按组并发门禁预检与 Wire 参数转换；`motion_server` 负责新鲜状态、
FK/IK、笛卡尔直线、原子相对微动、轨迹生成与按组控制器编排：

- **多组并发与可选按组轨迹端口**：互不共享关节的运动组（例如 `right_arm` 与 `left_arm`）可并发执行并独立取
  消，同组或跨组共享关节冲突以 `BUSY` 拒绝。子控制器端口默认保持扁平 `trajectory_goal` / `trajectory_cancel`
  （`use_group_trajectory_ports: false`）以保证 100% 向后兼容；设为 `true` 时输出按组端口
  `trajectory_goal/<group_name>` 与 `trajectory_cancel/<group_name>`。
- **笛卡尔原语**：`move_cartesian_line` 使用仅以上一路径点为初值的直线插值求解并在运动前将奇异分支跳变以
  `JOINT_JUMP_DETECTED` 拒绝；`move_cartesian_delta` 在校验连续静止窗口（`delta_stationary_window_ms = 60`、
  `delta_stationary_max_velocity = 0.02`）后原子复合基座系或工具系相对微动。
- **Tool SPI 错误码映射**：Dora 线路上的 `Move*Result.error_code == "BUSY"` 在 Tool SPI 层映射为可重试的
  `ToolError.code == "RESOURCE_BUSY"`（`retryable=True`），同时在 `outputs.motion_result.error_code` 中保留
  原始 `"BUSY"`。

另提供不访问硬件的 JSON-lines 预检程序 `python -m forge_motion_server.route_preflight`；
它不新增生产 Node、Endpoint 或 Tool operation。`motion_action_policy` 与 `motion_server` 是两个独立 Node，不能因 Endpoint 名含 `server` 而把 provider 路由接到计算 Node。

完整配置参数、入参单位与协议契约见 [config.example.yaml](config.example.yaml)、
[Action endpoint](packages/motion_server/src/forge_motion_server/action_endpoint.py)、
[TOOL_ENDPOINTS.md](packages/motion_server/TOOL_ENDPOINTS.md) 与
[motion_server 包说明](packages/motion_server/README_zh.md)；关节值按关节类型使用 rad/m，位姿位置为 m。

兼容性：当前依赖声明为 `dora-rs>=1.0.1,<2`、`forge-kinematics>=2.0.0,<3`、`forge-msgs>=2.1.0,<3`、`scipy>=1.14,<2`；以 [pyproject.toml](packages/motion_server/pyproject.toml) 与 [uv.lock](uv.lock) 为准。Tool 协议实现来自正式 `forge-tool[dora]` 分发包。这些声明不构成跨版本互操作保证；使用制品时还需核对 build revision 和 Skill lock。

后续修改 Node 入口、Endpoint 或 Tool API 时，请同步更新本节及对应配置/契约，遵循 [Node README 规范](https://github.com/PhyAgentOS/forge/blob/master/CONTRIBUTING.md#node-readme-contract)。

## 包组成

- `packages/motion_server`：新鲜状态与连续静止窗口校验、Forge FK/IK、笛卡尔直线与原子相对微动规划、五次时间
  参数化、按组 Dora 父子 Action 编排、取消传播及最终残差检查。

## 职责范围

Motion 决定配置的运动学组如何到达关节或笛卡尔目标，
不承担物体操作语义、硬件协议、电机闭环或底层 `JointCommand` 生成。
可选预检程序在 MotionServer Action 核心之外解释应用层 waypoint 名称，
检查顺序 IK 和采样 TCP 高度，不提供全机器人碰撞检查。

默认规划总预算为 1000 ms，数值 IK 位置精度为
`min(动作到位容差 * 0.5, 0.002)` 米，姿态代价权重 0.01、DLS 阻尼 0.1。
最多 12 次数值搜索（覆盖有界/无界区间中点、局部高斯扰动与全域均匀初值采样），每次上限 80 ms，并共享总预算。
省略配置即使用这些默认值，显式配置仍可覆盖。详见 [config.example.yaml](config.example.yaml) 与
[配置与回退说明](packages/motion_server/README_zh.md#ik静止窗口与路由默认值)。

完整 Piper 仿真对象联调示例见 `examples/piper_fake_plant/`。

## 开发

使用 Python 3.12 和 `uv`：

```bash
uv sync --frozen --all-groups
PYTHONPATH=src uv run pytest -q
```

使用带注释的示例配置启动服务器：

```bash
uv run forge-motion-server --config config.example.yaml
```

Tool 协议由正式 `forge-tool[dora]` 分发包提供；`THIRD_PARTY_NOTICES.md` 保留旧副本的来源记录。
可选独立可执行文件通过 `scripts/build_pyinstaller.sh` 构建。

## Linux 发布制品

手动运行 **Build Ubuntu 20.04 binaries** 工作流时，`ref` 可指定提交、分支或标签；
工作流校验两个包的版本都与 `version` 一致，在 Ubuntu 20.04 中构建并检查两个 CLI。
输出包括合并压缩包，以及分别仅包含 `motion_server`、`motion_action_policy` 的单可执行文件压缩包。
发布附件同时包含 SHA-256 校验值、精确源码提交和锁定的运行依赖清单。
单 Node 安装使用独立压缩包，合并包包含两个程序。构建成功不代表独立的依赖审计已通过。
0.1.1 的 Pillow 12.3.0 限制已在本 Forge 2.x 分支通过 Msgs 2.1.0 / Pillow 13.0.0 解除。
本轮结果见上方报告；[此前验证更新](OPEN_SOURCE_AUDIT.md#011-verification-update-2026-11-09) 保留为历史记录。

## 许可证

本仓库使用 [Apache License 2.0](LICENSE)。运行时依赖不随源码仓库分发，
保留各自许可证，详见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
发布独立可执行文件前审查完整打包制品。

## Forge 2.x 迁移

本分支准备节点版本 `2.1.0`，适配 Dora 1.x，迁移验证锁定 Dora `1.0.1`。使用正式 Forge 2.x 分发包；Common 至少为 `2.1.0`。此次更新包括依赖锁文件与各独立可执行入口。

每轮报告必须列出仓库、改动和测试证据，包括各节点的 `dora run` 记录，以及包含 `adapter-forge-gateway` 的串联测试。缺少硬件或模型的验收项保持待验证。源码 PR 不等于正式发布；整体验收通过后再同步 GitLab。

ToolEndpoint 实现现由 `forge-tool[dora]>=2.0.0,<3` 提供；旧仓库内本地副本与私有消息导入已移除，消息统一使用公开的 `forge_msgs.ToolMessage`。

## 分版本发布

**发布规则（强制）：** 合并版本/锁文件修改 → 在已审查提交上创建 annotated 版本标签 → 从该标签精确构建 → 校验产物 → 发布。禁止使用移动分支、未打标签的提交构建 Release，禁止覆盖已发布标签。

| 维护线 | 源码 | 节点/包版本 | 运行时 |
| --- | --- | --- | --- |
| Forge 1.x | `stable/1.x` | `1.x`，标签 `v1.X.Y` | Forge 1.x / Dora 0.4.x |
| Forge 2.x | `master` | `2.x`，标签 `v2.X.Y` | Forge 2.x / Dora 1.x |

**旧版版本号统一：** `stable/1.x` 原为 0.x 的节点以 **1.0.0** 发布，保留 Forge 1.x / Dora 0.4.x 依赖与运行行为。已有 1.x 版本保留。节点/包主版本与 Forge 兼容线一致，不再接受 0.x 发布标签。

两条线均从 `master` 运行 **Build versioned release**。先将版本和锁文件修改通过 PR 合并至对应源码分支，再在已审查提交上创建未占用的 **annotated** 标签，标签必须匹配包元数据。禁止移动已有标签或复用已发布版本。工作流使用自身已审查的发布工具与精确标签源码，旧标签无需包含新发布脚本。

```bash
# 替换为已存在、已审查、未发布且与源码元数据一致的标签。
TAG=v1.X.Y
gh workflow run release.yml --ref master -f release_line=1.x -f tag="$TAG"
TAG=v2.X.Y
gh workflow run release.yml --ref master -f release_line=2.x -f tag="$TAG"
```

流水线校验标签类型、源码提交、分支归属、源码版本及锁定的 Forge/Dora 兼容性；构建源码归档及项目支持的 wheel/sdist，检查 Python 分发元数据与 SHA-256，并创建或附加至 **GitHub Release 草稿**。不覆盖已发布 Release 或产物；发布前检查全部构建结果与验收依据。该流程不发布节点包至 PyPI。

设置 `build_binaries=true` 复用已有 Ubuntu 20.04 二进制工作流，保留原架构、CLI 和归档校验。也可直接运行 `build-ubuntu20.yml`，传入 `ref`、`version`、`release_line`；`ref` 必须为 annotated 标签，不能为移动分支。仅在所有选定任务通过后附加二进制产物。

源码归档保留标签中的文件；外部 SDK/submodule、模型下载与现场配置仍是独立前置条件。依赖或 SDK 构建失败不能视为发布验收通过。构建成功不代表单节点或串联 `dora run`、真机、真实模型、长稳态或回滚验收通过；每条验收链必须包含相同兼容线的 `adapter-forge-gateway`。Forge 2.x 属于 **breaking change**，整个部署的 Forge 库、节点版本与 Dora 必须对齐；1.x 保留在维护分支。
