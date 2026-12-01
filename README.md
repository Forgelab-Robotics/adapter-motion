# Forge Motion

[English](README.md) | [简体中文](README_zh.md)

## Node interfaces and wiring

The action policy accepts motion Tool calls. The motion server plans trajectories from joint state, sends them to a trajectory controller and reports execution progress to the policy.

| Entry point | Inputs | Outputs | Typical upstream | Typical downstream |
| --- | --- | --- | --- | --- |
| `forge-motion-action-policy` | `tick`, `tool_in`, `<operation>_feedback`, `<operation>_result` | `tool_out`, `<operation>_goal`, `<operation>_cancel` | gateway / planner | gateway / planner |
| `forge-motion-server` | `tick`, `joint_state`, `<operation>_goal`, `<operation>_cancel`, `trajectory_feedback`, `trajectory_result` | `trajectory_goal`, `trajectory_cancel`, `<operation>_feedback`, `<operation>_result` | policy / controller / robot | controller / policy |

Declared commands · [pyproject.toml](packages/motion_server/pyproject.toml) (`forge-motion-server`, `forge-motion-action-policy`)

Port definitions · [action_endpoint.py](packages/motion_server/src/forge_motion_server/action_endpoint.py) · [node.py](packages/motion_server/src/forge_motion_server/node.py) · [policy_main.py](packages/motion_server/src/forge_motion_server/policy_main.py) · [policy_nodes.py](packages/motion_server/src/forge_motion_server/policy_nodes.py)

Example connections

- [examples/piper_fake_plant/dataflow.smoke.yaml](examples/piper_fake_plant/dataflow.smoke.yaml) — `motion_action_client/move_joints_goal` → `motion_server/move_joints_goal` · `motion_server/trajectory_goal` → `joint_trajectory_controller/trajectory_goal`

### Endpoints and Tool bindings

The provider announces its descriptor over `tool_out` and receives Gateway messages on `tool_in`. Public Tool IDs come from `tools.specs` in the deployment profile.

| Endpoint | Operation | Semantics | What it does |
| --- | --- | --- | --- |
| `motion.server` | `move_joints` | Action | Plan and execute a joint target. |
| `motion.server` | `move_pose` | Action | Plan and execute an end-effector pose. |
| `motion.server` | `move_cartesian_line` | Action | Move along a Cartesian line. |
| `motion.server` | `move_cartesian_delta` | Action | Apply a relative Cartesian displacement. |

Descriptor and registration · [action_endpoint.py](packages/motion_server/src/forge_motion_server/action_endpoint.py) · [endpoint_lease.py](packages/motion_server/src/forge_motion_server/endpoint_lease.py) · [policy_nodes.py](packages/motion_server/src/forge_motion_server/policy_nodes.py)

| Tool ID in the example profile | Endpoint / operation | Binding source |
| --- | --- | --- |
| `motion.move_pose` | `motion.server / move_pose` | [adapter-franka-fr3 / gateway.yaml](https://github.com/PhyAgentOS/adapter-franka-fr3/blob/764d8c71a597da6b7a695d7ccce03359ebffc985/examples/03_workflows/paos_move_arm_by_ee/skill/profiles/franka_fake/gateway.yaml) |

Request and result contracts · [TOOL_ENDPOINTS.md](packages/motion_server/TOOL_ENDPOINTS.md)

### Version lines

| Branch | Runtime family | Source for this line |
| --- | --- | --- |
| `master` | Forge 2.x | [pyproject.toml](packages/motion_server/pyproject.toml) · [interface](packages/motion_server/src/forge_motion_server/action_endpoint.py) |
| `stable/1.x` | Forge 1.x | [pyproject.toml](https://github.com/PhyAgentOS/operator-motion/blob/85f48e253af1f9fbcc0953f1291b548921154f22/packages/motion_server/pyproject.toml) · [interface](https://github.com/PhyAgentOS/operator-motion/blob/85f48e253af1f9fbcc0953f1291b548921154f22/packages/motion_server/src/forge_motion_server/action_endpoint.py) |

On `stable/1.x`, `motion.server` exposes `move_joints` and `move_pose`. The two Cartesian operations and grouped trajectory ports apply to the default branch.

## BREAKING CHANGE: Forge 2.x / Dora 1.x migration

This migration from Forge 1.x / Dora 0.4.x requires coordinated deployment. Align the Forge packages, Dora CLI/coordinator/daemon, this node and its peer nodes before connecting a dataflow; replacing only one node in a Forge 1.x deployment is unsupported. Rebuild and redeploy executable artifacts with the matching environment. Keep `stable/1.x` for deployments that still use the previous stack.

The validated Python baseline is `forge-msgs==2.1.0`, `Pillow==13.0.0`, `forge-common==2.1.0`, the applicable `forge-robot` / `forge-policy` / `forge-kinematics` / `forge-tool` packages at `2.0.0`, and `dora-rs==1.0.1`. Respect this repository's Python and SDK platform requirements. Forge package families have independent versions. Rust nodes retain the published `forge_msgs` crate `2.0.0` with Dora `1.0.1`; Python Msgs `2.1.0` does not require a nonexistent Rust `2.1.0` release. The `forge_msgs.v1` message namespace remains unchanged.

This notice describes the deployment break from the previous stack; it does not declare hardware, real-model or sustained-run acceptance complete. See [this round's verification report](migration/msgs-2.1.0-report.json) for actual tests and outstanding gates.

Dora-native multi-group motion planning and execution orchestration for Forge robots.

```text
Manipulation / application goals
        -> MoveJoints / MovePose / MoveCartesianLine / MoveCartesianDelta
        -> MotionServer (one independent execution slot per configured group)
        -> FollowJointTrajectory (trajectory_goal or trajectory_goal/<group_name>)
        -> actuator-facing controllers
```

The repository is a UV workspace of independently installable motion packages. It ships
`forge-motion-server`; shared trajectory processing, collision checking, planning scenes, and
streaming servo packages should only be extracted when real additional consumers require them.

## Node, Endpoint and Tool API

| Item | Current implementation |
| --- | --- |
| Production Nodes | 2: `motion_server` and `motion_action_policy`; source commands `forge-motion-server` and `forge-motion-action-policy` |
| Auxiliary programs | Examples such as fake plants are excluded from the production Node count |
| Tool integration | Dora `ToolMessage` provider; caller-facing access through Gateway |
| Direct HTTP Tool API | 0; the Nodes do not listen on HTTP; Gateway owns the invocation URL |
| Endpoints | 1: `motion.server`; its provider is `motion_action_policy`, not `motion_server` |
| Operations | 4: `move_joints`, `move_pose`, `move_cartesian_line`, and `move_cartesian_delta` (all Action, cancellable, status supported; each operation descriptor declares `max_concurrency = 8` with 1 independent slot per `group_name`) |
| Gateway Tools | Deployment-defined in `tools.specs`; for example `robot-control-sim` binds `sim.set_joint_positions` and `sim.move_eef`, and deployments may also bind `move_cartesian_line` and `move_cartesian_delta` |

| Example Tool ID | Endpoint / operation | Provider Node |
| --- | --- | --- |
| `sim.set_joint_positions` | `motion.server / move_joints` | `motion_action_policy` |
| `sim.move_eef` | `motion.server / move_pose` | `motion_action_policy` |
| `motion.move_cartesian_line` | `motion.server / move_cartesian_line` | `motion_action_policy` |
| `motion.move_cartesian_delta` | `motion.server / move_cartesian_delta` | `motion_action_policy` |

```text
Gateway -> motion_action_policy -> motion_server -> joint_trajectory_controller -> Adapter / simulator
```

`motion_action_policy` handles the Tool lifecycle, per-group admission precheck, and Wire argument
translation; `motion_server` handles fresh state, FK/IK, straight Cartesian lines, atomic relative
Cartesian deltas, trajectories, and per-group controller orchestration:

- **Multi-group concurrency & opt-in trajectory ports**: disjoint kinematic groups (for example
  `right_arm` and `left_arm`) execute and cancel concurrently, while overlapping-joint or same-group
  contention is rejected with `BUSY`. Child controller ports default to flat `trajectory_goal` /
  `trajectory_cancel` (`use_group_trajectory_ports: false`) for 100% backward compatibility; set
  `use_group_trajectory_ports: true` to emit `trajectory_goal/<group_name>` and
  `trajectory_cancel/<group_name>`.
- **Cartesian primitives**: `move_cartesian_line` interpolates straight-line TCP paths with
  previous-waypoint-only IK seeding and rejects singular branch flips as `JOINT_JUMP_DETECTED`;
  `move_cartesian_delta` composes base- or tool-frame relative micro-motions atomically after
  verifying a continuous stationary history window (`delta_stationary_window_ms = 60`,
  `delta_stationary_max_velocity = 0.02`).
- **Tool SPI error mapping**: `Move*Result.error_code == "BUSY"` on the Dora wire maps to
  `ToolError.code == "RESOURCE_BUSY"` (`retryable=True`) at the Tool SPI layer while preserving
  `"BUSY"` in `outputs.motion_result.error_code`.

A hardware-free JSON-lines preflight helper is available as
`python -m forge_motion_server.route_preflight`; it adds no production Node, Endpoint or Tool
operation. `motion_action_policy` and `motion_server` are separate Nodes: the word `server` in the
Endpoint ID does not route the provider to the compute Node.

For complete configuration, arguments, units, and wire contracts, see
[config.example.yaml](config.example.yaml), the
[Action endpoint](packages/motion_server/src/forge_motion_server/action_endpoint.py),
[TOOL_ENDPOINTS.md](packages/motion_server/TOOL_ENDPOINTS.md), and the
[motion_server package guide](packages/motion_server/README.md). Joint values use rad/m according to
joint type; pose positions use metres.

Compatibility: current dependency declarations are `dora-rs>=1.0.1,<2`, `forge-kinematics>=2.0.0,<3`, `forge-msgs>=2.1.0,<3`, and `scipy>=1.14,<2`. See [pyproject.toml](packages/motion_server/pyproject.toml) and [uv.lock](uv.lock). The Tool protocol implementation comes from the official `forge-tool[dora]` distribution. These declarations do not guarantee cross-version interoperability; also check the build revision and Skill lock when using artifacts.

Changes to Node entrypoints, Endpoints or Tool APIs must update this section and the associated configuration/contracts. Follow the [Node README contract](https://github.com/PhyAgentOS/forge/blob/master/CONTRIBUTING.md#node-readme-contract).

## Packages

- `packages/motion_server`: fresh-state and continuous stationary-window validation, Forge FK/IK,
  straight Cartesian line and atomic delta planning, quintic time parameterization, per-group
  parent/child Dora Action orchestration, cancel propagation, and final residual checking.

## Scope

Motion determines how a configured kinematic group reaches a joint or Cartesian target. It does not
contain object/manipulation semantics, hardware protocols, motor loops, or low-level
`JointCommand` generation.
The optional preflight helper interprets application waypoint labels outside the
MotionServer action core. It checks sequential IK and sampled TCP height, and
does not provide whole-robot collision checking.

The default planning budget is 1000 ms. Numerical IK position tolerance is
`min(completion_position_tolerance * 0.5, 0.002)` metres, with orientation cost
weight 0.01 and DLS damping 0.1. Up to 12 numerical attempts (covering bounded/unbounded midpoint,
local Gaussian perturbations, and full-range uniform seeds), each limited to 80 ms, share the
planning budget. These settings are defaults when omitted; explicit configuration overrides them.
See [config.example.yaml](config.example.yaml) and the
[configuration and fallback guide](packages/motion_server/README.md#ik-stationary-window-and-routing-defaults).

See `examples/piper_fake_plant/` for the full Piper fake-plant integration smoke.

## Development

Use Python 3.12 and `uv`:

```bash
uv sync --frozen --all-groups
PYTHONPATH=src uv run pytest -q
```

Start the server against the annotated example config:

```bash
uv run forge-motion-server --config config.example.yaml
```

Tool protocol code is supplied by the official `forge-tool[dora]` distribution. Optional
standalone executables can be built with `scripts/build_pyinstaller.sh`.

## License

[Apache License 2.0](LICENSE). Runtime dependencies are not distributed with
this source repository and retain their respective licenses; see
[NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Review the complete bundled artifact before publishing standalone executables.

## Forge 2.x migration

This branch prepares node version `2.1.0` for Dora 1.x, frozen to Dora `1.0.1` for migration validation. It uses the official Forge 2.x distributions; Common is at least `2.1.0`. Regenerated locks and all executable entrypoints are part of the change.

Every change report must list repository, changes and test evidence, including per-node `dora run` records and a chained test containing `adapter-forge-gateway`. Unavailable hardware/model checks remain pending. Source PRs do not publish stable releases or synchronize GitLab; synchronization follows full acceptance.

ToolEndpoint implementations now come from `forge-tool[dora]>=2.0.0,<3`. The former repository-local Tool copy and private message imports are removed; messages use the public `forge_msgs.ToolMessage`.

## Versioned releases

**Mandatory tag-first release rule:** merge the version/lock change, create an annotated version tag on that reviewed commit, build that exact tag, validate the artifacts, then publish. Moving branch names, untagged commit IDs and replacement of published tags are not release inputs.

| Release line | Source | Node/package version | Runtime |
| --- | --- | --- | --- |
| Forge 1.x | `stable/1.x` | `1.x`, tag `v1.X.Y` | Forge 1.x / Dora 0.4.x |
| Forge 2.x | `master` | `2.x`, tag `v2.X.Y` | Forge 2.x / Dora 1.x |

**Legacy normalization:** nodes previously at 0.x on `stable/1.x` release as **1.0.0**, retaining Forge 1.x / Dora 0.4.x dependencies and runtime behavior. Existing 1.x package versions are retained. Node/package majors now follow the Forge compatibility line; a 0.x tag is rejected.

Run **Build versioned release** from `master` for either line. First merge the version/lock changes into the selected source branch, then create an unused **annotated** tag on that reviewed commit. The tag must match package metadata. Never move existing tags or reuse a published version. Dispatch uses the workflow's reviewed tooling with the exact tagged source, so legacy tags need not contain the new release helper.

```bash
# Replace with an existing, reviewed and unpublished tag matching source metadata.
TAG=v1.X.Y
gh workflow run release.yml --ref master -f release_line=1.x -f tag="$TAG"
TAG=v2.X.Y
gh workflow run release.yml --ref master -f release_line=2.x -f tag="$TAG"
```

The workflow verifies tag type, source commit, branch ancestry, source version and locked Forge/Dora compatibility. It builds source archives and wheel/sdist where supported, checks Python distribution metadata and SHA-256, and creates or attaches to a **draft GitHub Release**. Published releases/assets are not overwritten; review all build results and acceptance evidence before publishing. This workflow does not publish node packages to PyPI.

Set `build_binaries=true` to call the existing Ubuntu 20.04 binary workflow; its existing architecture, CLI and archive checks remain in force. You can also run `build-ubuntu20.yml` directly with `ref`, `version` and `release_line`; `ref` must be an annotated tag, not a moving branch. Binary artifacts are attached only after all selected jobs succeed.

The source archive preserves the tagged tree; external SDKs/submodules, model downloads and site configuration remain separate prerequisites. A dependency or SDK build failure is not successful release acceptance. Build success does not establish single-node or Gateway-chain `dora run`, hardware, real-model, sustained-run or rollback acceptance. Every acceptance chain must include `adapter-forge-gateway` from the same compatibility line. Forge 2.x is a **breaking change**: align Forge libraries, node versions and Dora across the entire deployment; keep 1.x on its maintenance branch.
