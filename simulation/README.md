# Thea Simulation Adapters

`thea-simulation` connects a user-managed benchmark episode to the same Thea
Harness interfaces used by a physical robot. It projects simulator cameras
(and optional mobile-base clearance) into current Observation, exposes
policy-backed continuous tools or validated discrete primitive tools, retains
post-execution evidence, and maps benchmark success to Evaluation as Exit
Codes.

## Choose a Benchmark

| Benchmark | Episode adapter | Control mode | Wrapped upstream API |
|---|---|---|---|
| [LIBERO](https://lifelong-robot-learning.github.io/LIBERO/) | `LiberoEpisode` | Continuous (`action_chunk_tool`) | `OffScreenRenderEnv`: `reset`, `step`, `check_success` |
| [RoboTwin 2.0](https://robotwin-platform.github.io/) | `RoboTwinEpisode` | Continuous (`action_chunk_tool`) | Task env: `setup_demo`, `get_obs`, `take_action`, `check_success` |
| [RoboCasa / RoboCasa365](https://robocasa.ai/) | `RoboCasaEpisode` | Continuous (`action_chunk_tool`) | MuJoCo/robosuite env: `reset`, `step`, `_check_success`, optional `BaseClearance` |
| [BEHAVIOR-1K / OmniGibson](https://behavior.stanford.edu/) | `Behavior1KEpisode` | Continuous (`action_chunk_tool`) | OmniGibson env/evaluator: `reset`, `get_obs`, `step`, nested `info["done"]["success"]` |
| LHPR-VLN ([Habitat-Sim](https://aihabitat.org/) + HM3D) | `LhprVlnEpisode` | Discrete multi-stage (`discrete_action_tool`) | Habitat-Sim discrete actions; `stop` submits current stage and advances |
| SuperNav (Habitat-GS) | `SuperNavEpisode` | Discrete whole-episode (`discrete_action_tool`) | Habitat-GS discrete actions; `stop` terminates episode for trajectory scoring |

Install and configure the selected benchmark and its datasets/assets separately
according to each upstream project's license, then pass the environment object
created by that benchmark to the matching adapter (or serve it across a process
boundary with `SimulationRpcServer`).

Look up registered metadata programmatically with `BENCHMARK_ADAPTERS` or
`get_benchmark_adapter(name)`.

## Install

For a channel-hosted simulator launched with the root `run.sh`, install all
public packages from the repository root:

```bash
./install.sh
```

For a library-only integration in an existing Python environment, install the
Harness and simulation package directly:

```bash
python -m pip install './harness[anthropic]'
python -m pip install ./simulation
```

Replace `anthropic` with the model extra used by the deployment, or use
`harness[all]`.

The distribution name is `thea-simulation`; Python code imports
`thea_simulation`.

## Connect an Episode

Every adapter implements `SimulationEpisode`:

```python
episode.reset(seed=seed)
raw_observation = episode.observe()
transition = episode.step(action)
finished = transition.task_success
episode.close()
```

This boundary deliberately separates a benchmark episode from Thea Tools:

- **Continuous benchmarks** (LIBERO, RoboTwin 2.0, RoboCasa, BEHAVIOR-1K)
  expose continuous robot control vectors. Use `action_chunk_tool` to connect
  each model-visible primitive tool to a policy or controller that yields an
  action chunk.
- **Discrete benchmarks** (LHPR-VLN, SuperNav) expose a validated discrete
  action space (`move_forward`, `turn_left`, `turn_right`, `stop`). Use
  `discrete_action_tool` together with `DiscreteStepEvaluator()` (default
  `evaluate_terminal_success=False`), which confirms only single-step simulator
  acceptance and never leaks hidden goal-arrival verdicts into model-visible
  Tool Results; the outer benchmark runner reads final task success from
  `episode.last_transition.task_success` or `runtime.capture(run_id)`.

`SimulationRuntime` bridges either control paradigm into the Harness. It:

1. projects the latest benchmark observation into `harness.Observation`;
2. registers simulator-backed tools in `ToolRegistry`;
3. retains each tool run's post-execution evidence under its `run_id`;
4. exposes that evidence to `SimulationTaskEvaluator`.

Evaluation-as-Exit-Codes pairing depends on tool granularity:

- For continuous resumable policy tools (`action_chunk_tool`), list the tool in
  both `evaluation.required_tools` and `evaluation.segment_tools`, and use
  `SimulationTaskEvaluator()` (`process` while active, `success` on benchmark
  task success, `failure` on terminal non-success).
- For discrete single-step tools (`discrete_action_tool`), list the tool in
  `evaluation.required_tools` only with a step-scoped `post_condition` and use
  `DiscreteStepEvaluator()` so control returns to the model after each step
  without leaking whole-task verdicts into model context. Read benchmark
  completion out of band from `episode.last_transition` or
  `runtime.capture(run_id)`.

## LIBERO

LIBERO can be created through its task-suite API:

```python
from thea_simulation import (
    LiberoEpisode,
    SimulationRuntime,
    project_libero_observation,
)

episode = LiberoEpisode.from_suite(
    "libero_10",
    task_id=0,
    initial_state_id=0,
    seed=0,
    env_kwargs={
        "camera_heights": 128,
        "camera_widths": 128,
    },
)

runtime = SimulationRuntime(
    episode,
    observation_projector=project_libero_observation,
    tools=(),
)
```

`LiberoEpisode` preserves LIBERO's fixed initial states and sparse task-success
signal. `project_libero_observation` exposes every HxWx3 field whose name ends
in `_image` as named `VisualEvidence`.

## RoboTwin 2.0

RoboTwin task construction depends on task YAML, embodiment assets, and domain
randomization settings. Keep that setup in one callback:

```python
from thea_simulation import RoboTwinEpisode, project_robotwin_observation


def setup(task_env, seed):
    task_env.setup_demo(
        now_ep_num=0,
        seed=seed,
        is_test=True,
        **task_config,
    )
    return task_env.get_obs()


episode = RoboTwinEpisode(
    task_env,
    task_id="pick_dual_bottles:demo_clean:0",
    instruction="Pick up both bottles.",
    setup=setup,
    action_type="qpos",
)

observation = project_robotwin_observation(episode.observe(), turn=1)
```

The adapter also accepts RoboTwin `ee` and `delta_ee` action modes.

## RoboCasa / RoboCasa365

`RoboCasaEpisode` wraps a user-created RoboCasa / robosuite mobile-manipulator
environment. It validates finite action vectors, supports single-shot episodes
(`allow_reset_after_init=False`), and optionally attaches a four-direction
mobile-base clearance provider and deterministic pre-step clearance guard:

```python
from thea_simulation import (
    RoboCasaEpisode,
    SimulationRuntime,
    project_robocasa_observation,
)

episode = RoboCasaEpisode(
    robocasa_env,
    task_id="PnPCounterToCab:seed0",
    action_dim=12,
    allow_reset_after_init=False,
    clearance_provider=sample_base_clearance,
    base_action_indices=(7, 8, 9),
    min_base_clearance_m=0.05,
)

runtime = SimulationRuntime(
    episode,
    observation_projector=project_robocasa_observation,
    tools=(manipulate_tool,),
)
```

`project_robocasa_observation` projects every `*_image` camera view (flipped
upright by default for MuJoCo/OpenGL origin-bottom arrays) and forwards
`base_clearance` into `Observation.base_clearance`.

## BEHAVIOR-1K / OmniGibson

`Behavior1KEpisode` wraps an initialized OmniGibson environment or evaluator.
It handles Gymnasium `(obs, info)` resets, deterministic finite action-bound
checking (`action_bounds=(low, high)`), and OmniGibson's nested
`info["done"]["success"]` predicate:

```python
from thea_simulation import (
    Behavior1KEpisode,
    project_behavior1k_observation,
)

episode = Behavior1KEpisode(
    og_env,
    task_id="bringing_water:301",
    instruction="Bring a bottle of water to the table.",
    action_bounds=(low_bounds, high_bounds),
    max_steps=1800,
)
```

`project_behavior1k_observation` extracts both nested
`obs[robot_name][sensor_name]["rgb"]` tensors (automatically stripping alpha
channels from HxWx4 RGBA frames) and flat `*_image` / `*_rgb` camera keys.

## LHPR-VLN (Habitat-Sim + HM3D)

`LhprVlnEpisode` preserves LHPR-VLN's multi-stage `stop` semantics: calling
`"stop"` evaluates and submits the current stage privately via
`stage_evaluator(env, stage_index)` and advances to the next stage until all
stages are submitted or `action_limit` is exhausted:

```python
from thea_simulation import (
    LHPR_VLN_ACTIONS,
    LhprVlnEpisode,
    SimulationRuntime,
    discrete_action_tool,
    project_lhpr_vln_observation,
)

episode = LhprVlnEpisode(
    habitat_sim_env,
    task_id="lhpr-unseen-001",
    instruction="Go to the kitchen counter, then find the armchair.",
    stage_count=2,
    action_limit=500,
    stage_evaluator=check_stage_success,
)

nav_step = discrete_action_tool(
    name="nav_step",
    description="Execute one discrete navigation action (move_forward, turn_left, turn_right, stop).",
    allowed_actions=LHPR_VLN_ACTIONS,
    post_condition="The discrete navigation step was accepted by the simulator.",
    public_info_keys=("stage_index", "stage_count", "actions", "action_limit"),
)

runtime = SimulationRuntime(
    episode,
    observation_projector=project_lhpr_vln_observation,
    tools=(nav_step,),
)
```

`project_lhpr_vln_observation` orders onboard views as `left`, `front`,
`right` when present and omits coordinates, geodesic distance, and stage
verdicts.

## SuperNav (Habitat-GS)

`SuperNavEpisode` preserves SuperNav's whole-episode `stop` semantics: calling
`"stop"` ends the entire episode immediately, then runs `episode_evaluator`
over the privately recorded trajectory:

```python
from thea_simulation import (
    SUPERNAV_ACTIONS,
    SuperNavEpisode,
    SimulationRuntime,
    discrete_action_tool,
    project_supernav_observation,
)

episode = SuperNavEpisode(
    habitat_gs_env,
    task_id="multi_objectnav:001",
    instruction="Visit the kitchen counter, then the bathroom sink.",
    target_count=2,
    action_limit=500,
    position_getter=read_agent_position,
    episode_evaluator=score_ordered_trajectory,
)

nav_step = discrete_action_tool(
    name="nav_step",
    description="Execute one discrete navigation action; stop ends the whole episode.",
    allowed_actions=SUPERNAV_ACTIONS,
    post_condition="The discrete navigation step was accepted by the simulator.",
    public_info_keys=("target_count", "actions", "action_limit"),
)

runtime = SimulationRuntime(
    episode,
    observation_projector=project_supernav_observation,
    tools=(nav_step,),
)
```

`project_supernav_observation` preserves canonical `front`, `right`, `back`,
`left` surround ordering when present.

## Process Isolation (Out-of-Process JSON-RPC)

Simulators such as OmniGibson/Isaac Sim, Habitat-Sim, Habitat-GS, and
MuJoCo/RoboCasa often require dedicated Python/CUDA environments or remote GPU
containers separate from the Harness process. `SimulationRpcServer` and
`RemoteSimulationEpisode` provide a stdlib-only, loopback-enforced JSON-RPC
boundary (without `pickle`).

**Scope and security model:**
- `SimulationRpcServer` transfers **projected `observation` frames and optional
  `BaseClearance`** (not raw NumPy/Torch state tensors), while `step` responses
  separately forward JSON-safe `transition.info` metadata. Keep private
  coordinates, maps, and benchmark scores out of `transition.info` (as
  `LhprVlnEpisode` and `SuperNavEpisode` do). Policies that consume raw
  simulator observation arrays should run inside the simulator process; visual
  or discrete Harness agents connect over `RemoteSimulationEpisode` +
  `project_remote_observation`.
- Non-loopback bind hosts (including hostnames that resolve to non-loopback
  IPs) are rejected unless `allow_non_loopback=True` is explicitly passed. The
  server is designed for a single trusted Harness client on loopback (or over
  an SSH local port forward `ssh -L ...`). On shared multi-user hosts, set
  `auth_token` on both `SimulationRpcServer` and `RemoteSimulationEpisode` to
  require Bearer-token authentication. If a mutating RPC call times out while
  already in-flight, the server returns `InFlightTimeoutError` and fails closed
  on subsequent `step`/`observe` calls until an allowed `reset` or `close`.

```python
# Inside the simulator environment / GPU container (main thread owns EGL/Isaac/Habitat):
from thea_simulation import (
    SimulationRpcServer,
    project_supernav_observation,
)

server = SimulationRpcServer(
    episode,
    observation_projector=project_supernav_observation,
    host="127.0.0.1",
    port=18148,
    allow_reset=False,
)
print("Serving episode on", server.bind())
server.serve_forever()
```

```python
# Inside the Harness environment (optionally via SSH loopback port forwarding):
from thea_simulation import (
    RemoteSimulationEpisode,
    SimulationRuntime,
    project_remote_observation,
)

remote_episode = RemoteSimulationEpisode("http://127.0.0.1:18148/rpc")
runtime = SimulationRuntime(
    remote_episode,
    observation_projector=project_remote_observation,
    tools=(nav_step,),
)
```

Keep `SimulationRpcServer` bound to `127.0.0.1` and use SSH local port
forwarding (`ssh -L ...`) when the simulator runs on a remote GPU host.

## Register a Primitive Tool

```python
from harness import Observation, ToolRegistry
from thea_simulation import (
    SimulationRuntime,
    SimulationTaskEvaluator,
    action_chunk_tool,
)


def pick_policy(active_episode, arguments):
    target = arguments["target"]
    observation = active_episode.observe()
    yield from primitive_policy.pick(target, observation)


pick_object = action_chunk_tool(
    name="pick_object",
    description="Pick one target identified by the current task.",
    input_schema={
        "type": "object",
        "properties": {"target": {"type": "string"}},
        "required": ["target"],
        "additionalProperties": False,
    },
    post_condition="The benchmark task success condition is satisfied.",
    policy=pick_policy,
)

runtime = SimulationRuntime(
    episode,
    observation_projector=project_robocasa_observation,
    tools=(pick_object,),
)
runtime.reset(seed=0)

registry = ToolRegistry()
runtime.register_tools(registry)
```

Supply `runtime.observation_provider`, `runtime` as the
`post_execution_observation_provider`, and `SimulationTaskEvaluator()` to
`Harness`. Add `runtime` to `owned_resources` so the simulator closes with the
Harness.

## Compose and Run

The deployment factory combines the runtime with a model and the Harness. Any
Tool whose policy can return a nonterminal `process` verdict must be listed in
both `evaluation.required_tools` and `evaluation.segment_tools`:

```python
from harness import Harness, ToolRegistry
from thea_simulation import SimulationTaskEvaluator


def create_harness(config, session_context):
    del session_context
    episode = build_episode()
    runtime = build_runtime(episode)
    runtime.reset(seed=0)

    registry = ToolRegistry()
    runtime.register_tools(registry)

    return Harness(
        config,
        model=build_model(config),
        registry=registry,
        observation_provider=runtime.observation_provider,
        evaluator=SimulationTaskEvaluator(),
        post_execution_observation_provider=runtime,
        owned_resources=(runtime,),
    )
```

For a simulator application without Lark, construct the same `Harness` in the
application process and call `run_stream()` directly; `SimulationRuntime`,
the episode adapters, and the JSON-RPC transport do not depend on the channel.

## Verify the Adapters

The package test suite uses protocol substitutes rather than importing any
upstream simulator. These substitutes run through the real `SimulationRuntime`,
`ToolRegistry`, Agentic Loop, action-segment continuation, loopback JSON-RPC
transport, and hidden evaluator:

```bash
python -m pip install -e './simulation[test]'
python -m pytest -q simulation/tests
```

This verifies Thea's adapter contracts, safety guards, transport boundaries,
and control flow without installing MuJoCo, SAPIEN, Isaac Sim, OmniGibson,
Habitat-Sim, Habitat-GS, or benchmark assets. After installing a benchmark,
run one reset-observe-step-close episode against your selected upstream
revision.

See the repository
[contribution guide](https://github.com/EIT-HAI/Thea/blob/main/CONTRIBUTING.md)
for development requirements. The package uses Apache License 2.0; see
[LICENSE](https://github.com/EIT-HAI/Thea/blob/main/simulation/LICENSE) and
[NOTICE](https://github.com/EIT-HAI/Thea/blob/main/simulation/NOTICE).
