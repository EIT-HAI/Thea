from __future__ import annotations

import math
from typing import Any

import pytest
from harness import (
    BaseClearance,
    Context,
    EvaluationRequest,
    Harness,
    ModelResponse,
    ObservationSink,
    ToolCall,
    ToolRegistry,
)

from thea_simulation import (
    BENCHMARK_ADAPTERS,
    LHPR_VLN_ACTIONS,
    SUPERNAV_ACTIONS,
    Behavior1KEpisode,
    DiscreteStepEvaluator,
    LhprVlnEpisode,
    RoboCasaEpisode,
    SimulationRuntime,
    SimulationTaskEvaluator,
    SuperNavEpisode,
    action_chunk_tool,
    discrete_action_tool,
    get_benchmark_adapter,
    project_behavior1k_observation,
    project_lhpr_vln_observation,
    project_robocasa_observation,
    project_supernav_observation,
)


class _FakeImage:
    def __init__(self, payload: bytes, channels: int = 3) -> None:
        self.payload = payload
        self.shape = (2, 3, channels)


def _encode(image: Any) -> bytes:
    return image.payload


def test_benchmark_registry_lists_all_six_adapters() -> None:
    assert set(BENCHMARK_ADAPTERS) == {
        "libero",
        "robotwin",
        "robocasa",
        "behavior1k",
        "lhpr_vln",
        "supernav",
    }
    assert get_benchmark_adapter("lhpr-vln").episode_cls is LhprVlnEpisode
    assert get_benchmark_adapter("supernav").control_mode == "discrete"
    assert get_benchmark_adapter("robocasa").control_mode == "continuous"
    with pytest.raises(ValueError, match="Unknown simulation benchmark"):
        get_benchmark_adapter("nonexistent")


# ---------------------------------------------------------------------------
# RoboCasa / RoboCasa365
# ---------------------------------------------------------------------------


class _FakeRoboCasaEnv:
    def __init__(self) -> None:
        self.steps = 0
        self.closed = False
        self.seed_value: int | None = None

    def seed(self, seed: int) -> None:
        self.seed_value = seed

    def get_ep_meta(self) -> dict[str, Any]:
        return {"lang": "Pick the mug from the counter and place it in the sink."}

    def reset(self) -> dict[str, Any]:
        self.steps = 0
        return self._obs()

    def step(self, action: list[float]):
        assert len(action) == 12
        self.steps += 1
        done = self.steps >= 2
        return self._obs(), float(done), done, {"step": self.steps}

    def _check_success(self) -> bool:
        return self.steps >= 2

    def close(self) -> None:
        self.closed = True

    def _obs(self) -> dict[str, Any]:
        return {
            "robot0_agentview_left_image": _FakeImage(b"left-png"),
            "robot0_eye_in_hand_image": _FakeImage(b"wrist-png"),
            "robot0_eef_pos": [0.0, 0.0, 1.0],
        }


def test_robocasa_adapter_projects_clearance_and_enforces_guard() -> None:
    env = _FakeRoboCasaEnv()
    clearance_state = {
        "forward_m": 0.04,
        "backward_m": 1.2,
        "left_m": 0.8,
        "right_m": 0.9,
    }
    episode = RoboCasaEpisode(
        env,
        task_id="PnPCounterToSink:0",
        action_dim=12,
        allow_reset_after_init=False,
        clearance_provider=lambda _env: clearance_state,
        base_action_indices=(7, 8, 9),
        min_base_clearance_m=0.05,
    )
    obs = episode.reset(seed=5)
    assert env.seed_value == 5
    assert (
        episode.instruction == "Pick the mug from the counter and place it in the sink."
    )
    assert isinstance(obs["base_clearance"], BaseClearance)

    projected = project_robocasa_observation(obs, turn=1, image_encoder=_encode)
    assert [v.name for v in projected.visuals] == [
        "robot0_agentview_left",
        "robot0_eye_in_hand",
    ]
    assert projected.base_clearance == BaseClearance(0.04, 1.2, 0.8, 0.9)
    assert projected.provenance == "robocasa"

    with pytest.raises(RuntimeError, match="reset is disabled"):
        episode.reset()

    with pytest.raises(RuntimeError, match="base_motion_blocked"):
        episode.step([0.0] * 7 + [0.2, 0.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="length 12"):
        episode.step([0.0] * 7)

    # Zero base motion is permitted even when forward clearance is tight.
    t1 = episode.step([0.0] * 12)
    assert not t1.task_success
    t2 = episode.step([0.0] * 12)
    assert t2.task_success
    assert t2.terminated

    episode.close()
    assert env.closed


def test_robocasa_adapter_handles_integer_seed_attribute() -> None:
    class _IntSeedRoboCasaEnv(_FakeRoboCasaEnv):
        def __init__(self) -> None:
            super().__init__()
            self.seed = 0  # RoboCasa365 exposes seed as an int attribute.

    env = _IntSeedRoboCasaEnv()
    episode = RoboCasaEpisode(env, task_id="PickPlaceCounterToCabinet:0")
    obs = episode.reset(seed=0)
    assert "robot0_agentview_left_image" in obs
    episode.close()


def test_robocasa_rejects_nonfinite_clearance_and_steps_after_truncation() -> None:
    env = _FakeRoboCasaEnv()
    with pytest.raises(ValueError, match="finite non-negative"):
        RoboCasaEpisode(
            env,
            task_id="rc:nan",
            clearance_provider=lambda _e: BaseClearance(0.5, 0.5, 0.5, 0.5),
            base_action_indices=(7, 8, 9),
            min_base_clearance_m=math.nan,
        )

    episode = RoboCasaEpisode(env, task_id="rc:trunc", action_dim=12, max_steps=1)
    episode.reset()
    t1 = episode.step([0.0] * 12)
    assert t1.truncated
    with pytest.raises(RuntimeError, match="already ended"):
        episode.step([0.0] * 12)
    episode.close()


def test_gymnasium_seed_forwarding_for_robocasa_and_behavior1k() -> None:
    seen_seeds: list[int | None] = []

    class _GymSeedEnv:
        def reset(self, *, seed: int | None = None):
            seen_seeds.append(seed)
            return {
                "robot0_agentview_left_image": _FakeImage(b"png"),
                "rgb": _FakeImage(b"png"),
            }, {}

        def step(self, action: list[float]):
            del action
            return {"rgb": _FakeImage(b"png")}, 0.0, False, False, {}

        def close(self) -> None:
            pass

    rc = RoboCasaEpisode(_GymSeedEnv(), task_id="rc:seed")
    rc.reset(seed=42)
    b1k = Behavior1KEpisode(_GymSeedEnv(), task_id="b1k:seed", instruction="Test")
    b1k.reset(seed=99)
    assert seen_seeds == [42, 99]

    # Env supporting both legacy env.seed() and Gymnasium reset(seed=...) must receive reset(seed=...).
    dual_calls: list[tuple[str, int | None]] = []

    class _DualSeedEnv(_GymSeedEnv):
        def seed(self, value: int) -> None:
            dual_calls.append(("seed", value))

        def reset(self, *, seed: int | None = None):
            dual_calls.append(("reset", seed))
            return {"robot0_agentview_left_image": _FakeImage(b"png")}, {}

    rc_dual = RoboCasaEpisode(_DualSeedEnv(), task_id="rc:dual")
    rc_dual.reset(seed=7)
    assert dual_calls == [("reset", 7)]


def test_terminal_step_callback_error_still_locks_episode_over() -> None:
    class _FailingSuccessRoboCasa(_FakeRoboCasaEnv):
        def step(self, action: list[float]):
            del action
            return self._obs(), 0.0, True, {}

        def _check_success(self) -> bool:
            raise RuntimeError("predicate exploded")

    rc = RoboCasaEpisode(_FailingSuccessRoboCasa(), task_id="rc:boom", action_dim=12)
    rc.reset()
    with pytest.raises(RuntimeError, match="predicate exploded"):
        rc.step([0.0] * 12)
    with pytest.raises(RuntimeError, match="already ended"):
        rc.step([0.0] * 12)

    class _FailingSuccessB1K(_FakeBehavior1KEnv):
        def step(self, action: list[float]):
            del action
            return self._obs(), 0.0, True, False, {}

    b1k = Behavior1KEpisode(
        _FailingSuccessB1K(),
        task_id="b1k:boom",
        instruction="Boom",
        success_checker=lambda _e, _i: (_ for _ in ()).throw(
            RuntimeError("b1k predicate exploded")
        ),
    )
    b1k.reset()
    with pytest.raises(RuntimeError, match="b1k predicate exploded"):
        b1k.step([0.0, 0.0, 0.0])
    with pytest.raises(RuntimeError, match="already ended"):
        b1k.step([0.0, 0.0, 0.0])


def test_simulation_task_evaluator_rejects_empty_action_chunk_even_after_success() -> (
    None
):
    env = _FakeBehavior1KEnv()
    episode = Behavior1KEpisode(env, task_id="b1k:empty", instruction="Empty chunk.")
    empty_tool = action_chunk_tool(
        name="empty_policy",
        description="Yields no actions.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        post_condition="Task succeeds.",
        policy=lambda _ep, _args: (),
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_behavior1k_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(empty_tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)
    res = registry.call_tool("empty_policy", {})
    assert not res["success"]
    verdict = SimulationTaskEvaluator().evaluate(
        EvaluationRequest(
            post_condition="Task succeeds.",
            post_execution_observation=runtime.capture(res["run_id"]),
        )
    )
    assert verdict.status == "failure"
    runtime.close()


def test_tools_return_structured_failures_and_reject_bool_int_params() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        RoboCasaEpisode(_FakeRoboCasaEnv(), task_id="rc:bool", max_steps=True)

    env = _FakeSuperNavEnv()
    episode = SuperNavEpisode(env, task_id="sn:post-stop", instruction="Stop once.")
    nav_tool = discrete_action_tool(
        name="nav_step",
        description="Step",
        allowed_actions=SUPERNAV_ACTIONS,
        post_condition="Step accepted.",
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(nav_tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)

    first = registry.call_tool("nav_step", {"action": "stop"})
    assert first["success"] and first["episode_over"]

    # Calling nav_step after episode_over must return a structured failure with run_id.
    second = registry.call_tool("nav_step", {"action": "move_forward"})
    assert not second["success"]
    assert second["kind"] == "simulation_step_error"
    assert "already ended" in second["reason"]
    verdict = DiscreteStepEvaluator().evaluate(
        EvaluationRequest(
            post_condition="Step accepted.",
            post_execution_observation=runtime.capture(second["run_id"]),
        )
    )
    assert verdict.status == "failure"
    runtime.close()


# ---------------------------------------------------------------------------
# BEHAVIOR-1K / OmniGibson
# ---------------------------------------------------------------------------


class _FakeBehavior1KEnv:
    def __init__(self) -> None:
        self.steps = 0
        self.closed = False

    def reset(self):
        self.steps = 0
        return self._obs(), {"reset": True}

    def get_obs(self):
        return self._obs(), {"live": True}

    def step(self, action: list[float]):
        assert len(action) == 3
        self.steps += 1
        success = self.steps >= 2
        return (
            self._obs(),
            float(success),
            success,
            False,
            {"done": {"success": success}},
        )

    def close(self) -> None:
        self.closed = True

    def _obs(self) -> dict[str, Any]:
        return {
            "robot0": {
                "eyes:Camera:0": {
                    "rgb": _FakeImage(b"head-rgba", channels=4),
                    "depth": object(),
                },
                "wrist:Camera:0": {
                    "rgb": _FakeImage(b"wrist-rgba", channels=4),
                },
            }
        }


def test_behavior1k_adapter_validates_bounds_and_projects_nested_rgba() -> None:
    env = _FakeBehavior1KEnv()
    closed_hooks: list[Any] = []
    episode = Behavior1KEpisode(
        env,
        task_id="bringing_water:301",
        instruction="Bring a bottle of water to the table.",
        action_bounds=([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
        on_close=closed_hooks.append,
    )
    obs = episode.reset()
    projected = project_behavior1k_observation(obs, turn=2, image_encoder=_encode)
    assert [v.name for v in projected.visuals] == [
        "robot0/eyes:Camera:0",
        "robot0/wrist:Camera:0",
    ]
    assert projected.provenance == "behavior1k"

    with pytest.raises(ValueError, match="outside bounds"):
        episode.step([1.5, 0.0, 0.0])

    with pytest.raises(ValueError, match="finite numbers"):
        episode.step([math.nan, 0.0, 0.0])

    t1 = episode.step([0.1, 0.0, -0.1])
    assert not t1.task_success
    t2 = episode.step([0.1, 0.0, -0.1])
    assert t2.task_success
    assert t2.terminated

    episode.close()
    assert env.closed
    assert closed_hooks == [env]


def test_behavior1k_blocks_step_after_truncation() -> None:
    env = _FakeBehavior1KEnv()
    episode = Behavior1KEpisode(
        env,
        task_id="b1k:trunc",
        instruction="Test truncation.",
        max_steps=1,
    )
    episode.reset()
    t1 = episode.step([0.0, 0.0, 0.0])
    assert t1.truncated
    with pytest.raises(RuntimeError, match="already ended"):
        episode.step([0.0, 0.0, 0.0])
    episode.close()


# ---------------------------------------------------------------------------
# LHPR-VLN / Habitat-Sim + HM3D
# ---------------------------------------------------------------------------


class _FakeLhprEnv:
    def __init__(self) -> None:
        self.moves: list[str] = []
        self.closed = False

    def get_sensor_observations(self) -> dict[str, Any]:
        return {
            "right": _FakeImage(b"right-png", channels=4),
            "left": _FakeImage(b"left-png", channels=4),
            "front": _FakeImage(b"front-png", channels=4),
            "depth": object(),
        }

    def step(self, action: str) -> dict[str, Any]:
        self.moves.append(action)
        return self.get_sensor_observations()

    def close(self) -> None:
        self.closed = True


def test_lhpr_vln_multi_stage_stop_hides_success_from_model_and_drives_harness() -> (
    None
):
    env = _FakeLhprEnv()
    stage_checks: list[int] = []

    def eval_stage(active_env: _FakeLhprEnv, stage_idx: int) -> bool:
        stage_checks.append(stage_idx)
        return len(active_env.moves) >= 1

    episode = LhprVlnEpisode(
        env,
        task_id="lhpr:00803:0",
        instruction="Visit the sofa, then visit the kitchen table.",
        stage_count=2,
        action_limit=10,
        stage_evaluator=eval_stage,
    )
    obs = episode.reset()
    projected = project_lhpr_vln_observation(obs, turn=1, image_encoder=_encode)
    assert [v.name for v in projected.visuals] == ["left", "front", "right"]
    assert "Stage 0/2." in projected.summary

    nav_tool = discrete_action_tool(
        name="nav_step",
        description="Execute one discrete navigation action.",
        allowed_actions=LHPR_VLN_ACTIONS,
        post_condition="All navigation stages succeed.",
        public_info_keys=("stage_index", "stage_count", "actions", "action_limit"),
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_lhpr_vln_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(nav_tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)

    r1 = registry.call_tool("nav_step", {"action": "move_forward"})
    assert r1["success"]
    assert "task_success" not in r1
    assert r1["stage_index"] == 0
    assert not r1["episode_over"]

    # First stop advances stage 0 -> 1 without ending the episode.
    r2 = registry.call_tool("nav_step", {"action": "stop"})
    assert r2["success"]
    assert "task_success" not in r2
    assert r2["stage_index"] == 1
    assert not r2["episode_over"]

    v2 = SimulationTaskEvaluator().evaluate(
        EvaluationRequest(
            post_condition=registry.post_condition("nav_step") or "",
            post_execution_observation=runtime.capture(r2["run_id"]),
        )
    )
    assert v2.status == "process"

    # Second stop submits final stage and ends the episode with hidden success.
    r3 = registry.call_tool("nav_step", {"action": "stop"})
    assert r3["episode_over"]
    assert "task_success" not in r3
    assert stage_checks == [0, 1]

    v3 = SimulationTaskEvaluator().evaluate(
        EvaluationRequest(
            post_condition=registry.post_condition("nav_step") or "",
            post_execution_observation=runtime.capture(r3["run_id"]),
        )
    )
    assert v3.status == "success"

    runtime.close()
    assert env.closed


def test_navigation_projectors_filter_non_onboard_images_and_reject_reserved_keys() -> (
    None
):
    lhpr_obs = project_lhpr_vln_observation(
        {
            "left": _FakeImage(b"l"),
            "front": _FakeImage(b"f"),
            "right": _FakeImage(b"r"),
            "semantic_map_image": _FakeImage(b"leak"),
            "images": {"goal_reference": _FakeImage(b"leak2")},
        },
        turn=1,
        image_encoder=_encode,
    )
    assert [v.name for v in lhpr_obs.visuals] == ["left", "front", "right"]

    supernav_obs = project_supernav_observation(
        {
            "front": _FakeImage(b"f"),
            "right": _FakeImage(b"r"),
            "back": _FakeImage(b"b"),
            "left": _FakeImage(b"l"),
            "topdown_map_image": _FakeImage(b"leak"),
            "images": {"semantic_gt": _FakeImage(b"leak2")},
        },
        turn=1,
        image_encoder=_encode,
    )
    assert [v.name for v in supernav_obs.visuals] == ["front", "right", "back", "left"]

    for forbidden in (
        "task_success",
        "evaluator_verdict",
        "executed_arguments",
        "visual_outputs",
    ):
        with pytest.raises(ValueError, match="reserved Tool Result keys"):
            discrete_action_tool(
                name="nav_step",
                description="Step",
                allowed_actions=LHPR_VLN_ACTIONS,
                post_condition="Step accepted.",
                public_info_keys=(forbidden,),
            )


# ---------------------------------------------------------------------------
# SuperNav / Habitat-GS
# ---------------------------------------------------------------------------


class _FakeSuperNavEnv:
    def __init__(self) -> None:
        self.x = 0.0
        self.closed = False

    def get_sensor_observations(self) -> dict[str, Any]:
        return {
            "left": _FakeImage(b"left-png"),
            "back": _FakeImage(b"back-png"),
            "right": _FakeImage(b"right-png"),
            "front": _FakeImage(b"front-png"),
        }

    def step(self, action: str) -> dict[str, Any]:
        if action == "move_forward":
            self.x += 0.25
        return self.get_sensor_observations()

    def close(self) -> None:
        self.closed = True


def test_supernav_stop_terminates_whole_episode_and_runs_agentic_loop() -> None:
    env = _FakeSuperNavEnv()
    recorded_trajectories: list[tuple[tuple[float, ...], ...]] = []

    def evaluate_trajectory(_env: _FakeSuperNavEnv, trajectory):
        recorded_trajectories.append(trajectory)
        reached = any(pos[0] >= 0.25 for pos in trajectory)
        return {"success": reached, "points": len(trajectory)}

    episode = SuperNavEpisode(
        env,
        task_id="multi_objectnav_17_000107",
        instruction="Visit the kitchen counter, then stop.",
        target_count=2,
        action_limit=500,
        position_getter=lambda active: (active.x, 0.0, 0.0),
        episode_evaluator=evaluate_trajectory,
    )
    nav_tool = discrete_action_tool(
        name="nav_step",
        description="Execute one discrete SuperNav action; stop ends the episode.",
        allowed_actions=SUPERNAV_ACTIONS,
        post_condition="The ordered navigation trajectory succeeds.",
        public_info_keys=("target_count", "actions", "action_limit"),
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(nav_tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)

    context = Context()
    event = runtime.observation_provider(ObservationSink(context), 1)
    assert [v["view"] for v in event["visual_outputs"]] == [
        "front",
        "right",
        "back",
        "left",
    ]

    seen_model_messages: list[list[dict[str, Any]]] = []

    class _NavModel:
        def __init__(self) -> None:
            self.turn = 0

        def call(self, ctx, tools=None):
            del tools
            seen_model_messages.append(list(ctx.messages_for_model()))
            self.turn += 1
            if self.turn == 1:
                return ModelResponse(
                    text="Move forward toward the first target.",
                    tool_calls=[
                        ToolCall(
                            id="nav-1",
                            name="nav_step",
                            arguments={"action": "move_forward"},
                        )
                    ],
                    stop_reason="tool_use",
                )
            if self.turn == 2:
                return ModelResponse(
                    text="Target visited; stopping the episode.",
                    tool_calls=[
                        ToolCall(
                            id="nav-2",
                            name="nav_step",
                            arguments={"action": "stop"},
                        )
                    ],
                    stop_reason="tool_use",
                )
            return ModelResponse(text="Navigation complete.", stop_reason="stop")

    harness = Harness(
        {
            "servers": [],
            "context": {"compaction": {"enabled": False}},
            "evaluation": {
                "required_tools": ["nav_step"],
            },
        },
        model=_NavModel(),
        registry=registry,
        observation_provider=runtime.observation_provider,
        evaluator=DiscreteStepEvaluator(),
        post_execution_observation_provider=runtime,
        owned_resources=(runtime,),
    )
    try:
        events = list(harness.run_stream(episode.instruction))
    finally:
        harness.close()

    verdicts = [
        e["result"]["evaluation"]["status"]
        for e in events
        if e.get("type") == "tool_result" and e.get("name") == "evaluate_run"
    ]
    assert verdicts == ["success", "success"]
    assert events[-1]["type"] == "done"
    assert episode.last_transition is not None
    assert episode.last_transition.task_success
    assert "evaluation" not in episode.last_transition.info
    assert episode.last_evaluation == {"success": True, "points": 3}
    # Verify hidden benchmark verdict did not leak into the model's final context.
    final_context_text = str(seen_model_messages[-1])
    assert "task_success" not in final_context_text
    assert "reports task success" not in final_context_text
    assert len(recorded_trajectories) == 1
    assert recorded_trajectories[0] == (
        (0.0, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (0.25, 0.0, 0.0),
    )
    assert env.closed


def test_discrete_step_evaluator_hides_terminal_failure_by_default_and_allows_opt_in() -> (
    None
):
    env = _FakeSuperNavEnv()
    episode = SuperNavEpisode(
        env,
        task_id="multi_objectnav_fail",
        instruction="Visit target before stopping.",
        target_count=1,
        action_limit=10,
        position_getter=lambda active: (active.x, 0.0, 0.0),
        episode_evaluator=lambda _env, traj: any(pos[0] >= 0.5 for pos in traj),
    )
    nav_tool = discrete_action_tool(
        name="nav_step",
        description="Execute one discrete SuperNav action.",
        allowed_actions=SUPERNAV_ACTIONS,
        post_condition="The discrete navigation step was accepted by the simulator.",
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(nav_tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)
    res = registry.call_tool("nav_step", {"action": "stop"})
    assert res["episode_over"]
    evidence = runtime.capture(res["run_id"])
    assert not evidence.task_success
    # Default DiscreteStepEvaluator confirms step acceptance without leaking score.
    step_verdict = DiscreteStepEvaluator().evaluate(
        EvaluationRequest(
            post_condition=registry.post_condition("nav_step") or "",
            post_execution_observation=evidence,
        )
    )
    assert step_verdict.status == "success"
    # Opt-in terminal benchmark check emits failure when task failed.
    terminal_verdict = DiscreteStepEvaluator(evaluate_terminal_success=True).evaluate(
        EvaluationRequest(
            post_condition="Task succeeds.",
            post_execution_observation=evidence,
        )
    )
    assert terminal_verdict.status == "failure"
    runtime.close()


def test_action_chunk_tool_works_with_behavior1k_runtime() -> None:
    env = _FakeBehavior1KEnv()
    episode = Behavior1KEpisode(
        env,
        task_id="bringing_water:301",
        instruction="Bring water.",
        action_bounds=([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
    )
    tool = action_chunk_tool(
        name="execute_policy",
        description="Run policy chunk.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        post_condition="Task succeeds.",
        policy=lambda _ep, _args: ([0.1, 0.0, 0.0], [0.2, 0.0, 0.0]),
    )
    runtime = SimulationRuntime(
        episode,
        observation_projector=lambda raw, turn: project_behavior1k_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        tools=(tool,),
    )
    runtime.reset()
    registry = ToolRegistry()
    runtime.register_tools(registry)
    result = registry.call_tool("execute_policy", {})
    assert result["success"]
    assert result["task_success"]
    assert result["actions_executed"] == 2
    runtime.close()
    assert env.closed
