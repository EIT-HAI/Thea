from __future__ import annotations

from typing import Any

import pytest
from harness import (
    BaseClearance,
    Context,
    EvaluationRequest,
    ObservationSink,
    ToolRegistry,
)

from thea_simulation import (
    SUPERNAV_ACTIONS,
    RemoteSimulationEpisode,
    RoboCasaEpisode,
    SimulationRpcServer,
    SimulationRuntime,
    SimulationTaskEvaluator,
    SuperNavEpisode,
    discrete_action_tool,
    project_remote_observation,
    project_robocasa_observation,
    project_supernav_observation,
)


class _FakeImage:
    shape = (2, 3, 3)

    def __init__(self, payload: bytes) -> None:
        self.payload = payload


def _encode(image: Any) -> bytes:
    return image.payload


class _FakeRemoteSuperNavEnv:
    def __init__(self) -> None:
        self.steps = 0
        self.closed = False

    def get_sensor_observations(self) -> dict[str, Any]:
        return {
            "front": _FakeImage(b"front-bytes"),
            "right": _FakeImage(b"right-bytes"),
            "back": _FakeImage(b"back-bytes"),
            "left": _FakeImage(b"left-bytes"),
        }

    def step(self, action: str) -> dict[str, Any]:
        del action
        self.steps += 1
        return self.get_sensor_observations()

    def close(self) -> None:
        self.closed = True


def test_rpc_server_and_remote_episode_roundtrip_without_pickle() -> None:
    env = _FakeRemoteSuperNavEnv()
    local_episode = SuperNavEpisode(
        env,
        task_id="remote-supernav:0",
        instruction="Move forward once and stop.",
        target_count=1,
        action_limit=10,
        episode_evaluator=lambda active, _traj: active.steps >= 1,
    )

    with SimulationRpcServer(
        local_episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        allow_reset=True,
        allow_close=True,
    ) as server:
        remote = RemoteSimulationEpisode(server.url, close_remote=True)
        assert remote.benchmark == "supernav"
        assert remote.task_id == "remote-supernav:0"
        assert remote.instruction == "Move forward once and stop."

        nav_tool = discrete_action_tool(
            name="nav_step",
            description="Step remote simulator.",
            allowed_actions=SUPERNAV_ACTIONS,
            post_condition="Remote navigation succeeds.",
        )
        runtime = SimulationRuntime(
            remote,
            observation_projector=project_remote_observation,
            tools=(nav_tool,),
        )
        runtime.reset()

        context = Context()
        obs_event = runtime.observation_provider(ObservationSink(context), 1)
        assert obs_event["available"]
        assert obs_event["provenance"] == "supernav"
        assert [v["view"] for v in obs_event["visual_outputs"]] == [
            "front",
            "right",
            "back",
            "left",
        ]

        registry = ToolRegistry()
        runtime.register_tools(registry)
        r1 = registry.call_tool("nav_step", {"action": "move_forward"})
        assert r1["success"]
        assert not r1["episode_over"]
        assert "task_success" not in r1

        r2 = registry.call_tool("nav_step", {"action": "stop"})
        assert r2["success"]
        assert r2["episode_over"]
        assert "task_success" not in r2

        verdict = SimulationTaskEvaluator().evaluate(
            EvaluationRequest(
                post_condition=registry.post_condition("nav_step") or "",
                post_execution_observation=runtime.capture(r2["run_id"]),
            )
        )
        assert verdict.status == "success"

        runtime.close()
        assert env.closed


def test_rpc_server_enforces_reset_disable_and_transfers_base_clearance() -> None:
    class _FakeClearanceEnv:
        def reset(self) -> dict[str, Any]:
            return {"robot0_agentview_left_image": _FakeImage(b"cam-png")}

        def step(self, action: list[float]):
            del action
            return self.reset(), 0.0, False, {}

        def _check_success(self) -> bool:
            return False

        def close(self) -> None:
            pass

    episode = RoboCasaEpisode(
        _FakeClearanceEnv(),
        task_id="rc365:0",
        instruction="Inspect counter.",
        clearance_provider=lambda _env: BaseClearance(0.5, 1.0, 0.8, 0.7),
    )
    episode.reset()

    with SimulationRpcServer(
        episode,
        observation_projector=lambda raw, turn: project_robocasa_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        allow_reset=False,
    ) as server:
        remote = RemoteSimulationEpisode(server.url)
        raw_obs = remote.observe()
        projected = project_remote_observation(raw_obs, turn=1)
        assert projected.base_clearance == BaseClearance(0.5, 1.0, 0.8, 0.7)
        assert projected.provenance == "robocasa"

        with pytest.raises(RuntimeError, match="PermissionError"):
            remote.reset()

        remote.close()


def test_remote_episode_rejects_non_http_schemes() -> None:
    import math

    from thea_simulation.transport import _format_http_url

    assert _format_http_url("::1", 18148) == "http://[::1]:18148/rpc"
    assert _format_http_url("127.0.0.1", 18148) == "http://127.0.0.1:18148/rpc"

    with pytest.raises(ValueError, match="http:// or https://"):
        RemoteSimulationEpisode("file:///etc/passwd")
    with pytest.raises(ValueError, match="finite positive"):
        RemoteSimulationEpisode("http://127.0.0.1:1/rpc", timeout=math.nan)
    with pytest.raises(ValueError, match="finite positive"):
        RemoteSimulationEpisode("http://127.0.0.1:1/rpc", timeout=True)


def test_rpc_server_serve_forever_dispatches_on_owning_thread() -> None:
    import threading

    owning_thread = threading.get_ident()
    observed_threads: list[int] = []

    class _ThreadAffineEnv:
        def get_sensor_observations(self) -> dict[str, Any]:
            observed_threads.append(threading.get_ident())
            return {"front": _FakeImage(b"front-bytes")}

        def step(self, action: str) -> dict[str, Any]:
            del action
            observed_threads.append(threading.get_ident())
            return {"front": _FakeImage(b"front-bytes")}

        def close(self) -> None:
            observed_threads.append(threading.get_ident())

    episode = SuperNavEpisode(
        _ThreadAffineEnv(),
        task_id="thread-affine:0",
        instruction="Verify main-thread EGL affinity.",
    )
    episode.reset()
    observed_threads.clear()

    server = SimulationRpcServer(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        allow_reset=False,
        allow_close=True,
    )
    url = server.bind()

    client_errors: list[BaseException] = []

    def run_client() -> None:
        try:
            remote = RemoteSimulationEpisode(url, close_remote=True)
            remote.observe()
            remote.step("move_forward")
            remote.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            client_errors.append(exc)
        finally:
            server.stop()

    client_thread = threading.Thread(target=run_client, daemon=True)
    client_thread.start()
    server.serve_forever()
    client_thread.join(timeout=5.0)

    assert not client_errors
    assert observed_threads
    assert all(tid == owning_thread for tid in observed_threads)


def test_rpc_server_enforces_loopback_and_bearer_auth() -> None:
    env = _FakeRemoteSuperNavEnv()
    episode = SuperNavEpisode(env, task_id="auth:0", instruction="Check auth.")
    episode.reset()

    with pytest.raises(ValueError, match="non-loopback host"):
        SimulationRpcServer(
            episode,
            observation_projector=lambda raw, turn: project_supernav_observation(
                raw,
                turn,
                image_encoder=_encode,
            ),
            host="0.0.0.0",
        )

    with SimulationRpcServer(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        auth_token="secret-token",
    ) as server:
        with pytest.raises(RuntimeError, match="Unauthorized RPC request"):
            RemoteSimulationEpisode(server.url)

        remote = RemoteSimulationEpisode(server.url, auth_token="secret-token")
        assert remote.benchmark == "supernav"
        remote.close()


def test_rpc_server_cancels_timed_out_queued_write_and_restarts_cleanly() -> None:
    import threading

    block_first = threading.Event()
    first_entered = threading.Event()
    executed_actions: list[str] = []

    class _BlockingEnv:
        def get_sensor_observations(self) -> dict[str, Any]:
            return {"front": _FakeImage(b"front-bytes")}

        def step(self, action: str) -> dict[str, Any]:
            executed_actions.append(action)
            if action == "turn_left":
                first_entered.set()
                block_first.wait(timeout=2.0)
            return self.get_sensor_observations()

        def close(self) -> None:
            pass

    episode = SuperNavEpisode(
        _BlockingEnv(),
        task_id="timeout:0",
        instruction="Verify timed-out queued writes are cancelled.",
    )
    episode.reset()

    server = SimulationRpcServer(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        dispatch_timeout=0.15,
    )
    url = server.start()
    try:
        client1 = RemoteSimulationEpisode(url, timeout=2.0)
        client2 = RemoteSimulationEpisode(url, timeout=2.0)

        t1_err: list[BaseException] = []

        def _run_slow() -> None:
            try:
                client1.step("turn_left")
            except BaseException as exc:
                t1_err.append(exc)

        t1 = threading.Thread(target=_run_slow, daemon=True)
        t1.start()
        assert first_entered.wait(timeout=2.0)

        # Second request queues behind the blocked first step and times out with 504.
        with pytest.raises(RuntimeError, match="TimeoutError"):
            client2.step("move_forward")

        # Release the first step (which timed out in-flight!) and verify:
        # 1. the cancelled queued second step never ran;
        # 2. the first request received InFlightTimeoutError and tainted the episode.
        block_first.set()
        t1.join(timeout=2.0)
        assert executed_actions == ["turn_left"]
        assert len(t1_err) == 1
        assert "InFlightTimeoutError" in str(t1_err[0])

        # Subsequent step/observe must fail closed until reset() restores a clean state.
        with pytest.raises(RuntimeError, match="desynchronized"):
            client2.step("turn_right")
        client2.reset()
        client2.step("turn_right")
        assert executed_actions == ["turn_left", "turn_right"]
    finally:
        server.stop()

    # Restarting after stop() must create a fresh queue and serve cleanly.
    url2 = server.start()
    try:
        client3 = RemoteSimulationEpisode(url2, timeout=2.0)
        assert client3.benchmark == "supernav"
        client3.step("turn_right")
        assert executed_actions == ["turn_left", "turn_right", "turn_right"]
    finally:
        server.stop()


def test_rpc_server_timed_out_reset_cannot_self_clear_desynchronized() -> None:
    import threading

    block_reset = threading.Event()
    reset_entered = threading.Event()
    reset_finished = threading.Event()
    reset_calls = 0

    class _SlowResetEnv:
        def reset(self) -> dict[str, Any]:
            nonlocal reset_calls
            reset_calls += 1
            if reset_calls == 2:
                reset_entered.set()
                block_reset.wait(timeout=2.0)
                reset_finished.set()
            return {"front": _FakeImage(b"front-bytes")}

        def get_sensor_observations(self) -> dict[str, Any]:
            return {"front": _FakeImage(b"front-bytes")}

        def step(self, action: str) -> dict[str, Any]:
            del action
            return self.get_sensor_observations()

        def close(self) -> None:
            pass

    episode = SuperNavEpisode(
        _SlowResetEnv(),
        task_id="slow-reset:0",
        instruction="Verify timed-out reset cannot clear desynchronized flag.",
    )
    episode.reset()

    with SimulationRpcServer(
        episode,
        observation_projector=lambda raw, turn: project_supernav_observation(
            raw,
            turn,
            image_encoder=_encode,
        ),
        dispatch_timeout=0.15,
    ) as server:
        client = RemoteSimulationEpisode(server.url, timeout=2.0)
        with pytest.raises(RuntimeError, match="InFlightTimeoutError"):
            client.reset()
        assert reset_entered.is_set()
        block_reset.set()
        assert reset_finished.wait(timeout=2.0)
        # Even after the slow reset finishes in the background, server stays tainted.
        with pytest.raises(RuntimeError, match="desynchronized"):
            client.step("move_forward")
        # A subsequent non-timed-out reset cleanly restores synchronization.
        client.reset()
        client.step("move_forward")
