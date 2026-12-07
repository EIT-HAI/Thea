"""BEHAVIOR-1K / OmniGibson adapter for the benchmark-neutral simulation boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from harness.world.observation import Observation, VisualEvidence

from thea_simulation.adapters._common import (
    ImageEncoder,
    build_visual_evidence,
    coerce_finite_vector,
    encode_rgb_png,
    is_encoded_image,
    is_image_array,
    require_mapping,
    require_positive_int,
    reset_env_with_seed,
    unpack_step_result,
)
from thea_simulation.runtime import SimulationTransition

Behavior1KSetup = Callable[[Any, int | None], Mapping[str, Any] | None]
Behavior1KSuccessChecker = Callable[[Any, Mapping[str, Any]], bool]
Behavior1KCloseHook = Callable[[Any], None]
Behavior1KImageEncoder = ImageEncoder


def project_behavior1k_observation(
    raw_observation: Mapping[str, Any],
    turn: int,
    *,
    image_encoder: Behavior1KImageEncoder | None = None,
) -> Observation:
    """Project BEHAVIOR-1K / OmniGibson RGB or RGBA cameras into Observation.

    Supports both OmniGibson's nested observation hierarchy
    (``obs[robot_name][sensor_name]["rgb"]``) and flat preprocessed camera
    dictionaries (``*_image``, ``*_rgb``, ``rgb``, or ``images``). Alpha
    channels in HxWx4 RGBA tensors are stripped during default PNG encoding.
    Proprioception, depth, segmentation, and scene predicates remain outside
    the visual projection.
    """
    encoder = image_encoder or (
        lambda raw: encode_rgb_png(
            raw,
            flip_vertical=False,
            benchmark_name="BEHAVIOR-1K",
        )
    )
    visuals: list[VisualEvidence] = []
    seen_names: set[str] = set()

    def add_view(name: str, value: Any) -> None:
        cleaned = str(name).strip()
        if not cleaned or cleaned in seen_names:
            return
        if not (is_image_array(value) or is_encoded_image(value)):
            return
        seen_names.add(cleaned)
        visuals.append(
            build_visual_evidence(
                cleaned,
                value,
                caption=f"Current BEHAVIOR-1K {cleaned} camera observation.",
                encoder=encoder,
            )
        )

    for key in sorted(raw_observation):
        key_str = str(key)
        value = raw_observation[key]
        if key_str == "images" and isinstance(value, Mapping):
            for view_key in sorted(value):
                add_view(str(view_key), value[view_key])
            continue
        if key_str == "rgb" or key_str.endswith(("_image", "_rgb")):
            name = (
                key_str.removesuffix("_image").removesuffix("_rgb")
                if key_str != "rgb"
                else "rgb"
            )
            add_view(name, value)
            continue
        if isinstance(value, Mapping):
            if "rgb" in value:
                add_view(key_str, value["rgb"])
                continue
            for sensor_key in sorted(value):
                sensor_data = value[sensor_key]
                if isinstance(sensor_data, Mapping) and "rgb" in sensor_data:
                    add_view(f"{key_str}/{sensor_key}", sensor_data["rgb"])

    if not visuals:
        available = ", ".join(sorted(str(key) for key in raw_observation))
        raise ValueError(
            "BEHAVIOR-1K observation contains no RGB/RGBA camera fields. "
            f"Available top-level keys: {available}"
        )

    return Observation(
        visuals=tuple(visuals),
        captured_at=turn,
        provenance="behavior1k",
        summary=f"Current BEHAVIOR-1K observation from {len(visuals)} camera(s).",
    )


class Behavior1KEpisode:
    """Wrap a user-managed BEHAVIOR-1K / OmniGibson environment as one episode.

    This adapter never imports OmniGibson or Isaac Sim. It normalizes
    Gymnasium-style ``(obs, info)`` resets, finite bounded action validation,
    OmniGibson's nested ``info["done"]["success"]`` flag, and safe shutdown
    without touching process-global simulator state unless ``on_close`` is
    explicitly supplied.
    """

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        instruction: str,
        setup: Behavior1KSetup | None = None,
        action_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
        max_steps: int | None = None,
        success_checker: Behavior1KSuccessChecker | None = None,
        on_close: Behavior1KCloseHook | None = None,
    ) -> None:
        if max_steps is not None:
            max_steps = require_positive_int(max_steps, name="max_steps")
        self._env = env
        self._task_id = str(task_id)
        self._instruction = str(instruction).strip()
        self._setup = setup
        self._action_bounds = action_bounds
        self._max_steps = max_steps
        self._success_checker = success_checker
        self._on_close = on_close
        self._observation: Mapping[str, Any] | None = None
        self._last_transition: SimulationTransition | None = None
        self._step_count = 0
        self._episode_over = False
        self._closed = False

    @property
    def benchmark(self) -> str:
        return "behavior1k"

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def last_transition(self) -> SimulationTransition | None:
        return self._last_transition

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]:
        self._require_open()
        if self._setup is not None:
            raw = self._setup(self._env, seed)
        else:
            raw = reset_env_with_seed(self._env, seed)
        if raw is None and hasattr(self._env, "get_obs"):
            raw = self._env.get_obs()
        observation = _unwrap_obs_tuple(raw)
        self._observation = require_mapping(
            observation,
            operation="BEHAVIOR-1K reset",
        )
        self._last_transition = None
        self._step_count = 0
        self._episode_over = False
        return self._observation

    def observe(self) -> Mapping[str, Any]:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the BEHAVIOR-1K episode before observing it")
        if hasattr(self._env, "get_obs"):
            latest = _unwrap_obs_tuple(self._env.get_obs())
            self._observation = require_mapping(
                latest,
                operation="BEHAVIOR-1K get_obs",
            )
        return self._observation

    def step(self, action: Any) -> SimulationTransition:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the BEHAVIOR-1K episode before stepping it")
        if self._episode_over:
            raise RuntimeError("BEHAVIOR-1K episode has already ended")
        vector = coerce_finite_vector(
            action,
            bounds=self._action_bounds,
            label="BEHAVIOR-1K action",
        )
        obs_map, reward, terminated, truncated, info = unpack_step_result(
            self._env.step(vector),
            benchmark_name="BEHAVIOR-1K",
        )
        self._observation = obs_map
        self._step_count += 1
        reached_limit = (
            self._max_steps is not None and self._step_count >= self._max_steps
        )
        if terminated or truncated or reached_limit:
            self._episode_over = True

        success = self._check_success(info)
        if reached_limit and not success and not terminated:
            truncated = True

        merged_info = dict(info)
        merged_info.setdefault("step_count", self._step_count)
        final_terminated = bool(terminated or success)
        self._episode_over = bool(self._episode_over or final_terminated or truncated)
        self._last_transition = SimulationTransition(
            observation=self._observation,
            reward=reward,
            terminated=final_terminated,
            truncated=truncated,
            task_success=success,
            info=merged_info,
        )
        return self._last_transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if hasattr(self._env, "close"):
            self._env.close()
        if self._on_close is not None:
            self._on_close(self._env)

    def _check_success(self, info: Mapping[str, Any]) -> bool:
        if self._success_checker is not None:
            return bool(self._success_checker(self._env, info))
        done_info = info.get("done")
        if isinstance(done_info, Mapping) and "success" in done_info:
            return bool(done_info["success"])
        if "success" in info:
            return bool(info["success"])
        task = getattr(self._env, "task", None)
        if task is not None and hasattr(task, "check_success"):
            return bool(task.check_success())
        if hasattr(self._env, "check_success"):
            return bool(self._env.check_success())
        return False

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("BEHAVIOR-1K episode is closed")


def _unwrap_obs_tuple(value: Any) -> Any:
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Mapping):
        return value[0]
    return value


__all__ = [
    "Behavior1KCloseHook",
    "Behavior1KEpisode",
    "Behavior1KImageEncoder",
    "Behavior1KSetup",
    "Behavior1KSuccessChecker",
    "project_behavior1k_observation",
]
