"""RoboCasa and RoboCasa365 adapter for the benchmark-neutral simulation boundary."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from harness.world.observation import BaseClearance, Observation, VisualEvidence

from thea_simulation.adapters._common import (
    ImageEncoder,
    build_visual_evidence,
    coerce_finite_vector,
    encode_rgb_png,
    is_encoded_image,
    is_image_array,
    parse_base_clearance,
    require_mapping,
    require_positive_int,
    reset_env_with_seed,
    unpack_step_result,
)
from thea_simulation.runtime import SimulationTransition

RoboCasaSetup = Callable[[Any, int | None], Mapping[str, Any] | None]
RoboCasaClearanceProvider = Callable[[Any], BaseClearance | Mapping[str, float]]
RoboCasaImageEncoder = ImageEncoder


def project_robocasa_observation(
    raw_observation: Mapping[str, Any],
    turn: int,
    *,
    image_encoder: RoboCasaImageEncoder | None = None,
    flip_vertical: bool = True,
) -> Observation:
    """Project RoboCasa RGB cameras and optional base clearance into Observation.

    RoboCasa / robosuite environments expose rendered RGB arrays under
    ``*_image`` keys (for example ``robot0_agentview_left_image``,
    ``robot0_agentview_right_image``, and ``robot0_eye_in_hand_image``).
    Deployments that compute four-direction range clearance around a mobile
    base may also attach ``base_clearance`` as a :class:`BaseClearance` or
    four-key mapping (``forward_m``, ``backward_m``, ``left_m``, ``right_m``).
    """
    encoder = image_encoder or (
        lambda raw: encode_rgb_png(
            raw,
            flip_vertical=flip_vertical,
            benchmark_name="RoboCasa",
        )
    )
    visuals: list[VisualEvidence] = []
    seen_names: set[str] = set()

    for key in sorted(raw_observation):
        key_str = str(key)
        if not key_str.endswith("_image"):
            continue
        value = raw_observation[key]
        if not (is_image_array(value) or is_encoded_image(value)):
            continue
        name = key_str.removesuffix("_image")
        if name in seen_names:
            continue
        seen_names.add(name)
        visuals.append(
            build_visual_evidence(
                name,
                value,
                caption=f"Current RoboCasa {name} camera observation.",
                encoder=encoder,
            )
        )

    images_mapping = raw_observation.get("images")
    if isinstance(images_mapping, Mapping):
        for name in sorted(images_mapping):
            view_name = str(name)
            value = images_mapping[name]
            if view_name in seen_names or not (
                is_image_array(value) or is_encoded_image(value)
            ):
                continue
            seen_names.add(view_name)
            visuals.append(
                build_visual_evidence(
                    view_name,
                    value,
                    caption=f"Current RoboCasa {view_name} camera observation.",
                    encoder=encoder,
                )
            )

    if not visuals:
        available = ", ".join(sorted(str(key) for key in raw_observation))
        raise ValueError(
            "RoboCasa observation contains no HxWx3/HxWx4 *_image fields or "
            f"encoded images. Available keys: {available}"
        )

    clearance = parse_base_clearance(raw_observation.get("base_clearance"))
    return Observation(
        visuals=tuple(visuals),
        base_clearance=clearance,
        captured_at=turn,
        provenance="robocasa",
        summary=f"Current RoboCasa observation from {len(visuals)} camera(s).",
    )


class RoboCasaEpisode:
    """Wrap a user-managed RoboCasa / RoboCasa365 environment as one episode.

    The adapter does not import MuJoCo, robosuite, or RoboCasa at module load
    time. Deployments supply an initialized environment object and may
    optionally attach a deterministic mobile-base clearance provider and
    pre-step clearance guard.
    """

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        instruction: str = "",
        setup: RoboCasaSetup | None = None,
        action_dim: int | None = None,
        allow_reset_after_init: bool = True,
        clearance_provider: RoboCasaClearanceProvider | None = None,
        base_action_indices: tuple[int, int, int] | None = None,
        min_base_clearance_m: float | None = None,
        max_steps: int | None = None,
    ) -> None:
        if action_dim is not None:
            action_dim = require_positive_int(action_dim, name="action_dim")
        if max_steps is not None:
            max_steps = require_positive_int(max_steps, name="max_steps")
        if min_base_clearance_m is not None:
            if (
                isinstance(min_base_clearance_m, bool)
                or not isinstance(min_base_clearance_m, (int, float))
                or not math.isfinite(float(min_base_clearance_m))
                or float(min_base_clearance_m) < 0
            ):
                raise ValueError(
                    "min_base_clearance_m must be a finite non-negative number"
                )
            if clearance_provider is None or base_action_indices is None:
                raise ValueError(
                    "min_base_clearance_m requires both clearance_provider and "
                    "base_action_indices"
                )
            min_base_clearance_m = float(min_base_clearance_m)
        if base_action_indices is not None:
            if (
                len(base_action_indices) != 3
                or any(
                    isinstance(idx, bool) or not isinstance(idx, int) or idx < 0
                    for idx in base_action_indices
                )
                or len(set(base_action_indices)) != 3
            ):
                raise ValueError(
                    "base_action_indices must be three distinct non-negative integers"
                )
            if action_dim is not None and any(
                idx >= action_dim for idx in base_action_indices
            ):
                raise ValueError("base_action_indices exceed action_dim")
        self._env = env
        self._task_id = str(task_id)
        self._instruction = str(instruction).strip()
        self._setup = setup
        self._action_dim = action_dim
        self._allow_reset_after_init = bool(allow_reset_after_init)
        self._clearance_provider = clearance_provider
        self._base_action_indices = base_action_indices
        self._min_base_clearance_m = min_base_clearance_m
        self._max_steps = max_steps
        self._observation: Mapping[str, Any] | None = None
        self._last_transition: SimulationTransition | None = None
        self._step_count = 0
        self._episode_over = False
        self._initialized_once = False
        self._closed = False

    @property
    def benchmark(self) -> str:
        return "robocasa"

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
        if self._initialized_once and not self._allow_reset_after_init:
            raise RuntimeError("RoboCasa episode reset is disabled after initial setup")
        if self._setup is not None:
            observation = self._setup(self._env, seed)
        else:
            observation = reset_env_with_seed(self._env, seed)
        if isinstance(observation, tuple) and len(observation) == 2:
            observation = observation[0]
        obs_map = dict(require_mapping(observation, operation="RoboCasa reset"))
        if not self._instruction and hasattr(self._env, "get_ep_meta"):
            ep_meta = self._env.get_ep_meta()
            if isinstance(ep_meta, Mapping) and ep_meta.get("lang"):
                self._instruction = str(ep_meta["lang"]).strip()
        self._attach_clearance(obs_map)
        self._observation = obs_map
        self._last_transition = None
        self._step_count = 0
        self._episode_over = False
        self._initialized_once = True
        return self._observation

    def observe(self) -> Mapping[str, Any]:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the RoboCasa episode before observing it")
        return self._observation

    def step(self, action: Any) -> SimulationTransition:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the RoboCasa episode before stepping it")
        if self._episode_over:
            raise RuntimeError("RoboCasa episode has already ended")
        vector = coerce_finite_vector(
            action,
            expected_dim=self._action_dim,
            label="RoboCasa action",
        )
        self._enforce_base_clearance_guard(vector)

        obs_map, reward, terminated, truncated, info = unpack_step_result(
            self._env.step(vector),
            benchmark_name="RoboCasa",
        )
        self._step_count += 1
        reached_limit = (
            self._max_steps is not None and self._step_count >= self._max_steps
        )
        if terminated or truncated or reached_limit:
            self._episode_over = True

        obs_with_clearance = dict(obs_map)
        self._attach_clearance(obs_with_clearance)
        self._observation = obs_with_clearance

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

    def _attach_clearance(self, obs_map: dict[str, Any]) -> None:
        if self._clearance_provider is not None:
            obs_map["base_clearance"] = parse_base_clearance(
                self._clearance_provider(self._env)
            )

    def _enforce_base_clearance_guard(self, vector: Sequence[float]) -> None:
        if (
            self._min_base_clearance_m is None
            or self._clearance_provider is None
            or self._base_action_indices is None
        ):
            return
        forward_idx, lateral_idx, turn_idx = self._base_action_indices
        forward_cmd = vector[forward_idx]
        lateral_cmd = vector[lateral_idx]
        turn_cmd = vector[turn_idx]
        if forward_cmd == 0.0 and lateral_cmd == 0.0 and turn_cmd == 0.0:
            return
        clearance = parse_base_clearance(self._clearance_provider(self._env))
        assert clearance is not None
        threshold = self._min_base_clearance_m
        if turn_cmd != 0.0 and min(clearance.as_dict().values()) <= threshold:
            raise RuntimeError(
                "base_motion_blocked: insufficient fresh turning clearance"
            )
        if forward_cmd > 0.0 and clearance.forward_m <= threshold:
            raise RuntimeError(
                "base_motion_blocked: forward clearance is below safety threshold"
            )
        if forward_cmd < 0.0 and clearance.backward_m <= threshold:
            raise RuntimeError(
                "base_motion_blocked: backward clearance is below safety threshold"
            )
        if lateral_cmd > 0.0 and clearance.left_m <= threshold:
            raise RuntimeError(
                "base_motion_blocked: left clearance is below safety threshold"
            )
        if lateral_cmd < 0.0 and clearance.right_m <= threshold:
            raise RuntimeError(
                "base_motion_blocked: right clearance is below safety threshold"
            )

    def _check_success(self, info: Mapping[str, Any]) -> bool:
        if hasattr(self._env, "check_success"):
            return bool(self._env.check_success())
        if hasattr(self._env, "_check_success"):
            return bool(self._env._check_success())
        return bool(info.get("success", False))

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RoboCasa episode is closed")


__all__ = [
    "RoboCasaClearanceProvider",
    "RoboCasaEpisode",
    "RoboCasaImageEncoder",
    "RoboCasaSetup",
    "project_robocasa_observation",
]
