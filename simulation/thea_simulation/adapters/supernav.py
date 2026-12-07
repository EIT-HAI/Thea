"""SuperNav (Habitat-GS multi-object navigation) adapter for Thea."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from harness.world.observation import Observation

from thea_simulation.adapters._common import (
    ImageEncoder,
    build_visual_evidence,
    encode_rgb_png,
    is_encoded_image,
    is_image_array,
    require_mapping,
    require_positive_int,
    reset_env_with_seed,
    unpack_step_result,
)
from thea_simulation.runtime import SimulationTransition

SUPERNAV_ACTIONS: tuple[str, ...] = (
    "move_forward",
    "turn_left",
    "turn_right",
    "stop",
)
_CANONICAL_VIEWS: tuple[str, ...] = ("front", "right", "back", "left")
_DEFAULT_ALLOWED_CAMERAS: frozenset[str] = frozenset(
    (
        "front",
        "right",
        "back",
        "left",
        "rgb_front",
        "rgb_right",
        "rgb_back",
        "rgb_left",
        "front_rgb",
        "right_rgb",
        "back_rgb",
        "left_rgb",
    )
)

SuperNavSetup = Callable[[Any, int | None], Mapping[str, Any] | None]
SuperNavObserveFn = Callable[[Any], Mapping[str, Any]]
SuperNavStepFn = Callable[[Any, str], Any]
SuperNavPositionGetter = Callable[[Any], Sequence[float]]
SuperNavEpisodeEvaluator = Callable[
    [Any, tuple[tuple[float, ...], ...]],
    bool | Mapping[str, Any],
]
SuperNavImageEncoder = ImageEncoder


def project_supernav_observation(
    raw_observation: Mapping[str, Any],
    turn: int,
    *,
    image_encoder: SuperNavImageEncoder | None = None,
    camera_names: Iterable[str] | None = None,
) -> Observation:
    """Project four-direction SuperNav RGB observations into visual evidence.

    Restricts visual projection to an explicit onboard camera allowlist
    (defaulting to canonical ``front``, ``right``, ``back``, and ``left``
    surround views) so semantic maps, top-down maps, or target reference images
    cannot enter the model-facing Observation. Target coordinates, approved
    viewpoints, maps, and trajectory scores remain excluded.
    """
    encoder = image_encoder or (
        lambda raw: encode_rgb_png(
            raw,
            flip_vertical=False,
            benchmark_name="SuperNav",
        )
    )
    allowed_set = (
        frozenset(str(name).strip() for name in camera_names if str(name).strip())
        if camera_names is not None
        else _DEFAULT_ALLOWED_CAMERAS
    )
    candidates: dict[str, Any] = {}
    images_mapping = raw_observation.get("images")
    if isinstance(images_mapping, Mapping):
        for key, value in images_mapping.items():
            key_str = str(key)
            if key_str in allowed_set and (
                is_image_array(value) or is_encoded_image(value)
            ):
                candidates[key_str] = value

    for key, value in raw_observation.items():
        key_str = str(key)
        if key_str == "images" or key_str not in allowed_set:
            continue
        if not (is_image_array(value) or is_encoded_image(value)):
            continue
        name = key_str.removesuffix("_rgb") if key_str.endswith("_rgb") else key_str
        candidates.setdefault(name, value)

    ordered_names = [name for name in _CANONICAL_VIEWS if name in candidates]
    ordered_names.extend(
        sorted(name for name in candidates if name not in _CANONICAL_VIEWS)
    )

    visuals = [
        build_visual_evidence(
            name,
            candidates[name],
            caption=f"Current SuperNav {name} camera observation.",
            encoder=encoder,
        )
        for name in ordered_names
    ]
    if not visuals:
        available = ", ".join(sorted(str(key) for key in raw_observation))
        raise ValueError(
            "SuperNav observation contains no surround RGB/RGBA camera fields. "
            f"Available keys: {available}"
        )

    summary = f"Current SuperNav observation from {len(visuals)} camera(s)."
    actions = raw_observation.get("actions")
    action_limit = raw_observation.get("action_limit")
    if isinstance(actions, int) and isinstance(action_limit, int):
        summary += f" Actions {actions}/{action_limit}."

    return Observation(
        visuals=tuple(visuals),
        captured_at=turn,
        provenance="supernav",
        summary=summary,
    )


class SuperNavEpisode:
    """Wrap a user-managed SuperNav / Habitat-GS multi-object navigation episode.

    Unlike LHPR-VLN, ``"stop"`` ends the entire episode immediately rather than
    submitting an intermediate stage. An optional ``position_getter`` records
    visited world coordinates privately and supplies the full trajectory to
    ``episode_evaluator`` upon termination for hidden task scoring.
    """

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        instruction: str,
        target_count: int = 1,
        action_limit: int = 500,
        setup: SuperNavSetup | None = None,
        observe_fn: SuperNavObserveFn | None = None,
        step_fn: SuperNavStepFn | None = None,
        position_getter: SuperNavPositionGetter | None = None,
        episode_evaluator: SuperNavEpisodeEvaluator | None = None,
        allowed_actions: Iterable[str] = SUPERNAV_ACTIONS,
    ) -> None:
        target_count = require_positive_int(target_count, name="target_count")
        action_limit = require_positive_int(action_limit, name="action_limit")
        normalized_actions = tuple(
            dict.fromkeys(
                str(item).strip() for item in allowed_actions if str(item).strip()
            )
        )
        if not normalized_actions:
            raise ValueError("allowed_actions must not be empty")

        self._env = env
        self._task_id = str(task_id)
        self._instruction = str(instruction).strip()
        self._target_count = int(target_count)
        self._action_limit = int(action_limit)
        self._setup = setup
        self._observe_fn = observe_fn
        self._step_fn = step_fn
        self._position_getter = position_getter
        self._episode_evaluator = episode_evaluator
        self._allowed_actions = frozenset(normalized_actions)

        self._observation: Mapping[str, Any] | None = None
        self._last_transition: SimulationTransition | None = None
        self._last_evaluation: Mapping[str, Any] | None = None
        self._action_count = 0
        self._trajectory: list[tuple[float, ...]] = []
        self._episode_over = False
        self._closed = False

    @property
    def benchmark(self) -> str:
        return "supernav"

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def target_count(self) -> int:
        return self._target_count

    @property
    def action_count(self) -> int:
        return self._action_count

    @property
    def action_limit(self) -> int:
        return self._action_limit

    @property
    def trajectory(self) -> tuple[tuple[float, ...], ...]:
        return tuple(self._trajectory)

    @property
    def last_transition(self) -> SimulationTransition | None:
        return self._last_transition

    @property
    def last_evaluation(self) -> Mapping[str, Any] | None:
        """Private terminal evaluation details for out-of-band runners."""
        return self._last_evaluation

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]:
        self._require_open()
        if self._setup is not None:
            observation = self._setup(self._env, seed)
        else:
            observation = reset_env_with_seed(self._env, seed)
        if observation is None:
            observation = self._fetch_raw_observation()

        self._action_count = 0
        self._trajectory = []
        self._record_position()
        self._episode_over = False
        self._last_evaluation = None
        self._observation = self._enrich_public_observation(
            require_mapping(observation, operation="SuperNav reset")
        )
        self._last_transition = None
        return self._observation

    def observe(self) -> Mapping[str, Any]:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the SuperNav episode before observing it")
        return self._observation

    def step(self, action: Any) -> SimulationTransition:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the SuperNav episode before stepping it")
        if self._episode_over:
            raise RuntimeError("SuperNav episode has already ended")
        if not isinstance(action, str) or action not in self._allowed_actions:
            allowed = ", ".join(sorted(self._allowed_actions))
            raise ValueError(
                f"Unsupported SuperNav action {action!r}. Allowed: {allowed}"
            )

        reward: float | None = None
        env_terminated = False
        env_truncated = False

        if action == "stop":
            if self._step_fn is not None:
                raw_result = self._step_fn(self._env, action)
                obs_map, reward, env_terminated, env_truncated, _ = (
                    self._parse_step_output(raw_result)
                )
            else:
                obs_map = self._fetch_raw_observation()
            env_terminated = True
        else:
            raw_result = (
                self._step_fn(self._env, action)
                if self._step_fn is not None
                else self._env.step(action)
            )
            obs_map, reward, env_terminated, env_truncated, _ = self._parse_step_output(
                raw_result
            )

        self._action_count += 1
        terminated = bool(env_terminated)
        truncated = bool(
            (not terminated and self._action_count >= self._action_limit)
            or env_truncated
        )
        self._episode_over = terminated or truncated
        self._record_position()

        task_success = False
        eval_metrics: Mapping[str, Any] = {}
        if self._episode_over:
            task_success, eval_metrics = self._evaluate_terminal()
            self._last_evaluation = dict(eval_metrics) if eval_metrics else None

        self._observation = self._enrich_public_observation(obs_map)
        merged_info: dict[str, Any] = {
            "target_count": self._target_count,
            "actions": self._action_count,
            "action_limit": self._action_limit,
        }
        self._last_transition = SimulationTransition(
            observation=self._observation,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            task_success=task_success,
            info=merged_info,
        )
        return self._last_transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if hasattr(self._env, "close"):
            self._env.close()

    def _record_position(self) -> None:
        if self._position_getter is not None:
            coords = self._position_getter(self._env)
            self._trajectory.append(tuple(float(v) for v in coords))

    def _fetch_raw_observation(self) -> Mapping[str, Any]:
        if self._observe_fn is not None:
            raw = self._observe_fn(self._env)
        elif hasattr(self._env, "get_sensor_observations"):
            raw = self._env.get_sensor_observations()
        else:
            raise RuntimeError(
                "SuperNav env must provide get_sensor_observations() or observe_fn"
            )
        return require_mapping(raw, operation="SuperNav observe")

    def _parse_step_output(
        self,
        raw_result: Any,
    ) -> tuple[Mapping[str, Any], float | None, bool, bool, dict[str, Any]]:
        if raw_result is None:
            return self._fetch_raw_observation(), None, False, False, {}
        if isinstance(raw_result, Mapping):
            return raw_result, None, False, False, {}
        obs_map, reward, terminated, truncated, info = unpack_step_result(
            raw_result,
            benchmark_name="SuperNav",
        )
        return obs_map, reward, terminated, truncated, dict(info)

    def _evaluate_terminal(self) -> tuple[bool, Mapping[str, Any]]:
        if self._episode_evaluator is not None:
            verdict = self._episode_evaluator(self._env, tuple(self._trajectory))
            if isinstance(verdict, Mapping):
                return bool(verdict.get("success", False)), verdict
            return bool(verdict), {}
        if hasattr(self._env, "check_success"):
            return bool(self._env.check_success()), {}
        return False, {}

    def _enrich_public_observation(
        self,
        obs_map: Mapping[str, Any],
    ) -> dict[str, Any]:
        enriched = dict(obs_map)
        enriched["target_count"] = self._target_count
        enriched["actions"] = self._action_count
        enriched["action_limit"] = self._action_limit
        return enriched

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SuperNav episode is closed")


__all__ = [
    "SUPERNAV_ACTIONS",
    "SuperNavEpisode",
    "SuperNavEpisodeEvaluator",
    "SuperNavImageEncoder",
    "SuperNavObserveFn",
    "SuperNavPositionGetter",
    "SuperNavSetup",
    "SuperNavStepFn",
    "project_supernav_observation",
]
