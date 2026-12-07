"""LHPR-VLN (Habitat-Sim + HM3D) adapter for the simulation boundary."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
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

LHPR_VLN_ACTIONS: tuple[str, ...] = (
    "move_forward",
    "turn_left",
    "turn_right",
    "stop",
)
_CANONICAL_VIEWS: tuple[str, ...] = ("left", "front", "right")
_DEFAULT_ALLOWED_CAMERAS: frozenset[str] = frozenset(
    (
        "left",
        "front",
        "right",
        "rgb",
        "color_sensor",
        "rgb_left",
        "rgb_front",
        "rgb_right",
        "left_rgb",
        "front_rgb",
        "right_rgb",
    )
)

LhprVlnSetup = Callable[[Any, int | None], Mapping[str, Any] | None]
LhprVlnObserveFn = Callable[[Any], Mapping[str, Any]]
LhprVlnStepFn = Callable[[Any, str], Any]
LhprVlnStageEvaluator = Callable[[Any, int], bool]
LhprVlnSuccessChecker = Callable[[Any], bool]
LhprVlnImageEncoder = ImageEncoder


def project_lhpr_vln_observation(
    raw_observation: Mapping[str, Any],
    turn: int,
    *,
    image_encoder: LhprVlnImageEncoder | None = None,
    camera_names: Iterable[str] | None = None,
) -> Observation:
    """Project onboard LHPR-VLN RGB views into current visual evidence.

    Restricts visual projection to an explicit camera allowlist (defaulting to
    onboard ``left``, ``front``, ``right``, and standard Habitat color sensor
    names) so semantic maps, top-down maps, or target reference images cannot
    silently enter the model-facing Observation. Target coordinates, geodesic
    distance, semantic maps, and stage-submission verdicts remain excluded.
    """
    encoder = image_encoder or (
        lambda raw: encode_rgb_png(
            raw,
            flip_vertical=False,
            benchmark_name="LHPR-VLN",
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
            caption=f"Current LHPR-VLN {name} camera observation.",
            encoder=encoder,
        )
        for name in ordered_names
    ]
    if not visuals:
        available = ", ".join(sorted(str(key) for key in raw_observation))
        raise ValueError(
            "LHPR-VLN observation contains no onboard RGB/RGBA camera fields. "
            f"Available keys: {available}"
        )

    summary = f"Current LHPR-VLN observation from {len(visuals)} camera(s)."
    stage_index = raw_observation.get("stage_index")
    stage_count = raw_observation.get("stage_count")
    if isinstance(stage_index, int) and isinstance(stage_count, int):
        summary += f" Stage {stage_index}/{stage_count}."

    return Observation(
        visuals=tuple(visuals),
        captured_at=turn,
        provenance="lhpr_vln",
        summary=summary,
    )


class LhprVlnEpisode:
    """Wrap a user-managed LHPR-VLN / Habitat-Sim episode.

    Implements multi-stage ``stop`` submission semantics: calling ``"stop"``
    submits the current goal stage, records per-stage success privately for
    the hidden evaluator, and advances ``stage_index`` until all stages are
    submitted or ``action_limit`` is reached. Every action, including
    ``"stop"``, counts against ``action_limit``.
    """

    def __init__(
        self,
        env: Any,
        *,
        task_id: str,
        instruction: str,
        stage_count: int = 1,
        action_limit: int = 500,
        setup: LhprVlnSetup | None = None,
        observe_fn: LhprVlnObserveFn | None = None,
        step_fn: LhprVlnStepFn | None = None,
        stage_evaluator: LhprVlnStageEvaluator | None = None,
        success_checker: LhprVlnSuccessChecker | None = None,
        allowed_actions: Iterable[str] = LHPR_VLN_ACTIONS,
    ) -> None:
        stage_count = require_positive_int(stage_count, name="stage_count")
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
        self._stage_count = int(stage_count)
        self._action_limit = int(action_limit)
        self._setup = setup
        self._observe_fn = observe_fn
        self._step_fn = step_fn
        self._stage_evaluator = stage_evaluator
        self._success_checker = success_checker
        self._allowed_actions = frozenset(normalized_actions)

        self._observation: Mapping[str, Any] | None = None
        self._last_transition: SimulationTransition | None = None
        self._stage_index = 0
        self._action_count = 0
        self._stage_successes: list[bool] = []
        self._episode_over = False
        self._closed = False

    @property
    def benchmark(self) -> str:
        return "lhpr_vln"

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def stage_index(self) -> int:
        return self._stage_index

    @property
    def stage_count(self) -> int:
        return self._stage_count

    @property
    def action_count(self) -> int:
        return self._action_count

    @property
    def action_limit(self) -> int:
        return self._action_limit

    @property
    def last_transition(self) -> SimulationTransition | None:
        return self._last_transition

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]:
        self._require_open()
        if self._setup is not None:
            observation = self._setup(self._env, seed)
        else:
            observation = reset_env_with_seed(self._env, seed)
        if observation is None:
            observation = self._fetch_raw_observation()
        self._stage_index = 0
        self._action_count = 0
        self._stage_successes = []
        self._episode_over = False
        self._observation = self._enrich_public_observation(
            require_mapping(observation, operation="LHPR-VLN reset")
        )
        self._last_transition = None
        return self._observation

    def observe(self) -> Mapping[str, Any]:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the LHPR-VLN episode before observing it")
        return self._observation

    def step(self, action: Any) -> SimulationTransition:
        self._require_open()
        if self._observation is None:
            raise RuntimeError("Reset the LHPR-VLN episode before stepping it")
        if self._episode_over:
            raise RuntimeError("LHPR-VLN episode has already ended")
        if not isinstance(action, str) or action not in self._allowed_actions:
            allowed = ", ".join(sorted(self._allowed_actions))
            raise ValueError(
                f"Unsupported LHPR-VLN action {action!r}. Allowed: {allowed}"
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
            stage_ok = (
                bool(self._stage_evaluator(self._env, self._stage_index))
                if self._stage_evaluator is not None
                else False
            )
            self._stage_successes.append(stage_ok)
            self._stage_index += 1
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
        submitted_all = self._stage_index >= self._stage_count
        terminated = bool(submitted_all or env_terminated)
        truncated = bool(
            (not terminated and self._action_count >= self._action_limit)
            or env_truncated
        )
        self._episode_over = terminated or truncated

        task_success = False
        if self._episode_over:
            task_success = self._compute_task_success()

        self._observation = self._enrich_public_observation(obs_map)
        public_info = {
            "stage_index": self._stage_index,
            "stage_count": self._stage_count,
            "actions": self._action_count,
            "action_limit": self._action_limit,
        }
        self._last_transition = SimulationTransition(
            observation=self._observation,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            task_success=task_success,
            info=public_info,
        )
        return self._last_transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if hasattr(self._env, "close"):
            self._env.close()

    def _fetch_raw_observation(self) -> Mapping[str, Any]:
        if self._observe_fn is not None:
            raw = self._observe_fn(self._env)
        elif hasattr(self._env, "get_sensor_observations"):
            raw = self._env.get_sensor_observations()
        else:
            raise RuntimeError(
                "LHPR-VLN env must provide get_sensor_observations() or observe_fn"
            )
        return require_mapping(raw, operation="LHPR-VLN observe")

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
            benchmark_name="LHPR-VLN",
        )
        return obs_map, reward, terminated, truncated, dict(info)

    def _compute_task_success(self) -> bool:
        if self._success_checker is not None:
            return bool(self._success_checker(self._env))
        if self._stage_evaluator is not None:
            return len(self._stage_successes) >= self._stage_count and all(
                self._stage_successes[: self._stage_count]
            )
        if hasattr(self._env, "check_success"):
            return bool(self._env.check_success())
        return False

    def _enrich_public_observation(
        self,
        obs_map: Mapping[str, Any],
    ) -> dict[str, Any]:
        enriched = dict(obs_map)
        enriched["stage_index"] = self._stage_index
        enriched["stage_count"] = self._stage_count
        enriched["actions"] = self._action_count
        enriched["action_limit"] = self._action_limit
        return enriched

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LHPR-VLN episode is closed")


__all__ = [
    "LHPR_VLN_ACTIONS",
    "LhprVlnEpisode",
    "LhprVlnImageEncoder",
    "LhprVlnObserveFn",
    "LhprVlnSetup",
    "LhprVlnStageEvaluator",
    "LhprVlnStepFn",
    "LhprVlnSuccessChecker",
    "project_lhpr_vln_observation",
]
