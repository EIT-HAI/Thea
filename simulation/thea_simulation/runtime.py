"""Benchmark-neutral simulation boundary for the Thea Harness.

Simulation environments expose low-level actions, while the Agentic Loop
selects named tools. This module keeps those concerns separate:

- :class:`SimulationEpisode` normalizes reset, observation, stepping, and task
  success across benchmarks.
- :class:`SimulationToolSpec` maps one model-visible primitive tool to a
  benchmark policy or action chunk.
- :class:`SimulationRuntime` publishes current Observation, registers the
  tools, and retains post-execution evidence for the hidden evaluator.

Heavy simulator packages remain deployment-owned optional dependencies.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from harness.context import ObservationSink
from harness.evaluation.contract import EvaluationRequest, EvaluatorVerdict
from harness.tools.registry import BuiltinTool, ToolRegistry
from harness.world.observation import Observation, publish_observation


@dataclass(frozen=True, slots=True)
class SimulationTransition:
    """Normalized result of one low-level simulator step."""

    observation: Mapping[str, Any]
    reward: float | None = None
    terminated: bool = False
    truncated: bool = False
    task_success: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class SimulationEpisode(Protocol):
    """Minimal episode API implemented by each benchmark adapter."""

    @property
    def benchmark(self) -> str: ...

    @property
    def task_id(self) -> str: ...

    @property
    def instruction(self) -> str: ...

    @property
    def last_transition(self) -> SimulationTransition | None: ...

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]: ...

    def observe(self) -> Mapping[str, Any]: ...

    def step(self, action: Any) -> SimulationTransition: ...

    def close(self) -> None: ...


SimulationObservationProjector = Callable[[Mapping[str, Any], int], Observation]
SimulationToolExecutor = Callable[
    [SimulationEpisode, Mapping[str, Any]],
    Mapping[str, Any],
]
SimulationActionPolicy = Callable[
    [SimulationEpisode, Mapping[str, Any]],
    Iterable[Any],
]


@dataclass(frozen=True, slots=True)
class SimulationToolSpec:
    """One Thea primitive tool backed by a simulator policy."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    executor: SimulationToolExecutor
    post_condition: str

    def __post_init__(self) -> None:
        for field_name in ("name", "description", "post_condition"):
            value = str(getattr(self, field_name) or "").strip()
            if not value:
                raise ValueError(f"SimulationToolSpec.{field_name} must not be empty")
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "input_schema", dict(self.input_schema))


@dataclass(frozen=True, slots=True)
class SimulationRunEvidence:
    """Post-execution evidence retained under one tool run ID."""

    run_id: str
    benchmark: str
    task_id: str
    instruction: str
    observation: Mapping[str, Any]
    task_success: bool
    terminated: bool
    truncated: bool
    tool_result: Mapping[str, Any]


class SimulationRuntime:
    """Bridge one simulation episode into Harness provider boundaries."""

    def __init__(
        self,
        episode: SimulationEpisode,
        *,
        observation_projector: SimulationObservationProjector,
        tools: Iterable[SimulationToolSpec],
        max_run_evidence: int = 64,
    ) -> None:
        if max_run_evidence < 1:
            raise ValueError("max_run_evidence must be positive")
        self.episode = episode
        self.observation_projector = observation_projector
        self.tools = tuple(tools)
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Simulation tool names must be unique")
        self.max_run_evidence = max_run_evidence
        self._run_evidence: OrderedDict[str, SimulationRunEvidence] = OrderedDict()
        self._closed = False

    def reset(self, *, seed: int | None = None) -> Mapping[str, Any]:
        """Reset the active benchmark episode."""
        self._require_open()
        self._run_evidence.clear()
        return self.episode.reset(seed=seed)

    def register_tools(self, registry: ToolRegistry) -> None:
        """Register all simulator-backed primitive tools."""
        self._require_open()
        for spec in self.tools:
            registry.register(
                BuiltinTool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=dict(spec.input_schema),
                    fn=self._tool_callable(spec),
                    post_condition=spec.post_condition,
                )
            )

    def observation_provider(
        self,
        sink: ObservationSink,
        turn: int,
    ) -> dict[str, Any]:
        """Project the latest simulator state into current Observation."""
        self._require_open()
        observation = self.observation_projector(self.episode.observe(), turn)
        if not isinstance(observation, Observation):
            raise TypeError(
                "Simulation observation_projector must return harness.Observation"
            )
        return publish_observation(sink, observation, turn=turn)

    def capture(self, run_id: str) -> SimulationRunEvidence:
        """Return evidence for the hidden post-execution evaluator."""
        normalized = str(run_id or "").strip()
        if normalized not in self._run_evidence:
            raise KeyError(f"Unknown simulation run_id: {normalized!r}")
        return self._run_evidence[normalized]

    def close(self) -> None:
        """Close the deployment-owned simulator episode once."""
        if self._closed:
            return
        self._closed = True
        self.episode.close()
        self._run_evidence.clear()

    def _tool_callable(self, spec: SimulationToolSpec) -> Callable[..., dict[str, Any]]:
        def execute(**arguments: Any) -> dict[str, Any]:
            self._require_open()
            result = dict(spec.executor(self.episode, arguments))
            run_id = str(result.get("run_id") or uuid.uuid4().hex).strip()
            if not run_id:
                run_id = uuid.uuid4().hex
            result["run_id"] = run_id

            transition = self.episode.last_transition
            tool_failed = result.get("success") is False
            evidence = SimulationRunEvidence(
                run_id=run_id,
                benchmark=self.episode.benchmark,
                task_id=self.episode.task_id,
                instruction=self.episode.instruction,
                observation=self.episode.observe(),
                task_success=(
                    False
                    if tool_failed
                    else bool(
                        transition.task_success
                        if transition is not None
                        else result.get("task_success", False)
                    )
                ),
                terminated=bool(
                    transition.terminated
                    if transition is not None
                    else result.get("terminated", False)
                ),
                truncated=bool(
                    transition.truncated
                    if transition is not None
                    else result.get("truncated", False)
                ),
                tool_result=dict(result),
            )
            self._run_evidence[run_id] = evidence
            self._run_evidence.move_to_end(run_id)
            while len(self._run_evidence) > self.max_run_evidence:
                self._run_evidence.popitem(last=False)
            return result

        return execute

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("SimulationRuntime is closed")


class SimulationTaskEvaluator:
    """Map benchmark task status to Evaluation-as-Exit-Codes verdicts.

    Intended for resumable continuous policy tools listed in both
    ``evaluation.required_tools`` and ``evaluation.segment_tools``: returns
    ``process`` while the episode remains active, ``success`` only when the
    benchmark reports task success, and ``failure`` when the episode ends
    without satisfying the benchmark condition.
    """

    def evaluate(self, request: EvaluationRequest) -> EvaluatorVerdict:
        evidence = request.post_execution_observation
        if not isinstance(evidence, SimulationRunEvidence):
            raise TypeError("SimulationTaskEvaluator requires SimulationRunEvidence")
        if evidence.tool_result.get("success") is False:
            reason = str(
                evidence.tool_result.get("reason")
                or "The simulation tool reported an execution failure."
            )
            return EvaluatorVerdict(
                status="failure",
                evidence=(f"Task: {evidence.task_id}",),
                failure_reason=reason,
            )
        if evidence.task_success:
            return EvaluatorVerdict(
                status="success",
                evidence=(
                    f"{evidence.benchmark} reports task success.",
                    f"Task: {evidence.task_id}",
                ),
            )
        if evidence.terminated or evidence.truncated:
            return EvaluatorVerdict(
                status="failure",
                evidence=(f"Task: {evidence.task_id}",),
                failure_reason=(
                    "The simulation episode ended before its success condition "
                    "was satisfied."
                ),
            )
        return EvaluatorVerdict(
            status="process",
            evidence=(
                "The simulator accepted the action and the episode remains active.",
            ),
        )


class DiscreteStepEvaluator:
    """Verify single-step discrete tool execution without leaking task scores.

    Intended for single-step discrete tools (such as LHPR-VLN and SuperNav
    navigation actions) listed in ``evaluation.required_tools`` only, whose
    tool post-condition is single-step execution rather than whole-task
    completion.

    By default (``evaluate_terminal_success=False``), this evaluator confirms
    only whether the discrete step itself was accepted by the simulator so
    hidden benchmark verdicts never leak into model-visible Tool Results;
    benchmark runners read ``episode.last_transition.task_success`` (or
    ``runtime.capture(run_id).task_success``) out of band after termination.
    """

    def __init__(self, *, evaluate_terminal_success: bool = False) -> None:
        self._evaluate_terminal_success = bool(evaluate_terminal_success)

    def evaluate(self, request: EvaluationRequest) -> EvaluatorVerdict:
        evidence = request.post_execution_observation
        if not isinstance(evidence, SimulationRunEvidence):
            raise TypeError("DiscreteStepEvaluator requires SimulationRunEvidence")
        if not bool(evidence.tool_result.get("success", False)):
            reason = str(
                evidence.tool_result.get("reason")
                or "The simulator rejected the discrete action."
            )
            return EvaluatorVerdict(
                status="failure",
                evidence=(f"Task: {evidence.task_id}",),
                failure_reason=reason,
            )
        if self._evaluate_terminal_success and (
            evidence.terminated or evidence.truncated
        ):
            if evidence.task_success:
                return EvaluatorVerdict(
                    status="success",
                    evidence=(
                        f"{evidence.benchmark} reports task success.",
                        f"Task: {evidence.task_id}",
                    ),
                )
            return EvaluatorVerdict(
                status="failure",
                evidence=(f"Task: {evidence.task_id}",),
                failure_reason=(
                    "The simulation episode ended before its success condition "
                    "was satisfied."
                ),
            )
        return EvaluatorVerdict(
            status="success",
            evidence=(
                f"{evidence.benchmark} accepted the discrete step.",
                f"Task: {evidence.task_id}",
            ),
        )


def action_chunk_tool(
    *,
    name: str,
    description: str,
    input_schema: Mapping[str, Any],
    post_condition: str,
    policy: SimulationActionPolicy,
    max_actions: int | None = None,
) -> SimulationToolSpec:
    """Build one primitive tool from a policy that yields low-level actions."""
    if max_actions is not None and max_actions < 1:
        raise ValueError("max_actions must be positive when provided")

    def execute(
        episode: SimulationEpisode,
        arguments: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        count = 0
        last_transition: SimulationTransition | None = None
        try:
            for action in policy(episode, arguments):
                if max_actions is not None and count >= max_actions:
                    break
                last_transition = episode.step(action)
                count += 1
                if (
                    last_transition.task_success
                    or last_transition.terminated
                    or last_transition.truncated
                ):
                    break
        except (ValueError, RuntimeError) as exc:
            return {
                "success": False,
                "reason": str(exc),
                "kind": "simulation_step_error",
                "actions_executed": count,
            }

        if count == 0:
            return {
                "success": False,
                "reason": "The simulation policy produced no actions.",
                "kind": "empty_action_chunk",
            }
        assert last_transition is not None
        return {
            "success": True,
            "observation": f"Executed {count} simulator action(s).",
            "actions_executed": count,
            "reward": last_transition.reward,
            "task_success": last_transition.task_success,
            "terminated": last_transition.terminated,
            "truncated": last_transition.truncated,
        }

    return SimulationToolSpec(
        name=name,
        description=description,
        input_schema=input_schema,
        executor=execute,
        post_condition=post_condition,
    )


_RESERVED_DISCRETE_RESULT_KEYS = frozenset(
    {
        "action",
        "actions_executed",
        "episode_over",
        "error",
        "evaluation",
        "evaluator_verdict",
        "executed_arguments",
        "image_url",
        "images",
        "kind",
        "observation",
        "proposed_arguments",
        "reason",
        "reward",
        "run_id",
        "status",
        "success",
        "task_success",
        "terminated",
        "truncated",
        "visual_outputs",
    }
)


def discrete_action_tool(
    *,
    name: str,
    description: str,
    allowed_actions: Iterable[str],
    post_condition: str,
    action_field: str = "action",
    expose_task_success: bool = False,
    public_info_keys: Iterable[str] = (),
) -> SimulationToolSpec:
    """Build one primitive tool for discrete single-step simulator benchmarks.

    Suitable for navigation and discrete-action environments such as LHPR-VLN
    and SuperNav. ``expose_task_success`` defaults to ``False`` so the
    model-visible Tool Result does not leak goal-arrival feedback, while
    :class:`SimulationRuntime` still captures ``episode.last_transition`` for
    out-of-band evaluation. Reserved Tool Result protocol keys cannot be
    overwritten via ``public_info_keys``.
    """
    normalized_field = str(action_field or "").strip()
    if not normalized_field:
        raise ValueError("action_field must not be empty")
    normalized_actions = tuple(
        dict.fromkeys(
            str(item).strip() for item in allowed_actions if str(item).strip()
        )
    )
    if not normalized_actions:
        raise ValueError("allowed_actions must contain at least one action name")
    allowed_set = frozenset(normalized_actions)
    public_keys = tuple(
        dict.fromkeys(str(key).strip() for key in public_info_keys if str(key).strip())
    )
    reserved_overlap = sorted(set(public_keys) & _RESERVED_DISCRETE_RESULT_KEYS)
    if reserved_overlap:
        raise ValueError(
            "public_info_keys cannot include reserved Tool Result keys: "
            + ", ".join(reserved_overlap)
        )

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            normalized_field: {
                "type": "string",
                "enum": list(normalized_actions),
            }
        },
        "required": [normalized_field],
        "additionalProperties": False,
    }

    def execute(
        episode: SimulationEpisode,
        arguments: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        raw_action = arguments.get(normalized_field)
        if not isinstance(raw_action, str) or raw_action not in allowed_set:
            return {
                "success": False,
                "reason": (
                    f"Unsupported action {raw_action!r}. "
                    f"Expected one of: {', '.join(normalized_actions)}."
                ),
                "kind": "invalid_action",
            }
        try:
            transition = episode.step(raw_action)
        except (ValueError, RuntimeError) as exc:
            return {
                "success": False,
                "reason": str(exc),
                "kind": "simulation_step_error",
                "action": raw_action,
                "actions_executed": 0,
            }
        episode_over = bool(transition.terminated or transition.truncated)
        result: dict[str, Any] = {
            "success": True,
            "observation": (
                f"Executed discrete action {raw_action!r}."
                + (" Episode ended." if episode_over else "")
            ),
            "action": raw_action,
            "actions_executed": 1,
            "terminated": transition.terminated,
            "truncated": transition.truncated,
            "episode_over": episode_over,
        }
        if expose_task_success:
            result["task_success"] = transition.task_success
            if transition.reward is not None:
                result["reward"] = transition.reward
        for key in public_keys:
            if key in transition.info:
                result[key] = transition.info[key]
        return result

    return SimulationToolSpec(
        name=name,
        description=description,
        input_schema=input_schema,
        executor=execute,
        post_condition=post_condition,
    )


__all__ = [
    "DiscreteStepEvaluator",
    "SimulationActionPolicy",
    "SimulationEpisode",
    "SimulationObservationProjector",
    "SimulationRunEvidence",
    "SimulationRuntime",
    "SimulationTaskEvaluator",
    "SimulationToolExecutor",
    "SimulationToolSpec",
    "SimulationTransition",
    "action_chunk_tool",
    "discrete_action_tool",
]
