"""Optional benchmark adapters and read-only adapter registry."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from thea_simulation.adapters.behavior1k import (
    Behavior1KEpisode,
    project_behavior1k_observation,
)
from thea_simulation.adapters.lhpr_vln import (
    LHPR_VLN_ACTIONS,
    LhprVlnEpisode,
    project_lhpr_vln_observation,
)
from thea_simulation.adapters.libero import (
    LiberoEpisode,
    project_libero_observation,
)
from thea_simulation.adapters.robocasa import (
    RoboCasaEpisode,
    project_robocasa_observation,
)
from thea_simulation.adapters.robotwin import (
    RoboTwinEpisode,
    project_robotwin_observation,
)
from thea_simulation.adapters.supernav import (
    SUPERNAV_ACTIONS,
    SuperNavEpisode,
    project_supernav_observation,
)
from thea_simulation.runtime import SimulationObservationProjector


@dataclass(frozen=True, slots=True)
class BenchmarkAdapterSpec:
    """Metadata describing one public benchmark adapter."""

    name: str
    episode_cls: type[Any]
    observation_projector: SimulationObservationProjector
    control_mode: Literal["continuous", "discrete"]
    default_actions: tuple[str, ...] = ()


BENCHMARK_ADAPTERS = MappingProxyType(
    {
        "libero": BenchmarkAdapterSpec(
            name="libero",
            episode_cls=LiberoEpisode,
            observation_projector=project_libero_observation,
            control_mode="continuous",
        ),
        "robotwin": BenchmarkAdapterSpec(
            name="robotwin",
            episode_cls=RoboTwinEpisode,
            observation_projector=project_robotwin_observation,
            control_mode="continuous",
        ),
        "robocasa": BenchmarkAdapterSpec(
            name="robocasa",
            episode_cls=RoboCasaEpisode,
            observation_projector=project_robocasa_observation,
            control_mode="continuous",
        ),
        "behavior1k": BenchmarkAdapterSpec(
            name="behavior1k",
            episode_cls=Behavior1KEpisode,
            observation_projector=project_behavior1k_observation,
            control_mode="continuous",
        ),
        "lhpr_vln": BenchmarkAdapterSpec(
            name="lhpr_vln",
            episode_cls=LhprVlnEpisode,
            observation_projector=project_lhpr_vln_observation,
            control_mode="discrete",
            default_actions=LHPR_VLN_ACTIONS,
        ),
        "supernav": BenchmarkAdapterSpec(
            name="supernav",
            episode_cls=SuperNavEpisode,
            observation_projector=project_supernav_observation,
            control_mode="discrete",
            default_actions=SUPERNAV_ACTIONS,
        ),
    }
)


def get_benchmark_adapter(name: str) -> BenchmarkAdapterSpec:
    """Look up a registered benchmark adapter by canonical name."""
    normalized = str(name or "").strip().lower().replace("-", "_")
    if normalized not in BENCHMARK_ADAPTERS:
        available = ", ".join(sorted(BENCHMARK_ADAPTERS))
        raise ValueError(
            f"Unknown simulation benchmark {name!r}. Available: {available}"
        )
    return BENCHMARK_ADAPTERS[normalized]


__all__ = [
    "BENCHMARK_ADAPTERS",
    "LHPR_VLN_ACTIONS",
    "SUPERNAV_ACTIONS",
    "Behavior1KEpisode",
    "BenchmarkAdapterSpec",
    "LhprVlnEpisode",
    "LiberoEpisode",
    "RoboCasaEpisode",
    "RoboTwinEpisode",
    "SuperNavEpisode",
    "get_benchmark_adapter",
    "project_behavior1k_observation",
    "project_lhpr_vln_observation",
    "project_libero_observation",
    "project_robocasa_observation",
    "project_robotwin_observation",
    "project_supernav_observation",
]
