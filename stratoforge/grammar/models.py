from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Right = Literal["C", "P"]
PathModel = Literal["terminal", "linear_path", "multi_step"]


@dataclass(frozen=True)
class ExpiryTopology:
    mode: Literal["same_expiry", "front_back", "double_front_back"]
    term_patterns: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class StrikeTopology:
    mode: Literal[
        "single",
        "vertical",
        "straddle",
        "strangle",
        "fly_symmetric",
        "fly_broken",
        "condor",
        "calendar_same",
        "diagonal_shift",
    ]
    width_patterns: tuple[tuple[int, ...], ...]
    direction: Literal["up", "down", "around"] = "around"


@dataclass(frozen=True)
class StrategyGrammar:
    family_id: str
    kernel: str
    rights_patterns: tuple[tuple[Right, ...], ...]
    qty_patterns: tuple[tuple[int, ...], ...]
    expiry_topology: ExpiryTopology
    strike_topologies: tuple[StrikeTopology, ...]
    anchor_sources: tuple[str, ...]
    path_model_required: PathModel
    notes: tuple[str, ...] = field(default_factory=tuple)
