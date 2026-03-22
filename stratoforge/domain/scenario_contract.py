from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


PathModel = Literal["terminal", "linear_path", "multi_step"]


@dataclass(frozen=True)
class ScenarioNode:
    label: str
    horizon_days: int
    probability: float
    spot_move_pct: float
    vol_shift: float = 0.0
    skew_shift: float = 0.0
    path_model: PathModel = "terminal"


@dataclass(frozen=True)
class ScenarioTensorContract:
    contract_axis: str = "contract_id"
    scenario_axis: str = "scenario_label"
    required_fields: tuple[str, ...] = (
        "model_value",
        "intrinsic_value",
        "pnl_from_mid",
        "model_dispersion",
    )
    path_model: PathModel = "terminal"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScorerContract:
    hard_constraints: tuple[str, ...] = ()
    penalty_fields: tuple[str, ...] = (
        "slippage_penalty",
        "assignment_penalty",
        "model_uncertainty_penalty",
        "concentration_penalty",
    )
    result_fields: tuple[str, ...] = (
        "expected_value",
        "return_on_capital",
        "max_loss",
        "probability_of_loss",
        "expected_shortfall",
    )
    notes: tuple[str, ...] = field(default_factory=tuple)
