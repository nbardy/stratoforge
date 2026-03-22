from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal


Objective = Literal["instant_crash", "hold_down", "rebound_window", "carry"]
PathModel = Literal["terminal", "linear_path", "multi_step"]


def _parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


@dataclass(frozen=True)
class ThesisBranch:
    label: str
    horizon_days: int
    move_pct: float
    probability: float
    path_model: PathModel = "terminal"
    vol_shift: float = 0.0
    skew_shift: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ThesisBranch":
        return cls(
            label=str(payload["label"]),
            horizon_days=int(payload["horizon_days"]),
            move_pct=float(payload["move_pct"]),
            probability=float(payload["probability"]),
            path_model=payload.get("path_model", "terminal"),
            vol_shift=float(payload.get("vol_shift", 0.0)),
            skew_shift=float(payload.get("skew_shift", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "horizon_days": self.horizon_days,
            "move_pct": self.move_pct,
            "probability": self.probability,
            "path_model": self.path_model,
            "vol_shift": self.vol_shift,
            "skew_shift": self.skew_shift,
        }


@dataclass(frozen=True)
class ConstraintRules:
    max_debit: float | None = None
    max_margin: float | None = None
    min_open_interest: int = 50
    min_volume: int = 10
    max_bid_ask_pct: float = 0.15
    min_dte: int = 1
    max_dte: int = 120
    max_expiries_per_branch: int = 3
    max_anchors_per_branch: int = 6
    max_width_patterns_per_family: int = 6
    max_term_patterns_per_family: int = 4
    max_pre_score_candidates_per_family: int = 250
    required_pnl_at: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ConstraintRules":
        if payload is None:
            return cls()
        return cls(
            max_debit=float(payload["max_debit"]) if payload.get("max_debit") is not None else None,
            max_margin=float(payload["max_margin"]) if payload.get("max_margin") is not None else None,
            min_open_interest=int(payload.get("min_open_interest", 50)),
            min_volume=int(payload.get("min_volume", 10)),
            max_bid_ask_pct=float(payload.get("max_bid_ask_pct", 0.15)),
            min_dte=int(payload.get("min_dte", 1)),
            max_dte=int(payload.get("max_dte", 120)),
            max_expiries_per_branch=int(payload.get("max_expiries_per_branch", 3)),
            max_anchors_per_branch=int(payload.get("max_anchors_per_branch", 6)),
            max_width_patterns_per_family=int(payload.get("max_width_patterns_per_family", 6)),
            max_term_patterns_per_family=int(payload.get("max_term_patterns_per_family", 4)),
            max_pre_score_candidates_per_family=int(
                payload.get("max_pre_score_candidates_per_family", 250)
            ),
            required_pnl_at={
                str(key): float(value)
                for key, value in payload.get("required_pnl_at", {}).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_debit": self.max_debit,
            "max_margin": self.max_margin,
            "min_open_interest": self.min_open_interest,
            "min_volume": self.min_volume,
            "max_bid_ask_pct": self.max_bid_ask_pct,
            "min_dte": self.min_dte,
            "max_dte": self.max_dte,
            "max_expiries_per_branch": self.max_expiries_per_branch,
            "max_anchors_per_branch": self.max_anchors_per_branch,
            "max_width_patterns_per_family": self.max_width_patterns_per_family,
            "max_term_patterns_per_family": self.max_term_patterns_per_family,
            "max_pre_score_candidates_per_family": self.max_pre_score_candidates_per_family,
            "required_pnl_at": dict(self.required_pnl_at),
        }


@dataclass(frozen=True)
class ThesisSchema:
    symbol: str
    asof_date: date
    spot: float
    objective: Objective
    branches: tuple[ThesisBranch, ...]
    constraints: ConstraintRules = field(default_factory=ConstraintRules)
    allowed_families: tuple[str, ...] | None = None
    notes: tuple[str, ...] = ()

    def target_price(self, branch: ThesisBranch) -> float:
        return self.spot * (1.0 + branch.move_pct)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ThesisSchema":
        allowed = payload.get("allowed_families")
        notes = payload.get("notes", [])
        return cls(
            symbol=str(payload["symbol"]).upper(),
            asof_date=_parse_date(payload["asof_date"]),
            spot=float(payload["spot"]),
            objective=payload["objective"],
            branches=tuple(ThesisBranch.from_dict(item) for item in payload["branches"]),
            constraints=ConstraintRules.from_dict(payload.get("constraints")),
            allowed_families=tuple(allowed) if allowed else None,
            notes=tuple(str(note) for note in notes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "asof_date": self.asof_date.isoformat(),
            "spot": self.spot,
            "objective": self.objective,
            "branches": [branch.to_dict() for branch in self.branches],
            "constraints": self.constraints.to_dict(),
            "allowed_families": list(self.allowed_families) if self.allowed_families else None,
            "notes": list(self.notes),
        }
