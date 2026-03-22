from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal


Action = Literal["BUY", "SELL"]
EntryStyle = Literal["debit", "credit", "either", "unknown"]
PathModel = Literal["terminal", "linear_path", "multi_step"]
AssignmentRisk = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class PotentialLeg:
    action: Action
    right: Literal["C", "P"]
    expiry: date
    strike: float
    qty: int
    multiplier: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "right": self.right,
            "expiry": self.expiry.isoformat(),
            "strike": self.strike,
            "qty": self.qty,
            "multiplier": self.multiplier,
        }


@dataclass(frozen=True)
class PotentialSetup:
    family: str
    kernel: str
    name: str
    legs: tuple[PotentialLeg, ...]
    entry_style: EntryStyle
    path_model_required: PathModel
    assignment_risk: AssignmentRisk
    canonical_id: str
    estimated_net_debit: float
    anchor_source: str
    anchor_label: str
    anchor_price: float
    thesis_tags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "kernel": self.kernel,
            "name": self.name,
            "legs": [leg.to_dict() for leg in self.legs],
            "entry_style": self.entry_style,
            "path_model_required": self.path_model_required,
            "assignment_risk": self.assignment_risk,
            "canonical_id": self.canonical_id,
            "estimated_net_debit": self.estimated_net_debit,
            "anchor_source": self.anchor_source,
            "anchor_label": self.anchor_label,
            "anchor_price": self.anchor_price,
            "thesis_tags": list(self.thesis_tags),
            "notes": list(self.notes),
        }
