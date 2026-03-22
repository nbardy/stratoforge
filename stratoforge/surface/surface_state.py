from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True)
class SSVIParameters:
    rho: float
    eta: float
    lam: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rho": self.rho,
            "eta": self.eta,
            "lam": self.lam,
        }


@dataclass(frozen=True)
class SSVIQuote:
    expiry: date
    time_to_expiry: float
    strike: float
    right: str
    forward: float
    log_moneyness: float
    total_variance: float
    iv: float
    market_price: float
    bid_ask_pct: float
    open_interest: int
    volume: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "expiry": self.expiry.isoformat(),
            "time_to_expiry": self.time_to_expiry,
            "strike": self.strike,
            "right": self.right,
            "forward": self.forward,
            "log_moneyness": self.log_moneyness,
            "total_variance": self.total_variance,
            "iv": self.iv,
            "market_price": self.market_price,
            "bid_ask_pct": self.bid_ask_pct,
            "open_interest": self.open_interest,
            "volume": self.volume,
        }


@dataclass(frozen=True)
class SSVISliceState:
    expiry: date
    time_to_expiry: float
    forward: float
    theta: float
    atm_iv: float
    quote_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "expiry": self.expiry.isoformat(),
            "time_to_expiry": self.time_to_expiry,
            "forward": self.forward,
            "theta": self.theta,
            "atm_iv": self.atm_iv,
            "quote_count": self.quote_count,
        }


@dataclass(frozen=True)
class SSVISurfaceState:
    symbol: str
    asof_date: date
    parameters: SSVIParameters
    slices: tuple[SSVISliceState, ...]

    def theta_by_expiry(self) -> dict[date, float]:
        return {slice_state.expiry: slice_state.theta for slice_state in self.slices}

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "asof_date": self.asof_date.isoformat(),
            "parameters": self.parameters.to_dict(),
            "slices": [slice_state.to_dict() for slice_state in self.slices],
        }
