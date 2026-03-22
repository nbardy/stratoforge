from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Literal


Right = Literal["C", "P"]


def _parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


@dataclass(frozen=True)
class OptionContract:
    symbol: str
    expiry: date
    strike: float
    right: Right
    bid: float
    ask: float
    mid: float
    last: float = 0.0
    open_interest: int = 0
    volume: int = 0
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    quote_ts: str | None = None
    multiplier: int = 100
    exchange: str = "SMART"
    local_symbol: str | None = None
    exercise_style: str = "american"
    settlement_style: str = "physical"
    underlying_price: float | None = None

    @property
    def bid_ask_pct(self) -> float:
        if self.mid <= 0:
            return float("inf")
        return max(self.ask - self.bid, 0.0) / self.mid

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OptionContract":
        mid = payload.get("mid")
        bid = float(payload.get("bid", 0.0))
        ask = float(payload.get("ask", 0.0))
        if mid is None:
            mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else float(payload.get("last", 0.0))
        return cls(
            symbol=str(payload["symbol"]).upper(),
            expiry=_parse_date(payload["expiry"]),
            strike=float(payload["strike"]),
            right=str(payload["right"]).upper(),
            bid=bid,
            ask=ask,
            mid=float(mid),
            last=float(payload.get("last", 0.0)),
            open_interest=int(payload.get("open_interest", 0)),
            volume=int(payload.get("volume", 0)),
            iv=float(payload["iv"]) if payload.get("iv") is not None else None,
            delta=float(payload["delta"]) if payload.get("delta") is not None else None,
            gamma=float(payload["gamma"]) if payload.get("gamma") is not None else None,
            theta=float(payload["theta"]) if payload.get("theta") is not None else None,
            vega=float(payload["vega"]) if payload.get("vega") is not None else None,
            quote_ts=payload.get("quote_ts"),
            multiplier=int(payload.get("multiplier", 100)),
            exchange=str(payload.get("exchange", "SMART")),
            local_symbol=payload.get("local_symbol"),
            exercise_style=str(payload.get("exercise_style", "american")),
            settlement_style=str(payload.get("settlement_style", "physical")),
            underlying_price=(
                float(payload["underlying_price"])
                if payload.get("underlying_price") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "expiry": self.expiry.isoformat(),
            "strike": self.strike,
            "right": self.right,
            "bid": self.bid,
            "ask": self.ask,
            "mid": self.mid,
            "last": self.last,
            "open_interest": self.open_interest,
            "volume": self.volume,
            "iv": self.iv,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "vega": self.vega,
            "quote_ts": self.quote_ts,
            "multiplier": self.multiplier,
            "exchange": self.exchange,
            "local_symbol": self.local_symbol,
            "exercise_style": self.exercise_style,
            "settlement_style": self.settlement_style,
            "underlying_price": self.underlying_price,
        }


class ChainIndex:
    def __init__(self, contracts: Iterable[OptionContract]):
        self.by_key: dict[tuple[date, float, Right], OptionContract] = {}
        strikes_by_expiry: dict[date, set[float]] = defaultdict(set)
        expiries: set[date] = set()

        for contract in contracts:
            key = (contract.expiry, contract.strike, contract.right)
            self.by_key[key] = contract
            strikes_by_expiry[contract.expiry].add(contract.strike)
            expiries.add(contract.expiry)

        self.expiries: list[date] = sorted(expiries)
        self.strikes_by_expiry: dict[date, list[float]] = {
            expiry: sorted(strikes)
            for expiry, strikes in strikes_by_expiry.items()
        }

    def get(self, expiry: date, strike: float, right: Right) -> OptionContract | None:
        return self.by_key.get((expiry, strike, right))

    def strikes_for_expiry(self, expiry: date) -> list[float]:
        return self.strikes_by_expiry.get(expiry, [])

    def all_contracts(self) -> tuple[OptionContract, ...]:
        return tuple(self.by_key.values())


def load_option_contracts(path: str | Path) -> tuple[OptionContract, ...]:
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_contracts = payload["contracts"] if isinstance(payload, dict) else payload
    return tuple(OptionContract.from_dict(item) for item in raw_contracts)
