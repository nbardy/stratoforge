from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

from stratoforge.v2.contracts import ContractSnapshot, ForecastBranch, StratoforgeRunRequest


@dataclass(frozen=True)
class BranchUniverse:
    branch: ForecastBranch
    target_spot: float
    same_expiries: tuple[date, ...]
    expiry_pairs: tuple[tuple[date, date], ...]
    strikes: tuple[float, ...]
    contract_ids: tuple[str, ...]


@dataclass(frozen=True)
class V2Universe:
    contracts: tuple[ContractSnapshot, ...]
    by_id: dict[str, ContractSnapshot]
    by_key: dict[tuple[date, float, str], ContractSnapshot]
    expiries: tuple[date, ...]
    strikes_by_expiry: dict[date, tuple[float, ...]]
    branch_universes: tuple[BranchUniverse, ...]
    rejected_contract_count: int


def _quote_is_usable(contract: ContractSnapshot, request: StratoforgeRunRequest) -> bool:
    quote = contract.quote
    if quote.mid is None or quote.mid <= 0:
        return False
    if request.constraints.max_bid_ask_pct is not None:
        if quote.bid is None or quote.ask is None or quote.bid <= 0 or quote.ask <= 0:
            return False
        spread_pct = max(quote.ask - quote.bid, 0.0) / max(quote.mid, 1e-9)
        if spread_pct > request.constraints.max_bid_ask_pct:
            return False
    if quote.open_interest is not None and quote.open_interest < request.constraints.min_open_interest:
        return False
    if quote.volume is not None and quote.volume < request.constraints.min_volume:
        return False
    return True


def _nearest_index(values: tuple[float, ...], target: float) -> int:
    idx = bisect_left(values, target)
    if idx <= 0:
        return 0
    if idx >= len(values):
        return len(values) - 1
    left = values[idx - 1]
    right = values[idx]
    return idx - 1 if abs(left - target) <= abs(right - target) else idx


def _select_strikes(values: Iterable[float], anchors: tuple[float, ...], extra: int, window_pct: float) -> tuple[float, ...]:
    strikes = tuple(sorted(set(values)))
    if not strikes:
        return ()
    selected: set[float] = set()
    for anchor in anchors:
        idx = _nearest_index(strikes, anchor)
        lo = max(0, idx - extra)
        hi = min(len(strikes), idx + extra + 1)
        selected.update(strikes[lo:hi])
        lower = anchor * (1.0 - window_pct)
        upper = anchor * (1.0 + window_pct)
        selected.update(strike for strike in strikes if lower <= strike <= upper)
    return tuple(sorted(selected))


def _select_expiries_for_branch(
    *,
    asof_date: date,
    branch: ForecastBranch,
    expiries: tuple[date, ...],
    count: int,
) -> tuple[date, ...]:
    target_date = asof_date + timedelta(days=branch.horizon_days)
    idx = bisect_left(expiries, target_date)
    radius = max(count, 1)
    lo = max(0, idx - radius)
    hi = min(len(expiries), idx + radius + 1)
    candidates = [
        expiry
        for expiry in expiries[lo:hi]
        if expiry > asof_date
    ]
    candidates.sort(key=lambda expiry: (abs((expiry - target_date).days), expiry))
    return tuple(sorted(candidates[:count]))


def _select_expiry_pairs_for_branch(
    *,
    asof_date: date,
    branch: ForecastBranch,
    expiries: tuple[date, ...],
    count: int,
) -> tuple[tuple[date, date], ...]:
    target_date = asof_date + timedelta(days=branch.horizon_days)
    front = [
        expiry
        for expiry in expiries
        if asof_date < expiry <= target_date
    ][-count:]
    back = [
        expiry
        for expiry in expiries
        if expiry >= target_date
    ][:count]
    if not front:
        front = list(expiries[:1])
    if not back:
        back = list(expiries[-count:])

    pairs: list[tuple[date, date]] = []
    for front_expiry in front:
        for back_expiry in back:
            if front_expiry < back_expiry:
                pairs.append((front_expiry, back_expiry))
    pairs.sort(key=lambda pair: (abs((pair[0] - target_date).days) + abs((pair[1] - target_date).days), pair))
    return tuple(pairs[:count])


def build_universe(request: StratoforgeRunRequest) -> V2Universe:
    asof_date = request.context.asof_date or request.market_snapshot.asof_time.date()
    min_dte = request.universe_policy.min_dte
    max_dte = request.universe_policy.max_dte

    usable: list[ContractSnapshot] = []
    rejected_count = 0
    for contract in request.market_snapshot.contracts:
        dte = (contract.instrument.expiry - asof_date).days
        if dte < min_dte or dte > max_dte or not _quote_is_usable(contract, request):
            rejected_count += 1
            continue
        usable.append(contract)

    by_id = {contract.contract_id: contract for contract in usable}
    by_key = {
        (contract.instrument.expiry, contract.instrument.strike, contract.instrument.right): contract
        for contract in usable
    }
    strikes_by_expiry_raw: dict[date, set[float]] = defaultdict(set)
    for contract in usable:
        strikes_by_expiry_raw[contract.instrument.expiry].add(contract.instrument.strike)
    strikes_by_expiry = {
        expiry: tuple(sorted(strikes))
        for expiry, strikes in strikes_by_expiry_raw.items()
    }
    expiries = tuple(sorted(strikes_by_expiry))
    all_strikes = tuple(sorted({contract.instrument.strike for contract in usable}))

    branch_universes: list[BranchUniverse] = []
    for branch in request.forecast.branches:
        target_spot = request.market_snapshot.spot * (1.0 + branch.spot_return)
        same_expiries = _select_expiries_for_branch(
            asof_date=asof_date,
            branch=branch,
            expiries=expiries,
            count=request.universe_policy.expiries_per_branch,
        )
        expiry_pairs = _select_expiry_pairs_for_branch(
            asof_date=asof_date,
            branch=branch,
            expiries=expiries,
            count=request.universe_policy.front_back_pairs_per_branch,
        )
        strikes = _select_strikes(
            all_strikes,
            anchors=(request.market_snapshot.spot, target_spot),
            extra=request.universe_policy.extra_strikes_per_anchor,
            window_pct=request.universe_policy.strike_window_pct,
        )
        expiry_set = set(same_expiries)
        for front, back in expiry_pairs:
            expiry_set.add(front)
            expiry_set.add(back)
        strike_set = set(strikes)
        contract_ids = tuple(
            contract.contract_id
            for contract in usable
            if contract.instrument.expiry in expiry_set and contract.instrument.strike in strike_set
        )
        branch_universes.append(
            BranchUniverse(
                branch=branch,
                target_spot=target_spot,
                same_expiries=same_expiries,
                expiry_pairs=expiry_pairs,
                strikes=strikes,
                contract_ids=contract_ids,
            )
        )

    return V2Universe(
        contracts=tuple(usable),
        by_id=by_id,
        by_key=by_key,
        expiries=expiries,
        strikes_by_expiry=strikes_by_expiry,
        branch_universes=tuple(branch_universes),
        rejected_contract_count=rejected_count,
    )
