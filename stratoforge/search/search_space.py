from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, timedelta

from stratoforge.domain.contracts import ChainIndex
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.search.validators import is_liquid


@dataclass(frozen=True)
class AnchorBucket:
    source: str
    label: str
    anchor_price: float
    strikes: tuple[float, ...]


@dataclass(frozen=True)
class SearchSpace:
    expiries: tuple[date, ...]
    expiry_pairs: tuple[tuple[date, date], ...]
    strike_pool: tuple[float, ...]
    anchor_prices: dict[str, float]
    branch_buckets: dict[str, tuple[float, ...]]
    target_prices: dict[str, float]
    anchor_buckets: dict[str, tuple[AnchorBucket, ...]]

    def to_dict(self) -> dict[str, object]:
        return {
            "expiries": [expiry.isoformat() for expiry in self.expiries],
            "expiry_pairs": [
                [front.isoformat(), back.isoformat()]
                for front, back in self.expiry_pairs
            ],
            "strike_pool": list(self.strike_pool),
            "anchor_prices": dict(self.anchor_prices),
            "branch_buckets": {
                label: list(strikes)
                for label, strikes in self.branch_buckets.items()
            },
            "target_prices": dict(self.target_prices),
            "anchor_buckets": {
                source: [
                    {
                        "label": bucket.label,
                        "anchor_price": bucket.anchor_price,
                        "strikes": list(bucket.strikes),
                    }
                    for bucket in buckets
                ]
                for source, buckets in self.anchor_buckets.items()
            },
        }


OBJECTIVE_OFFSETS = {
    "instant_crash": {
        "spot": (-5, -4, -3, -2, -1, 0, 1, 2),
        "up": (-2, -1, 0, 1, 2, 3),
        "down": (-8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3),
    },
    "hold_down": {
        "spot": (-4, -3, -2, -1, 0, 1, 2, 3),
        "up": (-2, -1, 0, 1, 2, 3, 4),
        "down": (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3),
    },
    "rebound_window": {
        "spot": (-3, -2, -1, 0, 1, 2, 3),
        "up": (-2, -1, 0, 1, 2, 3, 4, 5, 6),
        "down": (-4, -3, -2, -1, 0, 1, 2),
    },
    "carry": {
        "spot": (-4, -3, -2, -1, 0, 1, 2, 3, 4),
        "up": (-3, -2, -1, 0, 1, 2, 3, 4),
        "down": (-4, -3, -2, -1, 0, 1, 2, 3),
    },
}


def thesis_target_prices(thesis: ThesisSchema) -> dict[str, float]:
    out = {"spot": thesis.spot}
    for branch in thesis.branches:
        out[branch.label] = thesis.target_price(branch)
    return out


def _nearest_index(sorted_values: list[float], value: float) -> int:
    idx = bisect_left(sorted_values, value)
    if idx <= 0:
        return 0
    if idx >= len(sorted_values):
        return len(sorted_values) - 1
    left = sorted_values[idx - 1]
    right = sorted_values[idx]
    return idx - 1 if abs(left - value) <= abs(right - value) else idx


def _expand_by_offsets(strikes: list[float], anchor: float, offsets: tuple[int, ...]) -> tuple[float, ...]:
    if not strikes:
        return ()
    anchor_idx = _nearest_index(strikes, anchor)
    out: list[float] = []
    for offset in offsets:
        idx = anchor_idx + offset
        if 0 <= idx < len(strikes):
            out.append(strikes[idx])
    return tuple(sorted(set(out)))


def select_candidate_expiries(thesis: ThesisSchema, available_expiries: list[date]) -> tuple[tuple[date, ...], tuple[tuple[date, date], ...]]:
    expiries = [
        expiry
        for expiry in sorted(set(available_expiries))
        if thesis.constraints.min_dte <= (expiry - thesis.asof_date).days <= thesis.constraints.max_dte
    ]
    if not expiries:
        return (), ()

    same_expiries: set[date] = set()
    expiry_pairs: set[tuple[date, date]] = set()
    per_branch_cap = max(1, thesis.constraints.max_expiries_per_branch)

    for branch in thesis.branches:
        target_date = thesis.asof_date + timedelta(days=branch.horizon_days)
        idx = bisect_left(expiries, target_date)

        lo = max(0, idx - 1)
        hi = min(len(expiries), lo + per_branch_cap)
        for expiry in expiries[lo:hi]:
            same_expiries.add(expiry)

        front_candidates = [expiry for expiry in expiries[max(0, idx - 2): idx + 1] if expiry <= target_date]
        back_candidates = [expiry for expiry in expiries[idx: min(len(expiries), idx + 3)] if expiry >= target_date]

        if not front_candidates and idx > 0:
            front_candidates = [expiries[idx - 1]]
        if not back_candidates:
            back_candidates = [expiries[min(idx, len(expiries) - 1)]]

        for front in front_candidates[:per_branch_cap]:
            for back in back_candidates[:per_branch_cap]:
                if front < back:
                    spread_days = (back - front).days
                    if 2 <= spread_days <= thesis.constraints.max_dte:
                        expiry_pairs.add((front, back))

    if not same_expiries:
        same_expiries.add(expiries[0])
    return tuple(sorted(same_expiries)), tuple(sorted(expiry_pairs))


def select_candidate_strikes(
    thesis: ThesisSchema,
    available_strikes: list[float],
) -> tuple[tuple[float, ...], dict[str, tuple[float, ...]], dict[str, float]]:
    strikes = sorted(set(available_strikes))
    if not strikes:
        return (), {}, {}

    target_prices = thesis_target_prices(thesis)
    offsets = OBJECTIVE_OFFSETS[thesis.objective]
    pool: set[float] = set()
    buckets: dict[str, tuple[float, ...]] = {}

    spot_bucket = _expand_by_offsets(strikes, thesis.spot, offsets["spot"])
    buckets["spot"] = spot_bucket
    pool.update(spot_bucket)

    for branch in thesis.branches:
        direction = "up" if branch.move_pct >= 0 else "down"
        raw_bucket = _expand_by_offsets(strikes, target_prices[branch.label], offsets[direction])
        bucket = raw_bucket[: thesis.constraints.max_anchors_per_branch]
        buckets[branch.label] = bucket
        pool.update(bucket)

    return tuple(sorted(pool)), buckets, target_prices


def _build_anchor_buckets(thesis: ThesisSchema, branch_buckets: dict[str, tuple[float, ...]], target_prices: dict[str, float]) -> dict[str, tuple[AnchorBucket, ...]]:
    spot_bucket = AnchorBucket(
        source="spot",
        label="spot",
        anchor_price=thesis.spot,
        strikes=branch_buckets.get("spot", ()),
    )

    up: list[AnchorBucket] = []
    down: list[AnchorBucket] = []
    all_branch: list[AnchorBucket] = []
    for branch in thesis.branches:
        bucket = AnchorBucket(
            source="branch",
            label=branch.label,
            anchor_price=target_prices[branch.label],
            strikes=branch_buckets.get(branch.label, ()),
        )
        all_branch.append(bucket)
        if branch.move_pct >= 0:
            up.append(bucket)
        else:
            down.append(bucket)

    return {
        "spot": (spot_bucket,),
        "up_branches": tuple(up),
        "down_branches": tuple(down),
        "all_branches": tuple(all_branch),
    }


def build_search_space(thesis: ThesisSchema, full_chain: ChainIndex) -> SearchSpace:
    expiries, expiry_pairs = select_candidate_expiries(thesis, full_chain.expiries)

    all_relevant_strikes: set[float] = set()
    for expiry in expiries:
        all_relevant_strikes.update(full_chain.strikes_for_expiry(expiry))
    for front, back in expiry_pairs:
        all_relevant_strikes.update(full_chain.strikes_for_expiry(front))
        all_relevant_strikes.update(full_chain.strikes_for_expiry(back))

    strike_pool, branch_buckets, target_prices = select_candidate_strikes(
        thesis,
        sorted(all_relevant_strikes),
    )
    anchor_buckets = _build_anchor_buckets(thesis, branch_buckets, target_prices)

    return SearchSpace(
        expiries=expiries,
        expiry_pairs=expiry_pairs,
        strike_pool=strike_pool,
        anchor_prices=thesis_target_prices(thesis),
        branch_buckets=branch_buckets,
        target_prices=target_prices,
        anchor_buckets=anchor_buckets,
    )


def build_relevant_subchain(thesis: ThesisSchema, full_chain: ChainIndex, search_space: SearchSpace) -> ChainIndex:
    filtered = []
    expiry_set = set(search_space.expiries)
    for front, back in search_space.expiry_pairs:
        expiry_set.add(front)
        expiry_set.add(back)

    strike_set = set(search_space.strike_pool)
    for expiry in expiry_set:
        for strike in strike_set:
            for right in ("C", "P"):
                contract = full_chain.get(expiry, strike, right)
                if contract is None:
                    continue
                if is_liquid(contract, thesis.constraints):
                    filtered.append(contract)
    return ChainIndex(filtered)
