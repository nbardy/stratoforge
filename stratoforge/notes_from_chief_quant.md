Yes — this is the generator layer I’d build.

The cleanest approach is:

1. **Thesis → search space**
   Pick relevant expiries and strikes once.

2. **Family registry → candidate emitters**
   Each family emits normalized `PotentialSetup` objects.

3. **Common scorer**
   Everything downstream sees the same setup shape.

Below is a **practical starter design** with:

* a good first set of strategy families
* a thesis-to-expiry function
* a thesis-to-strike function
* representative generators that produce concrete BUY/SELL legs

---

## 1) Strategy families I would support first

I’d split them into **terminal-scoreable** and **multi-step-required**.

### Terminal / same-expiry families

These are the easiest V1 families because they reuse the contract scenario tensor directly at terminal nodes.

* `long_call`
* `long_put`
* `bull_call_vertical`
* `bear_put_vertical`
* `bull_put_vertical`
* `bear_call_vertical`
* `long_call_butterfly`
* `long_put_butterfly`
* `broken_wing_put_butterfly`
* `broken_wing_call_butterfly`
* `put_backspread`
* `call_backspread`
* `put_ratio_spread`
* `call_ratio_spread`
* `long_straddle`
* `short_straddle`
* `long_strangle`
* `short_strangle`
* `iron_condor`
* `iron_butterfly`
* `put_ladder`
* `call_ladder`

### Multi-step / term-structure families

These need front/back expiry handling and should be marked as requiring non-terminal path evaluation.

* `call_calendar`
* `put_calendar`
* `call_diagonal`
* `put_diagonal`
* `double_calendar`
* `double_diagonal`

### Optional stock-leg families

Only add these after the pure-options pipeline is stable.

* `covered_call`
* `protective_put`
* `collar`
* `fence`

That is already enough to support your “30 families without chaos” goal.

---

## 2) Core types

```python
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Iterable, Literal, Optional

Right = Literal["C", "P"]
Action = Literal["BUY", "SELL"]
EntryStyle = Literal["debit", "credit", "either"]
PathModel = Literal["terminal", "multi_step"]
Objective = Literal["instant_crash", "hold_down", "rebound_window", "carry"]


@dataclass(frozen=True)
class ThesisBranch:
    label: str
    horizon_days: int
    move_pct: float
    probability: float
    path_style: PathModel = "terminal"
    vol_shift: float = 0.0
    skew_shift: float = 0.0


@dataclass(frozen=True)
class ConstraintRules:
    max_debit: Optional[float] = None
    max_margin: Optional[float] = None
    min_open_interest: int = 50
    min_volume: int = 10
    max_bid_ask_pct: float = 0.15
    min_dte: int = 1
    max_dte: int = 60


@dataclass(frozen=True)
class ThesisSchema:
    symbol: str
    asof_date: date
    spot: float
    objective: Objective
    branches: tuple[ThesisBranch, ...]
    constraints: ConstraintRules = ConstraintRules()
    allowed_families: Optional[tuple[str, ...]] = None

    def target_price(self, branch: ThesisBranch) -> float:
        return self.spot * (1.0 + branch.move_pct)


@dataclass(frozen=True)
class OptionContract:
    symbol: str
    expiry: date
    strike: float
    right: Right
    bid: float
    ask: float
    mid: float
    open_interest: int = 0
    volume: int = 0
    iv: Optional[float] = None
    delta: Optional[float] = None

    @property
    def bid_ask_pct(self) -> float:
        if self.mid <= 0:
            return 1.0
        return (self.ask - self.bid) / self.mid


@dataclass(frozen=True)
class PotentialLeg:
    action: Action
    right: Right
    expiry: date
    strike: float
    qty: int


@dataclass(frozen=True)
class PotentialSetup:
    family: str
    name: str
    legs: tuple[PotentialLeg, ...]
    entry_style: EntryStyle
    path_model_required: PathModel
    assignment_risk: Literal["low", "medium", "high"]
    thesis_tags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilySpec:
    family_id: str
    human_name: str
    min_legs: int
    max_legs: int
    entry_style: EntryStyle
    assignment_risk: Literal["low", "medium", "high"]
    early_exercise_material: bool
    path_model_required: PathModel
    stock_allowed: bool
    generator: Callable[["ThesisSchema", "ChainIndex", "SearchSpace"], list[PotentialSetup]]


@dataclass
class SearchSpace:
    expiries: list[date]
    expiry_pairs: list[tuple[date, date]]
    strike_pool: list[float]
    anchor_prices: dict[str, float]
    branch_buckets: dict[str, list[float]]
    target_prices: dict[str, float]
```

---

## 3) Chain index and liquidity filter

```python
class ChainIndex:
    def __init__(self, contracts: Iterable[OptionContract]):
        self.by_key: dict[tuple[date, float, Right], OptionContract] = {}
        self.strikes_by_expiry: dict[date, list[float]] = defaultdict(list)
        self.expiries: list[date] = []

        tmp = defaultdict(set)
        expiries = set()

        for c in contracts:
            self.by_key[(c.expiry, c.strike, c.right)] = c
            tmp[c.expiry].add(c.strike)
            expiries.add(c.expiry)

        self.expiries = sorted(expiries)
        self.strikes_by_expiry = {e: sorted(v) for e, v in tmp.items()}

    def get(self, expiry: date, strike: float, right: Right) -> Optional[OptionContract]:
        return self.by_key.get((expiry, strike, right))

    def strikes_for_expiry(self, expiry: date) -> list[float]:
        return self.strikes_by_expiry.get(expiry, [])


def is_liquid(c: OptionContract, rules: ConstraintRules) -> bool:
    return (
        c.open_interest >= rules.min_open_interest
        and c.volume >= rules.min_volume
        and c.bid_ask_pct <= rules.max_bid_ask_pct
    )
```

---

## 4) Objective-to-family defaults

This is where the thesis controls relevance instead of letting every family brute-force everything.

```python
OBJECTIVE_TO_FAMILIES: dict[Objective, tuple[str, ...]] = {
    "instant_crash": (
        "long_put",
        "bear_put_vertical",
        "put_backspread",
        "put_ladder",
        "broken_wing_put_butterfly",
        "put_calendar",
        "put_diagonal",
        "long_strangle",
    ),
    "hold_down": (
        "bear_put_vertical",
        "long_put_butterfly",
        "broken_wing_put_butterfly",
        "put_ratio_spread",
        "iron_condor",
        "iron_butterfly",
        "put_calendar",
        "put_diagonal",
    ),
    "rebound_window": (
        "long_call",
        "bull_call_vertical",
        "call_backspread",
        "long_call_butterfly",
        "call_calendar",
        "call_diagonal",
        "long_strangle",
    ),
    "carry": (
        "iron_condor",
        "iron_butterfly",
        "short_strangle",
        "short_straddle",
        "call_calendar",
        "put_calendar",
        "double_calendar",
        "double_diagonal",
    ),
}
```

---

## 5) Thesis → target prices

This makes the strike logic branch-centered.

```python
def thesis_target_prices(thesis: ThesisSchema) -> dict[str, float]:
    out = {"spot": thesis.spot}
    for b in thesis.branches:
        out[b.label] = thesis.target_price(b)
    return out
```

---

## 6) Thesis → candidate expiries

This is the date selector I’d actually use.

The rule is:

* for each branch horizon, find the nearest expiry
* also include one shorter and one longer anchor
* for calendar/diagonal families, build front/back pairs around the branch horizon

```python
def select_candidate_expiries(
    thesis: ThesisSchema,
    available_expiries: list[date],
    shorter_anchors: int = 1,
    longer_anchors: int = 1,
) -> tuple[list[date], list[tuple[date, date]]]:
    expiries = sorted(
        e for e in set(available_expiries)
        if thesis.constraints.min_dte <= (e - thesis.asof_date).days <= thesis.constraints.max_dte
    )
    if not expiries:
        return [], []

    same_expiries: set[date] = set()
    expiry_pairs: set[tuple[date, date]] = set()

    for branch in thesis.branches:
        target_date = thesis.asof_date + timedelta(days=branch.horizon_days)
        idx = bisect_left(expiries, target_date)

        lo = max(0, idx - shorter_anchors)
        hi = min(len(expiries), idx + longer_anchors + 1)
        local = expiries[lo:hi]

        for e in local:
            same_expiries.add(e)

        # front/back pairs for calendars and diagonals
        front_candidates = [e for e in expiries[max(0, idx - 2): idx + 1] if e <= target_date]
        back_candidates  = [e for e in expiries[idx: min(len(expiries), idx + 3)] if e >= target_date]

        if not front_candidates and idx > 0:
            front_candidates = [expiries[idx - 1]]
        if not back_candidates and idx < len(expiries):
            back_candidates = [expiries[min(idx, len(expiries) - 1)]]

        for front in front_candidates:
            for back in back_candidates:
                if front < back:
                    spread_days = (back - front).days
                    if 2 <= spread_days <= 45:
                        expiry_pairs.add((front, back))

    if not same_expiries:
        same_expiries.add(expiries[0])

    return sorted(same_expiries), sorted(expiry_pairs)
```

---

## 7) Thesis → candidate strikes

This is the key part. Do **not** brute force the full chain first.

Use **spot + branch landing prices** as anchors, then pull neighboring strikes around them.

```python
def nearest_index(sorted_values: list[float], x: float) -> int:
    if not sorted_values:
        raise ValueError("empty strike list")
    idx = bisect_left(sorted_values, x)
    if idx == 0:
        return 0
    if idx == len(sorted_values):
        return len(sorted_values) - 1
    left = sorted_values[idx - 1]
    right = sorted_values[idx]
    return idx - 1 if abs(left - x) <= abs(right - x) else idx


def expand_by_offsets(strikes: list[float], anchor: float, offsets: Iterable[int]) -> list[float]:
    idx = nearest_index(strikes, anchor)
    out = []
    for off in offsets:
        j = idx + off
        if 0 <= j < len(strikes):
            out.append(strikes[j])
    return sorted(set(out))


OBJECTIVE_OFFSETS = {
    "instant_crash": {
        "spot": (-5, -4, -3, -2, -1, 0, 1, 2),
        "up":   (-2, -1, 0, 1, 2, 3),
        "down": (-8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3),
    },
    "hold_down": {
        "spot": (-4, -3, -2, -1, 0, 1, 2, 3),
        "up":   (-2, -1, 0, 1, 2, 3, 4),
        "down": (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3),
    },
    "rebound_window": {
        "spot": (-3, -2, -1, 0, 1, 2, 3),
        "up":   (-2, -1, 0, 1, 2, 3, 4, 5, 6),
        "down": (-4, -3, -2, -1, 0, 1, 2),
    },
    "carry": {
        "spot": (-4, -3, -2, -1, 0, 1, 2, 3, 4),
        "up":   (-3, -2, -1, 0, 1, 2, 3, 4),
        "down": (-4, -3, -2, -1, 0, 1, 2, 3),
    },
}


def select_candidate_strikes(
    thesis: ThesisSchema,
    available_strikes: list[float],
) -> tuple[list[float], dict[str, list[float]], dict[str, float]]:
    strikes = sorted(set(available_strikes))
    if not strikes:
        return [], {}, {}

    target_prices = thesis_target_prices(thesis)
    offsets_cfg = OBJECTIVE_OFFSETS[thesis.objective]

    pool: set[float] = set()
    buckets: dict[str, list[float]] = {}

    # spot bucket
    spot_bucket = expand_by_offsets(strikes, thesis.spot, offsets_cfg["spot"])
    buckets["spot"] = spot_bucket
    pool.update(spot_bucket)

    for branch in thesis.branches:
        label = branch.label
        target = target_prices[label]
        mode = "up" if branch.move_pct >= 0 else "down"
        bucket = expand_by_offsets(strikes, target, offsets_cfg[mode])
        buckets[label] = bucket
        pool.update(bucket)

    return sorted(pool), buckets, target_prices
```

---

## 8) Shared search-space builder

This is the bridge between thesis and family generators.

```python
def build_search_space(thesis: ThesisSchema, full_chain: ChainIndex) -> SearchSpace:
    expiries, expiry_pairs = select_candidate_expiries(thesis, full_chain.expiries)

    all_relevant_strikes = set()
    for e in expiries:
        all_relevant_strikes.update(full_chain.strikes_for_expiry(e))
    for front, back in expiry_pairs:
        all_relevant_strikes.update(full_chain.strikes_for_expiry(front))
        all_relevant_strikes.update(full_chain.strikes_for_expiry(back))

    strike_pool, branch_buckets, target_prices = select_candidate_strikes(
        thesis,
        sorted(all_relevant_strikes),
    )

    return SearchSpace(
        expiries=expiries,
        expiry_pairs=expiry_pairs,
        strike_pool=strike_pool,
        anchor_prices=thesis_target_prices(thesis),
        branch_buckets=branch_buckets,
        target_prices=target_prices,
    )


def build_relevant_subchain(
    thesis: ThesisSchema,
    full_chain: ChainIndex,
    search_space: SearchSpace,
) -> ChainIndex:
    filtered: list[OptionContract] = []

    expiry_set = set(search_space.expiries)
    for front, back in search_space.expiry_pairs:
        expiry_set.add(front)
        expiry_set.add(back)

    strike_set = set(search_space.strike_pool)

    for expiry in expiry_set:
        for strike in strike_set:
            for right in ("C", "P"):
                c = full_chain.get(expiry, strike, right)
                if c is not None and is_liquid(c, thesis.constraints):
                    filtered.append(c)

    return ChainIndex(filtered)
```

---

## 9) Helpers for family generators

```python
def nth_lower_strike(strikes: list[float], strike: float, n: int) -> Optional[float]:
    idx = strikes.index(strike)
    j = idx - n
    return strikes[j] if 0 <= j < len(strikes) else None


def nth_higher_strike(strikes: list[float], strike: float, n: int) -> Optional[float]:
    idx = strikes.index(strike)
    j = idx + n
    return strikes[j] if 0 <= j < len(strikes) else None


def setup_name(symbol: str, family: str, legs: tuple[PotentialLeg, ...]) -> str:
    leg_parts = [
        f"{leg.action} {leg.qty} {leg.right} {leg.expiry.isoformat()} {leg.strike:g}"
        for leg in legs
    ]
    return f"{symbol} {family} | " + " / ".join(leg_parts)


def rough_entry_mid(subchain: ChainIndex, legs: tuple[PotentialLeg, ...]) -> Optional[float]:
    total = 0.0
    for leg in legs:
        c = subchain.get(leg.expiry, leg.strike, leg.right)
        if c is None:
            return None
        sign = 1.0 if leg.action == "BUY" else -1.0
        total += sign * leg.qty * c.mid
    return total * 100.0  # per 1-lot contract multiplier


def passes_budget(thesis: ThesisSchema, subchain: ChainIndex, legs: tuple[PotentialLeg, ...]) -> bool:
    if thesis.constraints.max_debit is None:
        return True
    entry = rough_entry_mid(subchain, legs)
    if entry is None:
        return False
    return entry <= thesis.constraints.max_debit


def dedupe_setups(setups: list[PotentialSetup]) -> list[PotentialSetup]:
    seen = set()
    out = []
    for s in setups:
        key = (
            s.family,
            tuple((leg.action, leg.right, leg.expiry, leg.strike, leg.qty) for leg in s.legs),
        )
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out
```

---

## 10) Representative family generators

These are enough to define the pattern for the whole registry.

### A) Bear put vertical

```python
def gen_bear_put_verticals(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []

    relevant_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for expiry in space.expiries:
        strikes = [k for k in subchain.strikes_for_expiry(expiry) if k in space.strike_pool]
        if len(strikes) < 2:
            continue

        width_steps = (1, 2, 3, 4)

        for label in relevant_labels:
            for k_long in space.branch_buckets.get(label, []):
                if k_long not in strikes:
                    continue

                for w in width_steps:
                    k_short = nth_lower_strike(strikes, k_long, w)
                    if k_short is None:
                        continue

                    legs = (
                        PotentialLeg("BUY", "P", expiry, k_long, 1),
                        PotentialLeg("SELL", "P", expiry, k_short, 1),
                    )
                    if not passes_budget(thesis, subchain, legs):
                        continue

                    out.append(PotentialSetup(
                        family="bear_put_vertical",
                        name=setup_name(thesis.symbol, "bear_put_vertical", legs),
                        legs=legs,
                        entry_style="debit",
                        path_model_required="terminal",
                        assignment_risk="low",
                        thesis_tags=(label,),
                    ))

    return dedupe_setups(out)
```

### B) Broken-wing put butterfly

This is especially relevant for your downside convexity / mild-up break-even style theses.

```python
def gen_broken_wing_put_butterflies(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []

    relevant_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for expiry in space.expiries:
        strikes = [k for k in subchain.strikes_for_expiry(expiry) if k in space.strike_pool]
        if len(strikes) < 3:
            continue

        for label in relevant_labels:
            mids = [k for k in space.branch_buckets.get(label, []) if k in strikes]
            for k_mid in mids:
                # broken wing: upper width smaller than lower width
                for upper_w in (1, 2):
                    k_upper = nth_higher_strike(strikes, k_mid, upper_w)
                    if k_upper is None:
                        continue

                    for lower_w in (upper_w + 1, upper_w + 2, upper_w + 3):
                        k_lower = nth_lower_strike(strikes, k_mid, lower_w)
                        if k_lower is None:
                            continue

                        legs = (
                            PotentialLeg("BUY",  "P", expiry, k_upper, 1),
                            PotentialLeg("SELL", "P", expiry, k_mid,   2),
                            PotentialLeg("BUY",  "P", expiry, k_lower, 1),
                        )
                        if not passes_budget(thesis, subchain, legs):
                            continue

                        out.append(PotentialSetup(
                            family="broken_wing_put_butterfly",
                            name=setup_name(thesis.symbol, "broken_wing_put_butterfly", legs),
                            legs=legs,
                            entry_style="either",
                            path_model_required="terminal",
                            assignment_risk="medium",
                            thesis_tags=(label,),
                        ))

    return dedupe_setups(out)
```

### C) Put backspread

```python
def gen_put_backspreads(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []
    relevant_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for expiry in space.expiries:
        strikes = [k for k in subchain.strikes_for_expiry(expiry) if k in space.strike_pool]
        if len(strikes) < 3:
            continue

        for label in relevant_labels:
            anchors = [k for k in space.branch_buckets.get(label, []) if k in strikes]
            for k_short in anchors:
                for lower_w in (1, 2, 3, 4):
                    k_long = nth_lower_strike(strikes, k_short, lower_w)
                    if k_long is None:
                        continue

                    legs = (
                        PotentialLeg("SELL", "P", expiry, k_short, 1),
                        PotentialLeg("BUY",  "P", expiry, k_long,  2),
                    )
                    if not passes_budget(thesis, subchain, legs):
                        continue

                    out.append(PotentialSetup(
                        family="put_backspread",
                        name=setup_name(thesis.symbol, "put_backspread", legs),
                        legs=legs,
                        entry_style="either",
                        path_model_required="terminal",
                        assignment_risk="medium",
                        thesis_tags=(label,),
                    ))

    return dedupe_setups(out)
```

### D) Iron condor

```python
def gen_iron_condors(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []

    up_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct >= 0]
    down_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for expiry in space.expiries:
        strikes = [k for k in subchain.strikes_for_expiry(expiry) if k in space.strike_pool]
        if len(strikes) < 4:
            continue

        short_put_candidates = sorted({
            k for label in down_labels for k in space.branch_buckets.get(label, [])
            if k in strikes and k <= thesis.spot
        })
        short_call_candidates = sorted({
            k for label in up_labels for k in space.branch_buckets.get(label, [])
            if k in strikes and k >= thesis.spot
        })

        for k_sp in short_put_candidates:
            for put_wing in (1, 2, 3):
                k_lp = nth_lower_strike(strikes, k_sp, put_wing)
                if k_lp is None:
                    continue

                for k_sc in short_call_candidates:
                    if k_sc <= k_sp:
                        continue

                    for call_wing in (1, 2, 3):
                        k_lc = nth_higher_strike(strikes, k_sc, call_wing)
                        if k_lc is None:
                            continue

                        legs = (
                            PotentialLeg("BUY",  "P", expiry, k_lp, 1),
                            PotentialLeg("SELL", "P", expiry, k_sp, 1),
                            PotentialLeg("SELL", "C", expiry, k_sc, 1),
                            PotentialLeg("BUY",  "C", expiry, k_lc, 1),
                        )

                        out.append(PotentialSetup(
                            family="iron_condor",
                            name=setup_name(thesis.symbol, "iron_condor", legs),
                            legs=legs,
                            entry_style="credit",
                            path_model_required="terminal",
                            assignment_risk="medium",
                            thesis_tags=("range",),
                        ))

    return dedupe_setups(out)
```

### E) Put calendar

```python
def gen_put_calendars(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []
    relevant_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for front, back in space.expiry_pairs:
        front_strikes = set(subchain.strikes_for_expiry(front))
        back_strikes = set(subchain.strikes_for_expiry(back))
        common = sorted((front_strikes & back_strikes) & set(space.strike_pool))
        if not common:
            continue

        for label in relevant_labels:
            for k in space.branch_buckets.get(label, []):
                if k not in common:
                    continue

                legs = (
                    PotentialLeg("SELL", "P", front, k, 1),
                    PotentialLeg("BUY",  "P", back,  k, 1),
                )
                if not passes_budget(thesis, subchain, legs):
                    continue

                out.append(PotentialSetup(
                    family="put_calendar",
                    name=setup_name(thesis.symbol, "put_calendar", legs),
                    legs=legs,
                    entry_style="debit",
                    path_model_required="multi_step",
                    assignment_risk="medium",
                    thesis_tags=(label,),
                    notes=("calendar requires front/back decay and IV path awareness",),
                ))

    return dedupe_setups(out)
```

### F) Put diagonal

```python
def gen_put_diagonals(
    thesis: ThesisSchema,
    subchain: ChainIndex,
    space: SearchSpace,
) -> list[PotentialSetup]:
    out: list[PotentialSetup] = []
    relevant_labels = ["spot"] + [b.label for b in thesis.branches if b.move_pct <= 0]

    for front, back in space.expiry_pairs:
        front_strikes = [k for k in subchain.strikes_for_expiry(front) if k in space.strike_pool]
        back_strikes = [k for k in subchain.strikes_for_expiry(back) if k in space.strike_pool]
        if not front_strikes or not back_strikes:
            continue

        commonish = sorted(set(front_strikes) & set(back_strikes))
        if not commonish:
            continue

        for label in relevant_labels:
            for k_short in space.branch_buckets.get(label, []):
                if k_short not in commonish:
                    continue

                for back_w in (0, 1, 2):
                    k_long = nth_higher_strike(back_strikes, k_short, back_w)
                    if k_long is None:
                        continue

                    legs = (
                        PotentialLeg("SELL", "P", front, k_short, 1),
                        PotentialLeg("BUY",  "P", back,  k_long,  1),
                    )
                    if not passes_budget(thesis, subchain, legs):
                        continue

                    out.append(PotentialSetup(
                        family="put_diagonal",
                        name=setup_name(thesis.symbol, "put_diagonal", legs),
                        legs=legs,
                        entry_style="debit",
                        path_model_required="multi_step",
                        assignment_risk="medium",
                        thesis_tags=(label,),
                        notes=("diagonal requires path-dependent scoring, not just expiry payoff",),
                    ))

    return dedupe_setups(out)
```

---

## 11) Family registry

```python
FAMILY_REGISTRY: dict[str, FamilySpec] = {
    "bear_put_vertical": FamilySpec(
        family_id="bear_put_vertical",
        human_name="Bear Put Vertical",
        min_legs=2,
        max_legs=2,
        entry_style="debit",
        assignment_risk="low",
        early_exercise_material=False,
        path_model_required="terminal",
        stock_allowed=False,
        generator=gen_bear_put_verticals,
    ),
    "broken_wing_put_butterfly": FamilySpec(
        family_id="broken_wing_put_butterfly",
        human_name="Broken Wing Put Butterfly",
        min_legs=3,
        max_legs=3,
        entry_style="either",
        assignment_risk="medium",
        early_exercise_material=True,
        path_model_required="terminal",
        stock_allowed=False,
        generator=gen_broken_wing_put_butterflies,
    ),
    "put_backspread": FamilySpec(
        family_id="put_backspread",
        human_name="Put Backspread",
        min_legs=2,
        max_legs=2,
        entry_style="either",
        assignment_risk="medium",
        early_exercise_material=True,
        path_model_required="terminal",
        stock_allowed=False,
        generator=gen_put_backspreads,
    ),
    "iron_condor": FamilySpec(
        family_id="iron_condor",
        human_name="Iron Condor",
        min_legs=4,
        max_legs=4,
        entry_style="credit",
        assignment_risk="medium",
        early_exercise_material=True,
        path_model_required="terminal",
        stock_allowed=False,
        generator=gen_iron_condors,
    ),
    "put_calendar": FamilySpec(
        family_id="put_calendar",
        human_name="Put Calendar",
        min_legs=2,
        max_legs=2,
        entry_style="debit",
        assignment_risk="medium",
        early_exercise_material=True,
        path_model_required="multi_step",
        stock_allowed=False,
        generator=gen_put_calendars,
    ),
    "put_diagonal": FamilySpec(
        family_id="put_diagonal",
        human_name="Put Diagonal",
        min_legs=2,
        max_legs=2,
        entry_style="debit",
        assignment_risk="medium",
        early_exercise_material=True,
        path_model_required="multi_step",
        stock_allowed=False,
        generator=gen_put_diagonals,
    ),
}
```

You would add the rest the same way.

---

## 12) Thesis → all candidate setups

```python
def active_family_ids(thesis: ThesisSchema) -> list[str]:
    defaults = list(OBJECTIVE_TO_FAMILIES[thesis.objective])
    if thesis.allowed_families is None:
        return [f for f in defaults if f in FAMILY_REGISTRY]
    allowed = set(thesis.allowed_families)
    return [f for f in defaults if f in allowed and f in FAMILY_REGISTRY]


def generate_potential_setups(
    thesis: ThesisSchema,
    full_chain: ChainIndex,
) -> list[PotentialSetup]:
    search_space = build_search_space(thesis, full_chain)
    subchain = build_relevant_subchain(thesis, full_chain, search_space)

    setups: list[PotentialSetup] = []
    for family_id in active_family_ids(thesis):
        spec = FAMILY_REGISTRY[family_id]
        setups.extend(spec.generator(thesis, subchain, search_space))

    return dedupe_setups(setups)
```

---

## 13) What this gives you in practice

If the thesis is something like:

* symbol = `SPY`
* spot = `668`
* objective = `hold_down`
* branches:

  * `mild_up`: +2% in 4 days
  * `flatish`: 0% in 4 days
  * `mild_down`: -2% in 4 days
  * `crash`: -6% in 4 days

then the system will naturally:

### Dates

Pull expiries around:

* same-week expiry near day 4
* one shorter/longer anchor if liquid
* front/back pairs around that 4-day window for calendars/diagonals

### Strikes

Center buckets around:

* spot ≈ 668
* +2% target ≈ 681
* -2% target ≈ 655
* -6% target ≈ 628

So you stop scanning irrelevant 590/750 trash unless the objective implies a tail.

### Example emitted candidates

You’d see things like:

* `BUY 1 P 670 / SELL 1 P 655`
* `BUY 1 P 670 / SELL 2 P 660 / BUY 1 P 635`
* `SELL 1 P 660 / BUY 2 P 645`
* `SELL front 660P / BUY back 660P`
* `SELL front 655P / BUY back 660P`

Those are exactly the normalized one-lot templates your scorer wants.

---

## 14) The design choice I’d push hardest

I would make **strike/date generation branch-bucketed**, not raw-contract-first.

Meaning:

* build buckets like `spot`, `mild_up`, `mild_down`, `crash`
* let families pull from those buckets
* only widen search if candidate count is too low

That keeps the search:

* interpretable
* thesis-consistent
* much faster than raw-chain enumeration

---

## 15) What I’d do next

The next layer after this is a **family-agnostic scorer** that consumes the same `PotentialSetup` type and reuses the precomputed contract scenario tensor:

* `entry_debit`
* branch PnLs
* EV
* return on capital
* max loss
* `PnL(+2%) >= 0`
* `PnL(-6%) >= 0`
* assignment penalty
* liquidity penalty
* model disagreement penalty

That is where this whole design starts compounding.

If you want, I’ll turn this into a tighter **production-grade Python module layout** next, with `families/`, `registry.py`, `search_space.py`, and `scorer.py`.

Yes — for **your system**, I would support the full 30.

The thing I would *not* do is build **30 bespoke generators**. That’s where things get messy.

The right design is:

* **30 user-facing named families**
* backed by about **8–10 structural generator kernels**
* plus **parameter lattices** for:

  * quantity ratios
  * strike spacing ratios
  * expiry/DTE ratios
  * anchor selection from the thesis

That gets you the full breadth **without** special-case chaos.

---

## The key distinction

There are really **three levels** here:

### 1. Named family

What the human sees:

* put backspread
* iron condor
* put diagonal
* broken-wing butterfly

### 2. Structural kernel

What the engine actually implements:

* 2-leg same-expiry ordered
* 3-leg same-expiry ordered
* 4-leg same-expiry mixed-right
* 2-leg dual-expiry same-right
* 4-leg dual-expiry paired

### 3. Parameter surface

What creates the actual breadth:

* `1:-1` vs `1:-2` vs `-1:2`
* symmetric wing vs broken wing
* same strike vs shifted strike
* front/back DTE ratio near branch horizon
* anchor around spot vs mild-down target vs crash target

That’s where the “other combos” live.

So: **yes to full 30**, but implemented as a **grammar**, not a zoo.

---

# The 30 core pure-options families I’d put in the registry

These are the ones I’d support in the first serious version.

## Singles

1. `long_call`
2. `long_put`

## Verticals

3. `bull_call_vertical`
4. `bear_call_vertical`
5. `bull_put_vertical`
6. `bear_put_vertical`

## Vol structures

7. `long_straddle`
8. `short_straddle`
9. `long_strangle`
10. `short_strangle`

## Butterflies

11. `call_butterfly`
12. `put_butterfly`
13. `broken_wing_call_butterfly`
14. `broken_wing_put_butterfly`

## Condors / iron structures

15. `call_condor`
16. `put_condor`
17. `iron_condor`
18. `iron_butterfly`

## Ratios

19. `call_ratio_spread`
20. `put_ratio_spread`
21. `call_backspread`
22. `put_backspread`

## Ladders

23. `call_ladder`
24. `put_ladder`

## Term structure

25. `call_calendar`
26. `put_calendar`
27. `call_diagonal`
28. `put_diagonal`
29. `double_calendar`
30. `double_diagonal`

That’s a very strong core surface.

Then I’d add a **phase 2** bucket for stock/rates/borrow-sensitive families:

* covered call
* protective put
* collar
* fence / seagull
* jade lizard
* conversion / reverse conversion
* box spread / jelly roll

Those are real, but they need a bit more machinery around stock legs, borrow, carry, dividends, and early exercise.

---

# Why I didn’t say “just hardcode all 30”

Because many of those 30 are really the **same engine shape**.

For example:

* `bull_call_vertical`, `bear_put_vertical`, `bull_put_vertical`, `bear_call_vertical`
  are all the same **2-leg ordered kernel**, with different rights and buy/sell directions.

* `call_butterfly`, `put_butterfly`, `broken_wing_call_butterfly`, `broken_wing_put_butterfly`
  are all the same **3-leg ordered kernel**, with different rights and wing width rules.

* `call_calendar`, `put_calendar`, `call_diagonal`, `put_diagonal`
  are all the same **2-leg dual-expiry kernel**, with different strike offset rules.

* `iron_condor` and `iron_butterfly`
  are both **4-leg same-expiry mixed-right kernels**, with different center and wing constraints.

So the engine should not think in “30 random snowflakes.”
It should think in **few kernels + many parameterizations**.

---

# The real answer to “isn’t there other combos?”

Yes. Absolutely.

And those should be represented as **parameter families**, not all as separate named strategies.

For example:

## Quantity ratio lattice

You’ll want small, curated ratio choices.

```python
QTY_PATTERNS = {
    "single": [(1,)],
    "vertical": [(1, -1)],
    "ratio_spread": [(1, -2), (1, -3)],
    "backspread": [(-1, 2), (-1, 3)],
    "fly": [(1, -2, 1)],
    "condor": [(1, -1, -1, 1)],
    "calendar": [(-1, 1)],
    "double_calendar": [(-1, -1, 1, 1)],
}
```

That already gives you a lot of expressive power.

---

## Strike spacing / width ratios

This is where “different setup and price ratios” belong.

```python
STRIKE_WIDTHS = {
    "vertical": [(1,), (2,), (3,), (4,)],
    "strangle_offsets": [(-2, +2), (-3, +3), (-4, +4)],
    "fly_symmetric": [(1, 1), (2, 2), (3, 3)],
    "fly_broken": [(1, 2), (1, 3), (2, 3), (2, 4)],
    "condor": [(1, 1), (1, 2), (2, 2), (2, 3)],
    "diagonal_shift": [(-2,), (-1,), (0,), (1,), (2,)],
}
```

Those numbers are in **strike steps**, not dollars.
The chain tells you what one step is.

This is exactly how you capture:

* narrow vs wide flies
* symmetric vs broken-wing
* close vs far crash tails
* centered vs shifted diagonals

---

## Expiry / DTE ratio lattice

This is the date side of the same idea.

```python
TERM_PATTERNS = {
    "same_expiry": [(1.0,)],
    "calendar_pairs": [
        (0.5, 1.0),   # front ~ half horizon, back ~ full horizon
        (1.0, 2.0),   # front ~ horizon, back ~ 2x horizon
        (1.0, 3.0),
    ],
    "double_calendar_pairs": [
        (0.5, 1.5),
        (1.0, 2.0),
    ],
}
```

If a thesis branch says `horizon_days = 4`, then:

* a `(1.0, 2.0)` pair means roughly:

  * front expiry near 4 DTE
  * back expiry near 8 DTE

You then snap to the nearest real liquid expiries.

That gives you the **date ratio search** you were asking for.

---

# So what should the engine actually do?

I’d move from “family-specific hardcoded generator” to a more general **strategy grammar**.

## Family spec

```python
from dataclasses import dataclass
from typing import Literal

Right = Literal["C", "P"]
PathModel = Literal["terminal", "multi_step"]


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
    anchor_sources: tuple[str, ...]   # spot, up_branches, down_branches, all_branches
    path_model_required: PathModel
```

This is the abstraction that lets you support the full 30 cleanly.

---

# Example: broken-wing put butterfly

```python
BROKEN_WING_PUT_FLY = StrategyGrammar(
    family_id="broken_wing_put_butterfly",
    kernel="three_leg_same_expiry",
    rights_patterns=(("P", "P", "P"),),
    qty_patterns=((1, -2, 1),),
    expiry_topology=ExpiryTopology(
        mode="same_expiry",
        term_patterns=((1.0,),),
    ),
    strike_topologies=(
        StrikeTopology(
            mode="fly_broken",
            width_patterns=((1, 2), (1, 3), (2, 3), (2, 4)),
            direction="down",
        ),
    ),
    anchor_sources=("spot", "down_branches"),
    path_model_required="terminal",
)
```

This single grammar emits many concrete flies around the thesis.

---

# Example: put diagonal

```python
PUT_DIAGONAL = StrategyGrammar(
    family_id="put_diagonal",
    kernel="two_leg_dual_expiry",
    rights_patterns=(("P", "P"),),
    qty_patterns=((-1, 1),),
    expiry_topology=ExpiryTopology(
        mode="front_back",
        term_patterns=((0.5, 1.0), (1.0, 2.0), (1.0, 3.0)),
    ),
    strike_topologies=(
        StrikeTopology(
            mode="diagonal_shift",
            width_patterns=((-2,), (-1,), (0,), (1,), (2,)),
            direction="down",
        ),
    ),
    anchor_sources=("spot", "down_branches"),
    path_model_required="multi_step",
)
```

That covers:

* same strike calendars
* shifted diagonals
* shorter/longer back month pairings

---

# The generic generator function

This is the core function you want.

```python
def generate_candidates_from_grammar(
    thesis,
    chain_index,
    search_space,
    grammar: StrategyGrammar,
):
    candidates = []

    anchors = pick_anchor_buckets(
        thesis=thesis,
        search_space=search_space,
        anchor_sources=grammar.anchor_sources,
    )

    expiry_assignments = enumerate_expiry_assignments(
        thesis=thesis,
        available_expiries=search_space.expiries,
        expiry_pairs=search_space.expiry_pairs,
        expiry_topology=grammar.expiry_topology,
    )

    strike_assignments = enumerate_strike_assignments(
        anchors=anchors,
        chain_index=chain_index,
        strike_topologies=grammar.strike_topologies,
    )

    for rights in grammar.rights_patterns:
        for qtys in grammar.qty_patterns:
            for expiry_map in expiry_assignments:
                for strike_map in strike_assignments:
                    legs = materialize_legs(
                        family_id=grammar.family_id,
                        kernel=grammar.kernel,
                        rights=rights,
                        qtys=qtys,
                        expiry_map=expiry_map,
                        strike_map=strike_map,
                    )

                    if not validate_candidate(legs, chain_index, thesis.constraints):
                        continue

                    candidates.append(
                        PotentialSetup(
                            family=grammar.family_id,
                            name=make_name(thesis.symbol, grammar.family_id, legs),
                            legs=legs,
                            entry_style=infer_entry_style(legs, chain_index),
                            path_model_required=grammar.path_model_required,
                            assignment_risk=infer_assignment_risk(legs),
                            thesis_tags=infer_thesis_tags(legs, thesis, search_space),
                        )
                    )

    return canonicalize_candidates(candidates)
```

That’s the engine.

---

# Why this is safe from combinatorial blow-up

Because you’re **not** doing a raw full-chain cross-product.

You’re still thesis-centered:

* expiries only near thesis horizons
* strikes only near spot and branch landing prices
* only small curated ratio patterns
* only small curated wing-width patterns
* only small curated DTE ratio patterns

So instead of “millions of nonsense combos,” you get something like:

* 4–8 relevant expiries
* 4–10 anchor buckets
* 2–5 width patterns
* 1–3 ratio patterns per family

That makes full-30 search very doable.

And because your expensive object is the **contract scenario tensor**, once that tensor exists, adding more valid setups is relatively cheap.

---

# What I would actually do in your system

I’d build it in three layers.

## Layer 1: 30 core named families

This is your human-facing registry.

## Layer 2: 8–10 generator kernels

This is your implementation layer.

Examples:

* `single_leg_same_expiry`
* `two_leg_same_expiry_ordered`
* `two_leg_same_expiry_mixed_right`
* `three_leg_same_expiry_ordered`
* `four_leg_same_expiry_ordered`
* `four_leg_same_expiry_mixed_right`
* `two_leg_dual_expiry_same_strike`
* `two_leg_dual_expiry_shifted_strike`
* `four_leg_dual_expiry_paired`

## Layer 3: parameter surfaces

This is where you search:

* qty ratios
* strike widths
* broken-wing asymmetry
* term ratios
* strike shifts relative to branch targets

That’s the scalable version.

---

# My recommendation

For **your engine**, yes:

* support the **full 30**
* plus allow **parameterized variants** inside each family
* and later add a small **custom-combo lane** for “unnamed but valid” structures

I would not stop at a tiny subset.

I would stop at:

* **30 core named pure-options families**
* with parameter surfaces
* and a later phase for stock/carry/arbitrage families

That’s the right balance between breadth, speed, and interpretability.

If you want, next I’ll turn this into a **concrete Python registry file** with all 30 families declared against the grammar, so you can plug it into your `PotentialSetup` pipeline directly.

