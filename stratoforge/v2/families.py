from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from stratoforge.v2.contracts import (
    ContractSnapshot,
    FamilyGenerationDiagnostics,
    StrategyCandidate,
    StrategyLeg,
    StratoforgeRunRequest,
)
from stratoforge.v2.universe import BranchUniverse, V2Universe


@dataclass(frozen=True)
class CandidateGenerationResult:
    candidates: tuple[StrategyCandidate, ...]
    diagnostics: tuple[FamilyGenerationDiagnostics, ...]


DEFAULT_FAMILIES: tuple[str, ...] = (
    "long_call",
    "long_put",
    "bull_call_vertical",
    "bear_put_vertical",
    "bull_put_vertical",
    "bear_call_vertical",
    "call_backspread",
    "put_backspread",
    "call_ratio_spread",
    "put_ratio_spread",
    "long_call_butterfly",
    "long_put_butterfly",
    "broken_wing_call_butterfly",
    "broken_wing_put_butterfly",
    "long_straddle",
    "short_straddle",
    "long_strangle",
    "short_strangle",
    "iron_condor",
    "reverse_iron_condor",
    "iron_butterfly",
    "call_calendar",
    "put_calendar",
    "call_diagonal",
    "put_diagonal",
    "double_calendar",
    "double_diagonal",
    "risk_reversal",
)


def _candidate_id(family: str, legs: tuple[StrategyLeg, ...]) -> str:
    raw = "|".join(
        [
            family,
            *sorted(
                f"{leg.action}:{leg.ratio}:{leg.contract_id or ''}"
                for leg in legs
            ),
        ]
    )
    return f"{family}|{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]}"


def _mid(contract: ContractSnapshot) -> float:
    return float(contract.quote.mid or 0.0)


def _spread_cost(legs: tuple[StrategyLeg, ...], universe: V2Universe) -> float:
    total = 0.0
    for leg in legs:
        if leg.contract_id is None:
            continue
        contract = universe.by_id[leg.contract_id]
        sign = 1.0 if leg.action == "BUY" else -1.0
        total += sign * abs(leg.ratio) * _mid(contract) * contract.instrument.multiplier
    return round(total, 2)


def _spread_widths(legs: tuple[StrategyLeg, ...], universe: V2Universe) -> tuple[float, ...]:
    by_expiry_right: dict[tuple[object, object], list[float]] = {}
    for leg in legs:
        if leg.contract_id is None:
            continue
        contract = universe.by_id[leg.contract_id]
        by_expiry_right.setdefault((contract.instrument.expiry, contract.instrument.right), []).append(
            contract.instrument.strike
        )
    widths = []
    for strikes in by_expiry_right.values():
        if len(strikes) >= 2:
            widths.append((max(strikes) - min(strikes)) * 100.0)
    return tuple(widths)


def _unbounded_loss(legs: tuple[StrategyLeg, ...]) -> bool:
    call_short = sum(abs(leg.ratio) for leg in legs if leg.action == "SELL" and leg.contract_id and "|C|" in leg.contract_id)
    call_long = sum(abs(leg.ratio) for leg in legs if leg.action == "BUY" and leg.contract_id and "|C|" in leg.contract_id)
    put_short = sum(abs(leg.ratio) for leg in legs if leg.action == "SELL" and leg.contract_id and "|P|" in leg.contract_id)
    put_long = sum(abs(leg.ratio) for leg in legs if leg.action == "BUY" and leg.contract_id and "|P|" in leg.contract_id)
    return call_short > call_long or put_short > put_long


def _risk_estimates(family: str, legs: tuple[StrategyLeg, ...], universe: V2Universe) -> tuple[float | None, float | None, bool]:
    debit = _spread_cost(legs, universe)
    unbounded = _unbounded_loss(legs)
    widths = _spread_widths(legs, universe)
    if family.startswith("broken_wing") and widths and not unbounded:
        max_loss = max(max(widths) + min(debit, 0.0), debit, 1.0)
    elif debit > 0:
        max_loss = debit if not unbounded else None
    elif widths and not unbounded:
        max_loss = max(max(widths) + debit, 0.0)
    else:
        max_loss = None
    if family in {"iron_condor", "reverse_iron_condor", "iron_butterfly"} and widths:
        max_loss = max(max(widths) + min(debit, 0.0), 0.0)
        unbounded = False
    margin = max_loss if max_loss is not None else None
    return max_loss, margin, unbounded


def _make_leg(action: str, ratio: int, contract: ContractSnapshot, slot: int) -> StrategyLeg:
    return StrategyLeg(
        leg_id=f"{slot}:{contract.contract_id}",
        leg_type="option",
        action=action,  # type: ignore[arg-type]
        ratio=ratio,
        contract_id=contract.contract_id,
        instrument=contract.instrument,
    )


def _candidate(
    *,
    family: str,
    legs: tuple[StrategyLeg, ...],
    universe: V2Universe,
    branch: BranchUniverse,
    path_model: str = "terminal",
) -> StrategyCandidate:
    debit = _spread_cost(legs, universe)
    max_loss, margin, unbounded = _risk_estimates(family, legs, universe)
    contract_tokens = []
    for leg in legs:
        if leg.contract_id is None:
            continue
        contract = universe.by_id[leg.contract_id]
        contract_tokens.append(
            f"{leg.action[0]}{abs(leg.ratio)}{contract.instrument.right}"
            f"{contract.instrument.expiry.isoformat().replace('-', '')}@{contract.instrument.strike:g}"
        )
    return StrategyCandidate(
        candidate_id=_candidate_id(family, legs),
        family=family,
        structure_name=f"{universe.contracts[0].instrument.symbol if universe.contracts else ''} {family} {' '.join(contract_tokens)}",
        legs=legs,
        generation_source=f"branch:{branch.branch.label}",
        path_model_required=path_model,  # type: ignore[arg-type]
        estimated_debit=debit if debit > 0 else 0.0,
        estimated_credit=abs(debit) if debit < 0 else 0.0,
        estimated_margin=margin,
        max_loss_estimate=max_loss,
        assignment_risk="medium" if any(leg.action == "SELL" for leg in legs) else "low",
        unbounded_loss=unbounded,
        tags=(branch.branch.label,),
    )


def _get(universe: V2Universe, expiry, strike: float, right: str) -> ContractSnapshot | None:
    return universe.by_key.get((expiry, strike, right))


def _same_expiry_strikes(universe: V2Universe, branch: BranchUniverse, expiry) -> tuple[float, ...]:
    branch_strikes = set(branch.strikes)
    return tuple(
        strike
        for strike in universe.strikes_by_expiry.get(expiry, ())
        if strike in branch_strikes
    )


def _add_candidate(
    out: list[StrategyCandidate],
    seen: set[str],
    candidate: StrategyCandidate | None,
) -> None:
    if candidate is None or candidate.candidate_id in seen:
        return
    seen.add(candidate.candidate_id)
    out.append(candidate)


def _single(family: str, right: str, action: str, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        for strike in _same_expiry_strikes(universe, branch, expiry):
            contract = _get(universe, expiry, strike, right)
            if contract is None:
                continue
            legs = (_make_leg(action, 1, contract, 1),)
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _vertical(family: str, right: str, buy_lower: bool, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        for lower, upper in combinations(strikes, 2):
            if strikes.index(upper) - strikes.index(lower) > 6:
                continue
            lower_contract = _get(universe, expiry, lower, right)
            upper_contract = _get(universe, expiry, upper, right)
            if lower_contract is None or upper_contract is None:
                continue
            if buy_lower:
                legs = (_make_leg("BUY", 1, lower_contract, 1), _make_leg("SELL", 1, upper_contract, 2))
            else:
                legs = (_make_leg("BUY", 1, upper_contract, 1), _make_leg("SELL", 1, lower_contract, 2))
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _ratio_or_backspread(
    family: str,
    right: str,
    buy_near: bool,
    buy_ratio: int,
    sell_ratio: int,
    universe: V2Universe,
    branch: BranchUniverse,
) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        index_by_strike = {strike: idx for idx, strike in enumerate(strikes)}
        for lower, upper in combinations(strikes, 2):
            if index_by_strike[upper] - index_by_strike[lower] > 6:
                continue
            near = lower if right == "C" else upper
            far = upper if right == "C" else lower
            near_contract = _get(universe, expiry, near, right)
            far_contract = _get(universe, expiry, far, right)
            if near_contract is None or far_contract is None:
                continue
            if buy_near:
                legs = (
                    _make_leg("BUY", buy_ratio, near_contract, 1),
                    _make_leg("SELL", sell_ratio, far_contract, 2),
                )
            else:
                legs = (
                    _make_leg("SELL", sell_ratio, near_contract, 1),
                    _make_leg("BUY", buy_ratio, far_contract, 2),
                )
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _fly(family: str, right: str, broken: bool, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        for low, mid, high in combinations(strikes, 3):
            if not broken and abs((mid - low) - (high - mid)) > 1e-9:
                continue
            low_contract = _get(universe, expiry, low, right)
            mid_contract = _get(universe, expiry, mid, right)
            high_contract = _get(universe, expiry, high, right)
            if low_contract is None or mid_contract is None or high_contract is None:
                continue
            legs = (
                _make_leg("BUY", 1, low_contract, 1),
                _make_leg("SELL", 2, mid_contract, 2),
                _make_leg("BUY", 1, high_contract, 3),
            )
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _straddle(family: str, action: str, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        for strike in _same_expiry_strikes(universe, branch, expiry):
            call = _get(universe, expiry, strike, "C")
            put = _get(universe, expiry, strike, "P")
            if call is None or put is None:
                continue
            legs = (_make_leg(action, 1, call, 1), _make_leg(action, 1, put, 2))
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _strangle(family: str, action: str, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        for put_strike, call_strike in combinations(strikes, 2):
            put = _get(universe, expiry, put_strike, "P")
            call = _get(universe, expiry, call_strike, "C")
            if put is None or call is None:
                continue
            legs = (_make_leg(action, 1, put, 1), _make_leg(action, 1, call, 2))
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _iron_condor(family: str, reverse: bool, butterfly: bool, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        for combo in combinations(strikes, 4 if not butterfly else 3):
            if butterfly:
                put_long_k, short_k, call_long_k = combo
                put_short_k = short_k
                call_short_k = short_k
            else:
                put_long_k, put_short_k, call_short_k, call_long_k = combo
            contracts = (
                _get(universe, expiry, put_long_k, "P"),
                _get(universe, expiry, put_short_k, "P"),
                _get(universe, expiry, call_short_k, "C"),
                _get(universe, expiry, call_long_k, "C"),
            )
            if any(contract is None for contract in contracts):
                continue
            buy_outer = not reverse
            actions = ("BUY", "SELL", "SELL", "BUY") if buy_outer else ("SELL", "BUY", "BUY", "SELL")
            legs = tuple(
                _make_leg(action, 1, contract, idx)
                for idx, (action, contract) in enumerate(zip(actions, contracts, strict=True), start=1)
                if contract is not None
            )
            out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch))
    return out


def _term(family: str, right: str, diagonal: bool, double: bool, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for front, back in branch.expiry_pairs:
        front_strikes = _same_expiry_strikes(universe, branch, front)
        back_strikes = _same_expiry_strikes(universe, branch, back)
        back_index = {strike: idx for idx, strike in enumerate(back_strikes)}
        for strike in front_strikes:
            back_candidates = back_strikes if diagonal else (strike,)
            for back_strike in back_candidates:
                if strike in back_index and back_strike in back_index:
                    if abs(back_index[back_strike] - back_index[strike]) > 3:
                        continue
                elif diagonal:
                    continue
                front_contract = _get(universe, front, strike, right)
                back_contract = _get(universe, back, back_strike, right)
                if front_contract is None or back_contract is None:
                    continue
                legs = (_make_leg("SELL", 1, front_contract, 1), _make_leg("BUY", 1, back_contract, 2))
                if double:
                    other_right = "P" if right == "C" else "C"
                    front_other = _get(universe, front, strike, other_right)
                    back_other = _get(universe, back, back_strike, other_right)
                    if front_other is None or back_other is None:
                        continue
                    legs = legs + (_make_leg("SELL", 1, front_other, 3), _make_leg("BUY", 1, back_other, 4))
                out.append(_candidate(family=family, legs=legs, universe=universe, branch=branch, path_model="multi_step"))
    return out


def _risk_reversal(universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    out: list[StrategyCandidate] = []
    for expiry in branch.same_expiries:
        strikes = _same_expiry_strikes(universe, branch, expiry)
        for put_strike, call_strike in combinations(strikes, 2):
            put = _get(universe, expiry, put_strike, "P")
            call = _get(universe, expiry, call_strike, "C")
            if put is None or call is None:
                continue
            legs = (_make_leg("SELL", 1, put, 1), _make_leg("BUY", 1, call, 2))
            out.append(_candidate(family="risk_reversal", legs=legs, universe=universe, branch=branch))
    return out


def _family_candidates(family: str, universe: V2Universe, branch: BranchUniverse) -> list[StrategyCandidate]:
    if family == "long_call":
        return _single(family, "C", "BUY", universe, branch)
    if family == "long_put":
        return _single(family, "P", "BUY", universe, branch)
    if family == "bull_call_vertical":
        return _vertical(family, "C", True, universe, branch)
    if family == "bear_call_vertical":
        return _vertical(family, "C", False, universe, branch)
    if family == "bear_put_vertical":
        return _vertical(family, "P", False, universe, branch)
    if family == "bull_put_vertical":
        return _vertical(family, "P", True, universe, branch)
    if family == "call_backspread":
        return _ratio_or_backspread(family, "C", False, 2, 1, universe, branch)
    if family == "put_backspread":
        return _ratio_or_backspread(family, "P", False, 2, 1, universe, branch)
    if family == "call_ratio_spread":
        return _ratio_or_backspread(family, "C", True, 1, 2, universe, branch)
    if family == "put_ratio_spread":
        return _ratio_or_backspread(family, "P", True, 1, 2, universe, branch)
    if family == "long_call_butterfly":
        return _fly(family, "C", False, universe, branch)
    if family == "long_put_butterfly":
        return _fly(family, "P", False, universe, branch)
    if family == "broken_wing_call_butterfly":
        return _fly(family, "C", True, universe, branch)
    if family == "broken_wing_put_butterfly":
        return _fly(family, "P", True, universe, branch)
    if family == "long_straddle":
        return _straddle(family, "BUY", universe, branch)
    if family == "short_straddle":
        return _straddle(family, "SELL", universe, branch)
    if family == "long_strangle":
        return _strangle(family, "BUY", universe, branch)
    if family == "short_strangle":
        return _strangle(family, "SELL", universe, branch)
    if family == "iron_condor":
        return _iron_condor(family, False, False, universe, branch)
    if family == "reverse_iron_condor":
        return _iron_condor(family, True, False, universe, branch)
    if family == "iron_butterfly":
        return _iron_condor(family, False, True, universe, branch)
    if family == "call_calendar":
        return _term(family, "C", False, False, universe, branch)
    if family == "put_calendar":
        return _term(family, "P", False, False, universe, branch)
    if family == "call_diagonal":
        return _term(family, "C", True, False, universe, branch)
    if family == "put_diagonal":
        return _term(family, "P", True, False, universe, branch)
    if family == "double_calendar":
        return _term(family, "C", False, True, universe, branch)
    if family == "double_diagonal":
        return _term(family, "C", True, True, universe, branch)
    if family == "risk_reversal":
        return _risk_reversal(universe, branch)
    return []


def generate_candidates(request: StratoforgeRunRequest, universe: V2Universe) -> CandidateGenerationResult:
    allowed = tuple(request.constraints.allowed_families) or tuple(request.forecast.tags) or DEFAULT_FAMILIES
    forbidden = set(request.constraints.forbidden_families)
    families = tuple(family for family in allowed if family not in forbidden)
    all_candidates: list[StrategyCandidate] = []
    seen: set[str] = set()
    generated_by_family: Counter[str] = Counter()
    rejected_by_family: Counter[str] = Counter()

    for family in families:
        branch_signatures: set[tuple[object, ...]] = set()
        for branch in universe.branch_universes:
            branch_signature = (
                branch.same_expiries,
                branch.expiry_pairs,
                branch.strikes,
            )
            if branch_signature in branch_signatures:
                continue
            branch_signatures.add(branch_signature)
            raw = _family_candidates(family, universe, branch)
            generated_by_family[family] += len(raw)
            for candidate in raw:
                if request.constraints.max_legs is not None and len(candidate.legs) > request.constraints.max_legs:
                    rejected_by_family[family] += 1
                    continue
                if request.constraints.max_debit is not None and (candidate.estimated_debit or 0.0) > request.constraints.max_debit:
                    rejected_by_family[family] += 1
                    continue
                if request.constraints.max_margin is not None and candidate.estimated_margin is not None:
                    if candidate.estimated_margin > request.constraints.max_margin:
                        rejected_by_family[family] += 1
                        continue
                if request.constraints.forbid_unbounded_loss and candidate.unbounded_loss:
                    rejected_by_family[family] += 1
                    continue
                _add_candidate(all_candidates, seen, candidate)

    diagnostics = []
    for family in families:
        diagnostics.append(
            FamilyGenerationDiagnostics(
                family=family,
                generated_count=generated_by_family[family],
                rejected_count=rejected_by_family[family],
                capped_count=0,
                rejection_reasons=(("constraints", rejected_by_family[family]),) if rejected_by_family[family] else (),
            )
        )
    return CandidateGenerationResult(
        candidates=tuple(all_candidates),
        diagnostics=tuple(diagnostics),
    )
