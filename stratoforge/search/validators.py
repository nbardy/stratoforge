from __future__ import annotations

from stratoforge.domain.contracts import ChainIndex, OptionContract
from stratoforge.domain.setup import PotentialLeg
from stratoforge.domain.thesis import ConstraintRules


def is_liquid(contract: OptionContract, rules: ConstraintRules) -> bool:
    return (
        contract.open_interest >= rules.min_open_interest
        and contract.volume >= rules.min_volume
        and contract.bid_ask_pct <= rules.max_bid_ask_pct
        and contract.mid > 0.0
    )


def estimate_net_debit(legs: tuple[PotentialLeg, ...], chain_index: ChainIndex) -> float:
    total = 0.0
    for leg in legs:
        contract = chain_index.get(leg.expiry, leg.strike, leg.right)
        if contract is None:
            raise KeyError(
                f"Missing contract for {leg.right} {leg.expiry.isoformat()} {leg.strike:g}"
            )
        direction = 1.0 if leg.action == "BUY" else -1.0
        total += contract.mid * leg.qty * leg.multiplier * direction
    return round(total, 2)


def validate_candidate(
    legs: tuple[PotentialLeg, ...],
    chain_index: ChainIndex,
    rules: ConstraintRules,
) -> bool:
    if not legs:
        return False
    for leg in legs:
        if leg.qty <= 0:
            return False
        contract = chain_index.get(leg.expiry, leg.strike, leg.right)
        if contract is None or not is_liquid(contract, rules):
            return False

    try:
        estimated_debit = estimate_net_debit(legs, chain_index)
    except KeyError:
        return False

    if rules.max_debit is not None and estimated_debit > rules.max_debit:
        return False
    return True
