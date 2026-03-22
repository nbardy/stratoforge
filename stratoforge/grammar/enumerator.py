from __future__ import annotations

from dataclasses import dataclass

from stratoforge.domain.contracts import ChainIndex
from stratoforge.domain.setup import PotentialLeg, PotentialSetup
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.grammar.models import ExpiryTopology, StrikeTopology, StrategyGrammar
from stratoforge.search.canonicalize import canonical_setup_id, dedupe_setups
from stratoforge.search.search_space import AnchorBucket, SearchSpace
from stratoforge.search.validators import estimate_net_debit, validate_candidate


@dataclass(frozen=True)
class _AnchorChoice:
    source: str
    label: str
    anchor_price: float
    strikes: tuple[float, ...]


def _unique_preserve(values: list[tuple[float, ...]]) -> list[tuple[float, ...]]:
    seen: set[tuple[float, ...]] = set()
    out: list[tuple[float, ...]] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _pick_anchor_buckets(search_space: SearchSpace, anchor_sources: tuple[str, ...]) -> list[_AnchorChoice]:
    out: list[_AnchorChoice] = []
    seen: set[tuple[str, str]] = set()
    for source in anchor_sources:
        for bucket in search_space.anchor_buckets.get(source, ()):
            key = (source, bucket.label)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                _AnchorChoice(
                    source=source,
                    label=bucket.label,
                    anchor_price=bucket.anchor_price,
                    strikes=bucket.strikes,
                )
            )
    return out


def _assign_expiries(
    search_space: SearchSpace,
    expiry_topology: ExpiryTopology,
) -> list[tuple]:
    if expiry_topology.mode == "same_expiry":
        return [(expiry,) for expiry in search_space.expiries]
    if expiry_topology.mode == "front_back":
        return list(search_space.expiry_pairs)
    raise NotImplementedError(
        f"Expiry topology `{expiry_topology.mode}` is not implemented in V1."
    )


def _shift_strike(sorted_strikes: tuple[float, ...], strike: float, offset: int) -> float | None:
    try:
        idx = sorted_strikes.index(strike)
    except ValueError:
        return None
    shifted = idx + offset
    if shifted < 0 or shifted >= len(sorted_strikes):
        return None
    return sorted_strikes[shifted]


def _enumerate_strikes_for_topology(
    anchor: _AnchorChoice,
    topology: StrikeTopology,
    max_width_patterns: int,
) -> list[tuple[float, ...]]:
    strikes = anchor.strikes
    if not strikes:
        return []

    results: list[tuple[float, ...]] = []
    width_patterns = topology.width_patterns[:max_width_patterns]

    for base in strikes:
        if topology.mode == "single":
            results.append((base,))
            continue

        if topology.mode == "vertical":
            for (width,) in width_patterns:
                other = _shift_strike(
                    strikes,
                    base,
                    width if topology.direction == "up" else -width,
                )
                if other is not None and other != base:
                    results.append((base, other))
            continue

        if topology.mode == "straddle":
            results.append((base, base))
            continue

        if topology.mode == "strangle":
            for down_width, up_width in width_patterns:
                lower = _shift_strike(strikes, base, -down_width)
                upper = _shift_strike(strikes, base, up_width)
                if lower is not None and upper is not None and lower < upper:
                    results.append((lower, upper))
            continue

        if topology.mode == "fly_symmetric":
            for (width,) in width_patterns:
                lower = _shift_strike(strikes, base, -width)
                upper = _shift_strike(strikes, base, width)
                if lower is None or upper is None:
                    continue
                if topology.direction == "down":
                    results.append((upper, base, lower))
                else:
                    results.append((lower, base, upper))
            continue

        if topology.mode == "fly_broken":
            for near_width, far_width in width_patterns:
                if topology.direction == "down":
                    upper = _shift_strike(strikes, base, near_width)
                    lower = _shift_strike(strikes, base, -far_width)
                    if upper is not None and lower is not None:
                        results.append((upper, base, lower))
                else:
                    lower = _shift_strike(strikes, base, -near_width)
                    upper = _shift_strike(strikes, base, far_width)
                    if lower is not None and upper is not None:
                        results.append((lower, base, upper))
            continue

        if topology.mode == "condor":
            for inner_width, outer_width in width_patterns:
                lower_short = base if inner_width == 0 else _shift_strike(strikes, base, -inner_width)
                upper_short = base if inner_width == 0 else _shift_strike(strikes, base, inner_width)
                if lower_short is None or upper_short is None:
                    continue
                lower_long = lower_short if outer_width == 0 else _shift_strike(strikes, lower_short, -outer_width)
                upper_long = upper_short if outer_width == 0 else _shift_strike(strikes, upper_short, outer_width)
                if lower_long is None or upper_long is None:
                    continue
                results.append((lower_long, lower_short, upper_short, upper_long))
            continue

        if topology.mode == "calendar_same":
            results.append((base, base))
            continue

        if topology.mode == "diagonal_shift":
            for (offset,) in width_patterns:
                shifted = _shift_strike(strikes, base, offset)
                if shifted is not None:
                    results.append((base, shifted))
            continue

    return _unique_preserve(results)


def _leg_expiries(leg_count: int, expiry_topology: ExpiryTopology, expiry_assignment: tuple) -> tuple:
    if expiry_topology.mode == "same_expiry":
        return tuple([expiry_assignment[0]] * leg_count)
    if expiry_topology.mode == "front_back":
        if leg_count != 2:
            raise NotImplementedError("front_back topology currently supports two-leg structures only.")
        return tuple(expiry_assignment)
    raise NotImplementedError(f"Expiry topology `{expiry_topology.mode}` is not implemented in V1.")


def _materialize_legs(
    grammar: StrategyGrammar,
    rights: tuple[str, ...],
    qtys: tuple[int, ...],
    expiries: tuple,
    strikes: tuple[float, ...],
) -> tuple[PotentialLeg, ...]:
    legs: list[PotentialLeg] = []
    for right, qty, expiry, strike in zip(rights, qtys, expiries, strikes, strict=True):
        action = "BUY" if qty > 0 else "SELL"
        legs.append(
            PotentialLeg(
                action=action,
                right=right,
                expiry=expiry,
                strike=strike,
                qty=abs(qty),
            )
        )
    return tuple(legs)


def _infer_entry_style(net_debit: float) -> str:
    if net_debit > 0:
        return "debit"
    if net_debit < 0:
        return "credit"
    return "either"


def _infer_assignment_risk(legs: tuple[PotentialLeg, ...], path_model_required: str) -> str:
    if not any(leg.action == "SELL" for leg in legs):
        return "low"
    if path_model_required == "multi_step":
        return "high"
    return "medium"


def _make_name(symbol: str, family: str, legs: tuple[PotentialLeg, ...]) -> str:
    leg_tokens = [
        f"{leg.action[0]}{leg.qty}{leg.right}{leg.expiry.isoformat().replace('-', '')}@{leg.strike:g}"
        for leg in legs
    ]
    return f"{symbol} {family} " + " ".join(leg_tokens)


def generate_candidates_from_grammar(
    thesis: ThesisSchema,
    chain_index: ChainIndex,
    search_space: SearchSpace,
    grammar: StrategyGrammar,
) -> list[PotentialSetup]:
    anchors = _pick_anchor_buckets(search_space, grammar.anchor_sources)
    expiry_assignments = _assign_expiries(search_space, grammar.expiry_topology)

    candidates: list[PotentialSetup] = []
    for anchor in anchors:
        for topology in grammar.strike_topologies:
            strike_assignments = _enumerate_strikes_for_topology(
                anchor,
                topology,
                thesis.constraints.max_width_patterns_per_family,
            )
            for rights in grammar.rights_patterns:
                for qtys in grammar.qty_patterns:
                    for expiry_assignment in expiry_assignments:
                        expiries = _leg_expiries(
                            len(rights),
                            grammar.expiry_topology,
                            expiry_assignment,
                        )
                        for strike_assignment in strike_assignments:
                            if len(strike_assignment) != len(rights):
                                continue
                            legs = _materialize_legs(
                                grammar=grammar,
                                rights=rights,
                                qtys=qtys,
                                expiries=expiries,
                                strikes=strike_assignment,
                            )
                            if not validate_candidate(legs, chain_index, thesis.constraints):
                                continue
                            net_debit = estimate_net_debit(legs, chain_index)
                            setup = PotentialSetup(
                                family=grammar.family_id,
                                kernel=grammar.kernel,
                                name=_make_name(thesis.symbol, grammar.family_id, legs),
                                legs=legs,
                                entry_style=_infer_entry_style(net_debit),
                                path_model_required=grammar.path_model_required,
                                assignment_risk=_infer_assignment_risk(
                                    legs,
                                    grammar.path_model_required,
                                ),
                                canonical_id=canonical_setup_id(grammar.family_id, legs),
                                estimated_net_debit=net_debit,
                                anchor_source=anchor.source,
                                anchor_label=anchor.label,
                                anchor_price=anchor.anchor_price,
                                thesis_tags=(thesis.objective, anchor.label),
                                notes=grammar.notes,
                            )
                            candidates.append(setup)

    return dedupe_setups(
        candidates,
        limit_per_family=thesis.constraints.max_pre_score_candidates_per_family,
    )


def generate_candidate_universe(
    thesis: ThesisSchema,
    chain_index: ChainIndex,
    search_space: SearchSpace,
    grammars: list[StrategyGrammar],
) -> list[PotentialSetup]:
    candidates: list[PotentialSetup] = []
    for grammar in grammars:
        candidates.extend(
            generate_candidates_from_grammar(
                thesis=thesis,
                chain_index=chain_index,
                search_space=search_space,
                grammar=grammar,
            )
        )
    return dedupe_setups(candidates)
