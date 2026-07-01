from __future__ import annotations

from stratoforge.v2.contracts import (
    ExecutionGate,
    ExecutionHandoff,
    NormalizedExecutionLeg,
    OrderPolicyHint,
    PricingEvidence,
    RankedCandidate,
    StratoforgeRunRequest,
)
from stratoforge.v2.universe import V2Universe


def _source_note(request: StratoforgeRunRequest, prefix: str) -> str | None:
    for note in request.context.notes:
        if note.startswith(prefix):
            return note.split("=", 1)[1]
    return None


def _leg_to_handoff_leg(ranked: RankedCandidate, leg_index: int, universe: V2Universe) -> NormalizedExecutionLeg:
    leg = ranked.candidate.legs[leg_index]
    if leg.contract_id is None:
        return NormalizedExecutionLeg(symbol="", action=leg.action, ratio=leg.ratio, quantity=abs(leg.ratio))
    contract = universe.by_id[leg.contract_id]
    instrument = contract.instrument
    return NormalizedExecutionLeg(
        symbol=instrument.symbol,
        action=leg.action,
        ratio=abs(leg.ratio),
        quantity=abs(leg.ratio),
        expiry_yyyy_mm_dd=instrument.expiry,
        expiry_ibkr=instrument.expiry.strftime("%Y%m%d"),
        strike=instrument.strike,
        right=instrument.right,
        multiplier=instrument.multiplier,
        exchange=instrument.exchange,
        currency=instrument.currency,
        con_id=instrument.con_id,
        local_symbol=instrument.local_symbol,
    )


def _pricing_evidence(ranked: RankedCandidate, leg_index: int, universe: V2Universe) -> PricingEvidence:
    leg = ranked.candidate.legs[leg_index]
    if leg.contract_id is None:
        return PricingEvidence(leg_id=leg.leg_id, quote_quality="missing", missing_fields=("contract_id",))
    contract = universe.by_id[leg.contract_id]
    quote = contract.quote
    missing = []
    for field_name in ("bid", "ask", "mid"):
        if getattr(quote, field_name) is None:
            missing.append(field_name)
    return PricingEvidence(
        leg_id=leg.leg_id,
        quote_quality=quote.quality,
        bid=quote.bid,
        ask=quote.ask,
        mid=quote.mid,
        iv=quote.iv,
        delta=quote.delta,
        gamma=quote.gamma,
        theta=quote.theta,
        vega=quote.vega,
        repo_model_anchor=None,
        quote_present=not missing,
        missing_fields=tuple(missing),
    )


def build_execution_handoffs(
    *,
    request: StratoforgeRunRequest,
    universe: V2Universe,
    ranked_candidates: tuple[RankedCandidate, ...],
    limit: int = 20,
) -> tuple[ExecutionHandoff, ...]:
    handoffs = []
    thesis_path = _source_note(request, "legacy_thesis_path=")
    chain_path = _source_note(request, "legacy_chain_path=")
    for ranked in ranked_candidates[:limit]:
        missing_fields = []
        evidence = tuple(_pricing_evidence(ranked, idx, universe) for idx in range(len(ranked.candidate.legs)))
        for row in evidence:
            missing_fields.extend(row.missing_fields)
        if request.market_snapshot.quote_quality == "live" and not missing_fields:
            status = "proposal_ready"
            blocked = ()
        else:
            status = "needs_live_reprice"
            blocked = ("snapshot_not_live_executable",)
        handoffs.append(
            ExecutionHandoff(
                schema_version="stratoforge.execution_handoff.v2",
                source_analysis_path="written_by_reporting",
                source_thesis_path=thesis_path,
                source_chain_path=chain_path,
                candidate_id=ranked.candidate.candidate_id,
                rank=ranked.rank,
                generated_at=request.market_snapshot.asof_time,
                quote_snapshot_at=request.market_snapshot.asof_time,
                quote_ttl_seconds=request.constraints.max_quote_age_seconds,
                objective=request.forecast.objective,
                intent=request.forecast.intent,
                path_model=ranked.candidate.path_model_required,
                strategy=ranked.candidate.family,
                reason=f"Stratoforge v2 rank #{ranked.rank}: {ranked.candidate.structure_name}",
                legs=tuple(_leg_to_handoff_leg(ranked, idx, universe) for idx in range(len(ranked.candidate.legs))),
                pricing_evidence=evidence,
                gate=ExecutionGate(
                    status=status,  # type: ignore[arg-type]
                    used_fallback=request.market_snapshot.quote_quality != "live",
                    fallback_source=request.market_snapshot.source if request.market_snapshot.quote_quality != "live" else None,
                    blocked_reasons=blocked,
                    missing_ibkr_fields=tuple(sorted(set(missing_fields))),
                ),
                order_policy=OrderPolicyHint(
                    requires_bag=len(ranked.candidate.legs) > 1,
                ),
            )
        )
    return tuple(handoffs)
