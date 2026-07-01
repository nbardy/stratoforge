from __future__ import annotations

from dataclasses import dataclass
from stratoforge.v2.contracts import (
    RankedCandidate,
    ScenarioPnl,
    ScoreBreakdown,
    StrategyCandidate,
    StratoforgeRunRequest,
)
from stratoforge.v2.tensor import TensorIndex
from stratoforge.v2.universe import V2Universe


@dataclass(frozen=True)
class SolveResult:
    ranked_candidates: tuple[RankedCandidate, ...]
    filtered_candidate_count: int


def _candidate_node_pnl(candidate: StrategyCandidate, tensor: TensorIndex, branch_label: str, node_label: str) -> float | None:
    total = 0.0
    for leg in candidate.legs:
        if leg.contract_id is None:
            continue
        row = tensor.by_contract_branch_node.get((leg.contract_id, branch_label, node_label))
        if row is None:
            return None
        sign = 1.0 if leg.action == "BUY" else -1.0
        total += sign * abs(leg.ratio) * row.pnl_from_entry
    return total


def _slippage(candidate: StrategyCandidate, universe: V2Universe) -> float:
    total = 0.0
    for leg in candidate.legs:
        if leg.contract_id is None:
            continue
        contract = universe.by_id.get(leg.contract_id)
        if contract is None:
            continue
        bid = contract.quote.bid
        ask = contract.quote.ask
        if bid is None or ask is None or bid <= 0 or ask <= 0:
            total += 25.0 * abs(leg.ratio)
            continue
        total += max(ask - bid, 0.0) * 0.5 * abs(leg.ratio) * contract.instrument.multiplier
    return round(total, 4)


def _capital(candidate: StrategyCandidate, scenario_pnls: tuple[ScenarioPnl, ...]) -> float:
    if candidate.max_loss_estimate and candidate.max_loss_estimate > 0 and len(candidate.legs) > 1:
        return max(candidate.max_loss_estimate, 1.0)
    if candidate.estimated_debit and candidate.estimated_debit > 0:
        return max(candidate.estimated_debit, 1.0)
    if candidate.estimated_margin and candidate.estimated_margin > 0:
        return max(candidate.estimated_margin, 1.0)
    worst = abs(min((row.pnl for row in scenario_pnls), default=0.0))
    return max(worst, 1.0)


def _objective_weights(request: StratoforgeRunRequest) -> tuple[float, float, float]:
    objective = request.forecast.objective
    if objective in {"instant_crash", "hold_down"}:
        return 0.75, 1.5, 1.0
    if objective in {"carry", "income_overlay", "vol_compression"}:
        return 0.8, 2.0, 1.5
    return 1.0, 1.0, 1.0


def _score_candidate(
    request: StratoforgeRunRequest,
    universe: V2Universe,
    tensor: TensorIndex,
    candidate: StrategyCandidate,
    node_labels_by_branch: dict[str, tuple[str, ...]],
) -> RankedCandidate | None:
    scenario_pnls: list[ScenarioPnl] = []
    branch_lookup = {branch.label: branch for branch in request.forecast.branches}
    for branch in request.forecast.branches:
        node_labels = node_labels_by_branch.get(branch.label, ())
        if not node_labels:
            return None
        final_node = tensor.final_node_by_branch.get(branch.label, node_labels[-1])
        final_pnl = _candidate_node_pnl(candidate, tensor, branch.label, final_node)
        if final_pnl is None:
            return None
        all_node_pnls = [
            _candidate_node_pnl(candidate, tensor, branch.label, node_label)
            for node_label in node_labels
        ]
        clean_node_pnls = [value for value in all_node_pnls if value is not None]
        if not clean_node_pnls:
            return None
        if candidate.path_model_required in {"multi_step", "event_jump"}:
            selected_pnl = min(clean_node_pnls)
            worst_node = node_labels[clean_node_pnls.index(selected_pnl)]
        else:
            selected_pnl = final_pnl
            worst_node = final_node
        scenario_pnls.append(
            ScenarioPnl(
                branch_label=branch.label,
                pnl=round(selected_pnl, 4),
                probability=branch.probability,
                path_model=branch.path_model,
                worst_node_label=worst_node,
            )
        )

    for label, floor in request.constraints.required_pnl:
        if next((row.pnl for row in scenario_pnls if row.branch_label == label), float("-inf")) < floor:
            return None

    expected_value = sum(branch_lookup[row.branch_label].probability * row.pnl for row in scenario_pnls)
    probability_of_loss = sum(branch_lookup[row.branch_label].probability for row in scenario_pnls if row.pnl < 0)
    probability_of_profit = sum(branch_lookup[row.branch_label].probability for row in scenario_pnls if row.pnl > 0)
    losses = [row.pnl for row in scenario_pnls if row.pnl < 0]
    expected_shortfall = (sum(losses) / len(losses)) if losses else 0.0
    max_loss = max(
        abs(min((row.pnl for row in scenario_pnls), default=0.0)),
        candidate.max_loss_estimate or 0.0,
    )
    capital = _capital(candidate, tuple(scenario_pnls))
    return_on_capital = expected_value / capital if capital > 0 else None
    slippage_penalty = _slippage(candidate, universe)
    assignment_penalty = 50.0 if candidate.assignment_risk == "high" else 10.0 if candidate.assignment_risk == "medium" else 0.0
    liquidity_penalty = sum(
        10.0
        for leg in candidate.legs
        if leg.contract_id and universe.by_id[leg.contract_id].quote.quality not in {"live", "delayed"}
    )
    ev_weight, shortfall_weight, liquidity_weight = _objective_weights(request)
    score = (
        expected_value * ev_weight
        + (return_on_capital or 0.0) * 250.0
        - abs(expected_shortfall) * 0.15 * shortfall_weight
        - slippage_penalty * request.scoring_policy.slippage_weight
        - assignment_penalty * request.scoring_policy.assignment_weight
        - liquidity_penalty * liquidity_weight
    )
    if candidate.unbounded_loss:
        score -= 5000.0

    readiness = "analysis_only"
    blocking_reasons = ["requires_live_reprice"]
    if request.market_snapshot.quote_quality == "live":
        readiness = "proposal_ready"
        blocking_reasons = ()

    return RankedCandidate(
        rank=0,
        candidate=candidate,
        scenario_pnls=tuple(scenario_pnls),
        score=ScoreBreakdown(
            expected_value=round(expected_value, 2),
            return_on_capital=round(return_on_capital, 4) if return_on_capital is not None else None,
            probability_of_profit=round(probability_of_profit, 6),
            probability_of_loss=round(probability_of_loss, 6),
            expected_shortfall=round(expected_shortfall, 2),
            max_loss=round(max_loss, 2),
            slippage_penalty=round(slippage_penalty, 2),
            assignment_penalty=round(assignment_penalty, 2),
            liquidity_penalty=round(liquidity_penalty, 2),
            score=round(score, 2),
        ),
        execution_readiness=readiness,  # type: ignore[arg-type]
        blocking_reasons=blocking_reasons,
        explanation=(
            f"EV={expected_value:.2f}",
            f"ROC={(return_on_capital or 0.0):.4f}",
            f"P(loss)={probability_of_loss:.2%}",
            f"slippage_penalty={slippage_penalty:.2f}",
        ),
    )


def _dominates(left: RankedCandidate, right: RankedCandidate) -> bool:
    left_roc = left.score.return_on_capital if left.score.return_on_capital is not None else -1e9
    right_roc = right.score.return_on_capital if right.score.return_on_capital is not None else -1e9
    better_or_equal = (
        left.score.expected_value >= right.score.expected_value
        and left_roc >= right_roc
        and left.score.max_loss <= right.score.max_loss
        and left.score.probability_of_loss <= right.score.probability_of_loss
    )
    strictly_better = (
        left.score.expected_value > right.score.expected_value
        or left_roc > right_roc
        or left.score.max_loss < right.score.max_loss
        or left.score.probability_of_loss < right.score.probability_of_loss
    )
    return better_or_equal and strictly_better


def _pareto_fronts(candidates: list[RankedCandidate], *, max_fronts: int = 4, max_exact: int = 250) -> dict[str, int]:
    if len(candidates) > max_exact:
        ordered = sorted(candidates, key=lambda item: item.score.score, reverse=True)
        exact = ordered[:max_exact]
        approximate = ordered[max_exact:]
        front_by_id = _pareto_fronts(exact, max_fronts=max_fronts, max_exact=max_exact)
        for candidate in approximate:
            front_by_id[candidate.candidate.candidate_id] = max_fronts
        return front_by_id

    remaining = list(candidates)
    front_by_id: dict[str, int] = {}
    front = 0
    while remaining and front < max_fronts:
        current = []
        for candidate in remaining:
            if not any(_dominates(other, candidate) for other in remaining if other is not candidate):
                current.append(candidate)
        for candidate in current:
            front_by_id[candidate.candidate.candidate_id] = front
        remaining = [candidate for candidate in remaining if candidate not in current]
        front += 1
    for candidate in remaining:
        front_by_id[candidate.candidate.candidate_id] = front
    return front_by_id


def solve_candidates(
    request: StratoforgeRunRequest,
    universe: V2Universe,
    tensor: TensorIndex,
    candidates: tuple[StrategyCandidate, ...],
) -> SolveResult:
    scored = []
    filtered = 0
    node_labels_by_branch: dict[str, tuple[str, ...]] = {}
    for _, branch_label, node_label in tensor.by_contract_branch_node:
        node_labels_by_branch.setdefault(branch_label, ())
    node_sets: dict[str, set[str]] = {branch: set() for branch in node_labels_by_branch}
    for _, branch_label, node_label in tensor.by_contract_branch_node:
        node_sets.setdefault(branch_label, set()).add(node_label)
    node_labels_by_branch = {
        branch: tuple(sorted(labels))
        for branch, labels in node_sets.items()
    }
    for candidate in candidates:
        ranked = _score_candidate(request, universe, tensor, candidate, node_labels_by_branch)
        if ranked is None:
            filtered += 1
            continue
        scored.append(ranked)

    front_by_id = _pareto_fronts(scored)
    scored.sort(
        key=lambda item: (
            -front_by_id[item.candidate.candidate_id],
            item.score.score,
            item.score.expected_value,
            item.score.return_on_capital or -1e9,
            -item.score.probability_of_loss,
        ),
        reverse=True,
    )
    reranked = [
        RankedCandidate(
            rank=index,
            candidate=item.candidate,
            scenario_pnls=item.scenario_pnls,
            score=item.score,
            execution_readiness=item.execution_readiness,
            blocking_reasons=item.blocking_reasons,
            explanation=item.explanation + (f"pareto_front={front_by_id[item.candidate.candidate_id]}",),
        )
        for index, item in enumerate(scored, start=1)
    ]
    return SolveResult(ranked_candidates=tuple(reranked), filtered_candidate_count=filtered)
