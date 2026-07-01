from __future__ import annotations

from dataclasses import dataclass

from stratoforge.pricing.black_scholes import option_price
from stratoforge.v2.contracts import (
    ContractScenarioValue,
    ModelValue,
    PathNode,
    ScenarioTensor,
    StratoforgeRunRequest,
)
from stratoforge.v2.universe import V2Universe


MIN_SIGMA = 0.05


@dataclass(frozen=True)
class TensorIndex:
    tensor: ScenarioTensor
    by_contract_branch_node: dict[tuple[str, str, str], ContractScenarioValue]
    final_node_by_branch: dict[str, str]


def _intrinsic(spot: float, strike: float, right: str) -> float:
    if right == "C":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def _scenario_nodes(request: StratoforgeRunRequest) -> tuple[PathNode, ...]:
    explicit = list(request.forecast.path_nodes)
    seen = {(node.branch_label, node.node_label) for node in explicit}
    for branch in request.forecast.branches:
        if branch.path_model in {"multi_step", "event_jump"} and branch.horizon_days > 1:
            mid_label = f"{branch.label}:mid"
            if (branch.label, mid_label) not in seen:
                explicit.append(
                    PathNode(
                        branch_label=branch.label,
                        node_label=mid_label,
                        day=max(1, branch.horizon_days // 2),
                        spot_return=branch.spot_return * 0.5,
                        vol_shift=branch.vol_shift * 0.5,
                        skew_shift=branch.skew_shift * 0.5,
                    )
                )
                seen.add((branch.label, mid_label))
        final_label = f"{branch.label}:final"
        if (branch.label, final_label) not in seen:
            explicit.append(
                PathNode(
                    branch_label=branch.label,
                    node_label=final_label,
                    day=branch.horizon_days,
                    spot_return=branch.spot_return,
                    vol_shift=branch.vol_shift,
                    skew_shift=branch.skew_shift,
                    jump_intensity_shift=branch.jump_intensity_shift,
                )
            )
    return tuple(sorted(explicit, key=lambda node: (node.branch_label, node.day, node.node_label)))


def build_scenario_tensor(request: StratoforgeRunRequest, universe: V2Universe) -> TensorIndex:
    asof_date = request.context.asof_date or request.market_snapshot.asof_time.date()
    nodes = _scenario_nodes(request)
    values: list[ContractScenarioValue] = []
    by_key: dict[tuple[str, str, str], ContractScenarioValue] = {}
    final_node_by_branch: dict[str, str] = {}
    fallback_count = 0

    for node in nodes:
        final_node_by_branch[node.branch_label] = node.node_label

    for contract in universe.contracts:
        instrument = contract.instrument
        entry_value = float(contract.quote.mid or 0.0)
        base_iv = contract.quote.iv if contract.quote.iv is not None and contract.quote.iv > 0 else None
        if base_iv is None:
            base_iv = 0.3
            fallback_count += 1
        for node in nodes:
            dte = max((instrument.expiry - asof_date).days, 0)
            scenario_spot = request.market_snapshot.spot * (1.0 + node.spot_return)
            if dte <= 0:
                decision_value = _intrinsic(request.market_snapshot.spot, instrument.strike, instrument.right)
            elif node.day >= dte:
                expiry_fraction = min(max(dte / max(node.day, 1), 0.0), 1.0)
                expiry_spot_return = node.spot_return * expiry_fraction
                expiry_spot = request.market_snapshot.spot * (1.0 + expiry_spot_return)
                decision_value = _intrinsic(expiry_spot, instrument.strike, instrument.right)
            else:
                remaining_years = max((dte - node.day) / 365.0, 1 / 365.0)
                sigma = max(MIN_SIGMA, base_iv + node.vol_shift)
                decision_value = option_price(
                    spot=scenario_spot,
                    strike=instrument.strike,
                    time_to_expiry=remaining_years,
                    risk_free_rate=request.market_snapshot.risk_free_rate,
                    volatility=sigma,
                    right=instrument.right,
                    dividend_yield=request.market_snapshot.dividend_yield,
                )
            pnl_from_entry = (decision_value - entry_value) * instrument.multiplier
            row = ContractScenarioValue(
                contract_id=contract.contract_id,
                branch_label=node.branch_label,
                node_label=node.node_label,
                decision_value=round(decision_value, 6),
                entry_value=round(entry_value, 6),
                pnl_from_entry=round(pnl_from_entry, 4),
                intrinsic_value=round(_intrinsic(scenario_spot, instrument.strike, instrument.right), 6),
                model_values=(
                    ModelValue(
                        model="BS",
                        role="fallback" if contract.quote.iv is None else "market_anchor",
                        value=round(decision_value, 6),
                        confidence=0.6 if contract.quote.iv is None else 0.85,
                        used_for_decision=True,
                        fallback_used=contract.quote.iv is None,
                        failure_reason="missing_iv" if contract.quote.iv is None else None,
                    ),
                ),
                model_dispersion=0.0,
                quote_quality=contract.quote.quality,
            )
            values.append(row)
            by_key[(contract.contract_id, node.branch_label, node.node_label)] = row

    tensor = ScenarioTensor(
        tensor_id=f"{request.context.run_id}:bs-tensor",
        contract_values=tuple(values),
        decision_model="BS",
        fallback_count=fallback_count,
    )
    return TensorIndex(
        tensor=tensor,
        by_contract_branch_node=by_key,
        final_node_by_branch=final_node_by_branch,
    )
