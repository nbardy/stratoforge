from __future__ import annotations

from dataclasses import replace
from datetime import date
from statistics import mean, pstdev
from typing import Any

from stratoforge.pricing.black_scholes import option_price
from stratoforge.pricing.calibrate import CalibrationResult, MarketQuote, calibrate_all
from stratoforge.pricing.heston import HestonParams, heston_price
from stratoforge.pricing.merton_jump import MJDParams, mjd_price
from stratoforge.pricing.variance_gamma import VGParams, vg_price
from stratoforge.domain.contracts import ChainIndex, OptionContract
from stratoforge.domain.scenario_contract import ScenarioNode
from stratoforge.domain.setup import PotentialLeg, PotentialSetup
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.grammar import active_grammars, generate_candidate_universe
from stratoforge.search.search_space import build_relevant_subchain, build_search_space


MIN_SIGMA = 0.05


def build_scenario_nodes(thesis: ThesisSchema) -> tuple[ScenarioNode, ...]:
    total_probability = sum(branch.probability for branch in thesis.branches)
    if total_probability <= 0:
        raise ValueError("Thesis branches must have positive total probability.")

    scale = 1.0 if abs(total_probability - 1.0) <= 1e-6 else total_probability
    return tuple(
        ScenarioNode(
            label=branch.label,
            horizon_days=branch.horizon_days,
            probability=branch.probability / scale,
            spot_move_pct=branch.move_pct,
            vol_shift=branch.vol_shift,
            skew_shift=branch.skew_shift,
            path_model=branch.path_model,
        )
        for branch in thesis.branches
    )


def build_calibration_quotes(
    chain_index: ChainIndex,
    *,
    asof_date: date,
    spot: float,
) -> list[MarketQuote]:
    grouped: dict[tuple[date, str], list[OptionContract]] = {}
    for contract in chain_index.all_contracts():
        dte = max((contract.expiry - asof_date).days, 0)
        if dte <= 0 or contract.mid <= 0:
            continue
        grouped.setdefault((contract.expiry, contract.right), []).append(contract)

    quotes: list[MarketQuote] = []
    seen: set[str] = set()
    for (expiry, right), contracts in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        ordered = sorted(contracts, key=lambda contract: contract.strike)
        if right == "P":
            target_factors = (0.8, 0.85, 0.9, 0.95, 1.0)
        else:
            target_factors = (0.9, 0.95, 1.0, 1.05, 1.1)

        dte = max((expiry - asof_date).days, 0)
        for factor in target_factors:
            target_strike = spot * factor
            chosen = min(
                ordered,
                key=lambda contract: (
                    abs(contract.strike - target_strike),
                    contract.bid_ask_pct,
                    -contract.volume,
                ),
            )
            contract_key = _contract_id(chosen.expiry, chosen.strike, chosen.right)
            if contract_key in seen:
                continue
            seen.add(contract_key)
            weight = max(0.1, 1.0 - min(chosen.bid_ask_pct, 0.9))
            quotes.append(
                MarketQuote(
                    strike=chosen.strike,
                    T=max(dte / 365.0, 1 / 365.0),
                    market_price=chosen.mid,
                    right=chosen.right,
                    weight=weight,
                )
            )

    if len(quotes) >= 3:
        return quotes

    # Fallback for tiny chains: take everything liquid enough to calibrate at all.
    for contract in chain_index.all_contracts():
        dte = max((contract.expiry - asof_date).days, 0)
        if dte <= 0 or contract.mid <= 0:
            continue
        weight = max(0.1, 1.0 - min(contract.bid_ask_pct, 0.9))
        quotes.append(
            MarketQuote(
                strike=contract.strike,
                T=max(dte / 365.0, 1 / 365.0),
                market_price=contract.mid,
                right=contract.right,
                weight=weight,
            )
        )
    return quotes


def calibrate_model_suite(
    chain_index: ChainIndex,
    *,
    asof_date: date,
    spot: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> dict[str, CalibrationResult]:
    quotes = build_calibration_quotes(chain_index, asof_date=asof_date, spot=spot)
    if len(quotes) < 3:
        return {}
    return calibrate_all(
        spot=spot,
        r=risk_free_rate,
        quotes=quotes,
        dividend_yield=dividend_yield,
    )


def _contract_id(expiry: date, strike: float, right: str) -> str:
    return f"{expiry.isoformat()}|{right.upper()}|{strike:g}"


def _leg_contract_id(leg: PotentialLeg) -> str:
    return _contract_id(leg.expiry, leg.strike, leg.right)


def _intrinsic_value(spot: float, strike: float, right: str) -> float:
    if right.upper() == "C":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def _linear_path_spot(start: float, end: float, step_days: int, total_days: int) -> float:
    if total_days <= 0:
        return end
    fraction = min(max(step_days / total_days, 0.0), 1.0)
    return start + ((end - start) * fraction)


def _days_to_expiry(expiry: date, asof_date: date) -> int:
    return max((expiry - asof_date).days, 0)


def _scenario_sigma(contract: OptionContract, vol_shift: float) -> float | None:
    if contract.iv is None or contract.iv <= 0:
        return None
    return max(MIN_SIGMA, contract.iv + vol_shift)


def _adjust_heston_params(
    params: HestonParams,
    *,
    scenario_sigma: float | None,
) -> HestonParams:
    if scenario_sigma is None:
        return params
    return replace(params, v0=max(MIN_SIGMA**2, scenario_sigma**2))


def _adjust_vg_params(
    params: VGParams,
    *,
    vol_shift: float,
) -> VGParams:
    return replace(params, sigma=max(MIN_SIGMA, params.sigma + vol_shift))


def _adjust_mjd_params(
    params: MJDParams,
    *,
    vol_shift: float,
) -> MJDParams:
    return replace(params, sigma=max(MIN_SIGMA, params.sigma + vol_shift))


def _future_model_values_for_contract(
    contract: OptionContract,
    *,
    scenario: ScenarioNode,
    asof_date: date,
    spot_now: float,
    risk_free_rate: float,
    dividend_yield: float,
    calibrations: dict[str, CalibrationResult],
) -> dict[str, float]:
    dte = _days_to_expiry(contract.expiry, asof_date)
    scenario_spot = spot_now * (1.0 + scenario.spot_move_pct)

    if dte <= 0:
        return {
            "intrinsic_now": _intrinsic_value(spot_now, contract.strike, contract.right),
        }

    if scenario.horizon_days > dte:
        expiry_spot = _linear_path_spot(
            start=spot_now,
            end=scenario_spot,
            step_days=dte,
            total_days=max(scenario.horizon_days, 1),
        )
        return {
            "linear_expiry_intrinsic": _intrinsic_value(expiry_spot, contract.strike, contract.right),
        }

    remaining_years = max((dte - scenario.horizon_days) / 365.0, 1 / 365.0)
    scenario_sigma = _scenario_sigma(contract, scenario.vol_shift)
    values: dict[str, float] = {}

    if scenario_sigma is not None:
        values["BS"] = option_price(
            spot=scenario_spot,
            strike=contract.strike,
            time_to_expiry=remaining_years,
            risk_free_rate=risk_free_rate,
            volatility=scenario_sigma,
            right=contract.right,
            dividend_yield=dividend_yield,
        )

    heston_cal = calibrations.get("Heston")
    if heston_cal is not None:
        try:
            values["Heston"] = heston_price(
                scenario_spot,
                contract.strike,
                remaining_years,
                risk_free_rate,
                _adjust_heston_params(heston_cal.params, scenario_sigma=scenario_sigma),
                contract.right,
                dividend_yield,
            )
        except Exception:
            pass

    vg_cal = calibrations.get("VG")
    if vg_cal is not None:
        try:
            values["VG"] = vg_price(
                scenario_spot,
                contract.strike,
                remaining_years,
                risk_free_rate,
                _adjust_vg_params(vg_cal.params, vol_shift=scenario.vol_shift),
                contract.right,
                dividend_yield,
            )
        except Exception:
            pass

    mjd_cal = calibrations.get("MJD")
    if mjd_cal is not None:
        try:
            values["MJD"] = mjd_price(
                scenario_spot,
                contract.strike,
                remaining_years,
                risk_free_rate,
                _adjust_mjd_params(mjd_cal.params, vol_shift=scenario.vol_shift),
                contract.right,
                dividend_yield,
            )
        except Exception:
            pass

    if values:
        return values

    return {"mid_fallback": contract.mid}


def build_contract_scenario_tensor(
    chain_index: ChainIndex,
    *,
    scenarios: tuple[ScenarioNode, ...],
    asof_date: date,
    spot_now: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    calibrations: dict[str, CalibrationResult] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    model_suite = calibrations or {}
    tensor: dict[str, dict[str, dict[str, Any]]] = {}

    for contract in chain_index.all_contracts():
        contract_key = _contract_id(contract.expiry, contract.strike, contract.right)
        per_scenario: dict[str, dict[str, Any]] = {}

        for scenario in scenarios:
            model_values = _future_model_values_for_contract(
                contract,
                scenario=scenario,
                asof_date=asof_date,
                spot_now=spot_now,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                calibrations=model_suite,
            )
            consensus_value = mean(model_values.values())
            dispersion = pstdev(model_values.values()) if len(model_values) > 1 else 0.0

            dte = _days_to_expiry(contract.expiry, asof_date)
            scenario_spot = spot_now * (1.0 + scenario.spot_move_pct)
            if scenario.horizon_days > dte:
                intrinsic_spot = _linear_path_spot(
                    start=spot_now,
                    end=scenario_spot,
                    step_days=dte,
                    total_days=max(scenario.horizon_days, 1),
                )
            else:
                intrinsic_spot = scenario_spot

            intrinsic_value = _intrinsic_value(intrinsic_spot, contract.strike, contract.right)
            per_scenario[scenario.label] = {
                "contract_id": contract_key,
                "scenario_label": scenario.label,
                "model_value": round(consensus_value, 6),
                "model_value_per_contract": round(consensus_value * contract.multiplier, 4),
                "intrinsic_value": round(intrinsic_value, 6),
                "pnl_from_mid": round((consensus_value - contract.mid) * contract.multiplier, 4),
                "model_dispersion": round(dispersion, 6),
                "model_dispersion_per_contract": round(dispersion * contract.multiplier, 4),
                "models_used": sorted(model_values.keys()),
                "model_values": {
                    name: round(value, 6)
                    for name, value in sorted(model_values.items())
                },
                "scenario_spot": round(scenario_spot, 4),
                "horizon_days": scenario.horizon_days,
                "path_model": scenario.path_model,
            }

        tensor[contract_key] = per_scenario

    return tensor


def _capital_at_risk(candidate: PotentialSetup, scenario_pnls: dict[str, float]) -> float:
    if candidate.estimated_net_debit > 0:
        return max(candidate.estimated_net_debit, 1.0)
    worst_loss = abs(min(scenario_pnls.values())) if scenario_pnls else 0.0
    return max(worst_loss, abs(candidate.estimated_net_debit), 1.0)


def _assignment_penalty(candidate: PotentialSetup) -> float:
    if candidate.assignment_risk == "high":
        return 25.0
    if candidate.assignment_risk == "medium":
        return 5.0
    return 0.0


def score_candidate_universe(
    candidates: list[PotentialSetup],
    *,
    contract_tensor: dict[str, dict[str, dict[str, Any]]],
    scenarios: tuple[ScenarioNode, ...],
    required_pnl_at: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    required = required_pnl_at or {}
    results: list[dict[str, Any]] = []

    for candidate in candidates:
        scenario_pnls: dict[str, float] = {}
        scenario_dispersion: dict[str, float] = {}
        scenario_breakdown: dict[str, dict[str, Any]] = {}

        for scenario in scenarios:
            total_pnl = 0.0
            total_dispersion = 0.0
            models_used: set[str] = set()

            for leg in candidate.legs:
                entry = contract_tensor.get(_leg_contract_id(leg), {}).get(scenario.label)
                if entry is None:
                    total_pnl = float("-inf")
                    break
                sign = 1.0 if leg.action == "BUY" else -1.0
                total_pnl += sign * leg.qty * entry["pnl_from_mid"]
                total_dispersion += abs(leg.qty) * entry["model_dispersion_per_contract"]
                models_used.update(entry["models_used"])

            if total_pnl == float("-inf"):
                scenario_pnls = {}
                break

            scenario_pnls[scenario.label] = round(total_pnl, 4)
            scenario_dispersion[scenario.label] = round(total_dispersion, 4)
            scenario_breakdown[scenario.label] = {
                "pnl": round(total_pnl, 4),
                "probability": round(scenario.probability, 6),
                "horizon_days": scenario.horizon_days,
                "spot_move_pct": round(scenario.spot_move_pct, 6),
                "vol_shift": round(scenario.vol_shift, 6),
                "path_model": scenario.path_model,
                "model_dispersion": round(total_dispersion, 4),
                "models_used": sorted(models_used),
            }

        if not scenario_pnls:
            continue

        if any(scenario_pnls.get(label, float("-inf")) < threshold for label, threshold in required.items()):
            continue

        expected_value = sum(
            scenario.probability * scenario_pnls[scenario.label]
            for scenario in scenarios
        )
        probability_of_loss = sum(
            scenario.probability
            for scenario in scenarios
            if scenario_pnls[scenario.label] < 0
        )
        probability_of_profit = sum(
            scenario.probability
            for scenario in scenarios
            if scenario_pnls[scenario.label] > 0
        )
        downside_prob = probability_of_loss
        expected_shortfall = 0.0
        if downside_prob > 0:
            expected_shortfall = sum(
                scenario.probability * scenario_pnls[scenario.label]
                for scenario in scenarios
                if scenario_pnls[scenario.label] < 0
            ) / downside_prob

        max_loss = abs(min(scenario_pnls.values()))
        capital_at_risk = _capital_at_risk(candidate, scenario_pnls)
        model_uncertainty_penalty = sum(
            scenario.probability * scenario_dispersion[scenario.label]
            for scenario in scenarios
        )
        score = expected_value - _assignment_penalty(candidate)

        results.append({
            "family": candidate.family,
            "kernel": candidate.kernel,
            "name": candidate.name,
            "entry_style": candidate.entry_style,
            "path_model_required": candidate.path_model_required,
            "assignment_risk": candidate.assignment_risk,
            "canonical_id": candidate.canonical_id,
            "estimated_net_debit": candidate.estimated_net_debit,
            "anchor_source": candidate.anchor_source,
            "anchor_label": candidate.anchor_label,
            "anchor_price": candidate.anchor_price,
            "thesis_tags": list(candidate.thesis_tags),
            "notes": list(candidate.notes),
            "legs": [leg.to_dict() for leg in candidate.legs],
            "scenario_pnls": {
                label: round(value, 2)
                for label, value in scenario_pnls.items()
            },
            "scenario_breakdown": scenario_breakdown,
            "expected_value": round(expected_value, 2),
            "return_on_capital": round(expected_value / capital_at_risk, 4),
            "capital_at_risk": round(capital_at_risk, 2),
            "max_loss": round(max_loss, 2),
            "probability_of_loss": round(probability_of_loss, 6),
            "probability_of_profit": round(probability_of_profit, 6),
            "expected_shortfall": round(expected_shortfall, 2),
            "model_uncertainty_penalty": round(model_uncertainty_penalty, 2),
            "score": round(score, 2),
        })

    results.sort(
        key=lambda item: (
            item["expected_value"],
            item["return_on_capital"],
            -item["probability_of_loss"],
        ),
        reverse=True,
    )
    for idx, item in enumerate(results, start=1):
        item["rank"] = idx
    return results


def run_scored_stratoforge(
    thesis: ThesisSchema,
    full_chain: ChainIndex,
    *,
    risk_free_rate: float = 0.045,
    dividend_yield: float = 0.0,
    use_calibrations: bool = True,
) -> dict[str, Any]:
    search_space = build_search_space(thesis, full_chain)
    relevant_chain = build_relevant_subchain(thesis, full_chain, search_space)
    grammars = active_grammars(thesis)
    candidates = generate_candidate_universe(
        thesis=thesis,
        chain_index=relevant_chain,
        search_space=search_space,
        grammars=grammars,
    )
    scenarios = build_scenario_nodes(thesis)

    calibrations = (
        calibrate_model_suite(
            relevant_chain,
            asof_date=thesis.asof_date,
            spot=thesis.spot,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
        )
        if use_calibrations
        else {}
    )
    contract_tensor = build_contract_scenario_tensor(
        relevant_chain,
        scenarios=scenarios,
        asof_date=thesis.asof_date,
        spot_now=thesis.spot,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        calibrations=calibrations,
    )
    ranked = score_candidate_universe(
        candidates,
        contract_tensor=contract_tensor,
        scenarios=scenarios,
        required_pnl_at=thesis.constraints.required_pnl_at,
    )

    return {
        "generated_at": date.today().isoformat(),
        "thesis": thesis.to_dict(),
        "search_space": search_space.to_dict(),
        "candidate_count": len(candidates),
        "ranked_candidate_count": len(ranked),
        "unranked_filtered_out": len(candidates) - len(ranked),
        "scenario_nodes": [
            {
                "label": scenario.label,
                "horizon_days": scenario.horizon_days,
                "probability": round(scenario.probability, 6),
                "spot_move_pct": round(scenario.spot_move_pct, 6),
                "target_spot": round(thesis.spot * (1.0 + scenario.spot_move_pct), 4),
                "vol_shift": round(scenario.vol_shift, 6),
                "path_model": scenario.path_model,
            }
            for scenario in scenarios
        ],
        "calibration_summary": {
            name: {
                "model": result.model,
                "rmse": result.rmse,
                "max_error": result.max_error,
                "n_quotes": result.n_quotes,
            }
            for name, result in calibrations.items()
        },
        "contract_tensor_contract_count": len(contract_tensor),
        "ranked_candidates": ranked,
    }
