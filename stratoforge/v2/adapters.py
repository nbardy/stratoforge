from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

from stratoforge.domain.contracts import OptionContract, load_option_contracts
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.v2.contracts import (
    ContractSnapshot,
    ForecastBranch,
    MacroForecast,
    MarketSnapshot,
    ObjectiveSpec,
    OptionInstrument,
    QuoteQuality,
    QuoteSnapshot,
    RunContext,
    StratoforgeRunRequest,
    SurfaceTransform,
    UnderlyingRef,
)


def _digest_json(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _parse_quote_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _contract_id(contract: OptionContract) -> str:
    return "|".join(
        (
            contract.symbol,
            contract.expiry.isoformat(),
            contract.right,
            f"{contract.strike:g}",
            contract.exchange,
            contract.local_symbol or "",
            str(contract.multiplier),
        )
    )


def _quote_quality(contract: OptionContract, fallback: QuoteQuality) -> QuoteQuality:
    if contract.bid > 0 and contract.ask > 0 and contract.mid > 0:
        return fallback
    if contract.mid > 0 or contract.last > 0:
        return "fallback"
    return "missing"


def snapshot_from_legacy_contracts(
    *,
    thesis: ThesisSchema,
    contracts: Iterable[OptionContract],
    source: str,
    quote_quality: QuoteQuality = "delayed",
) -> MarketSnapshot:
    underlying = UnderlyingRef(symbol=thesis.symbol)
    snapshots: list[ContractSnapshot] = []
    for contract in contracts:
        contract_id = _contract_id(contract)
        snapshots.append(
            ContractSnapshot(
                contract_id=contract_id,
                instrument=OptionInstrument(
                    symbol=contract.symbol,
                    expiry=contract.expiry,
                    strike=contract.strike,
                    right=contract.right,
                    exchange=contract.exchange,
                    currency="USD",
                    multiplier=contract.multiplier,
                    local_symbol=contract.local_symbol,
                ),
                quote=QuoteSnapshot(
                    bid=contract.bid,
                    ask=contract.ask,
                    mid=contract.mid,
                    last=contract.last,
                    iv=contract.iv,
                    delta=contract.delta,
                    gamma=contract.gamma,
                    theta=contract.theta,
                    vega=contract.vega,
                    open_interest=contract.open_interest,
                    volume=contract.volume,
                    quote_time=_parse_quote_time(contract.quote_ts),
                    provider=source,
                    quality=_quote_quality(contract, quote_quality),
                ),
            )
        )
    return MarketSnapshot(
        snapshot_id=_digest_json([item.contract_id for item in snapshots]),
        underlying=underlying,
        spot=thesis.spot,
        asof_time=datetime.combine(thesis.asof_date, datetime.min.time(), tzinfo=timezone.utc),
        source=source,
        quote_quality=quote_quality,
        risk_free_rate=0.045,
        dividend_yield=0.0,
        contracts=tuple(snapshots),
    )


def request_from_legacy(
    *,
    thesis: ThesisSchema,
    contracts: Iterable[OptionContract],
    thesis_path: str | Path | None = None,
    chain_path: str | Path | None = None,
    quote_quality: QuoteQuality = "delayed",
    source: str = "legacy",
) -> StratoforgeRunRequest:
    branch_total = sum(branch.probability for branch in thesis.branches)
    probability_scale = branch_total if branch_total > 0 else 1.0
    forecast_branches = []
    surface_transforms = []
    for branch in thesis.branches:
        probability = branch.probability / probability_scale
        forecast_branches.append(
            ForecastBranch(
                label=branch.label,
                probability=probability,
                horizon_days=branch.horizon_days,
                path_model=branch.path_model,
                spot_return=branch.move_pct,
                vol_shift=branch.vol_shift,
                skew_shift=branch.skew_shift,
            )
        )
        surface_transforms.append(
            SurfaceTransform(
                branch_label=branch.label,
                atm_vol_shift=branch.vol_shift,
                skew_shift=branch.skew_shift,
            )
        )

    underlying = UnderlyingRef(symbol=thesis.symbol)
    snapshot = snapshot_from_legacy_contracts(
        thesis=thesis,
        contracts=contracts,
        source=source,
        quote_quality=quote_quality,
    )
    run_key = _digest_json(
        {
            "thesis": thesis.to_dict(),
            "snapshot": snapshot.snapshot_id,
            "thesis_path": str(thesis_path or ""),
            "chain_path": str(chain_path or ""),
        }
    )
    return StratoforgeRunRequest(
        context=RunContext(
            run_id=f"sf2-{run_key}",
            asof_date=thesis.asof_date,
            source=source,
            notes=tuple(
                item
                for item in (
                    f"legacy_thesis_path={thesis_path}" if thesis_path else "",
                    f"legacy_chain_path={chain_path}" if chain_path else "",
                )
                if item
            ),
        ),
        forecast=MacroForecast(
            underlying=underlying,
            objective=thesis.objective,
            intent="research",
            thesis="; ".join(thesis.notes) if thesis.notes else f"{thesis.symbol} {thesis.objective}",
            branches=tuple(forecast_branches),
            objective_spec=ObjectiveSpec(
                objective=thesis.objective,
                primary_metric=(
                    "drawdown_coverage"
                    if thesis.objective in {"instant_crash", "hold_down"}
                    else "return_on_capital"
                ),
            ),
            surface_transforms=tuple(surface_transforms),
            tags=tuple(thesis.allowed_families or ()),
        ),
        market_snapshot=snapshot,
    )


def load_legacy_request(
    *,
    thesis_path: str | Path,
    chain_path: str | Path,
    quote_quality: QuoteQuality = "delayed",
) -> StratoforgeRunRequest:
    source = Path(thesis_path)
    with source.open(encoding="utf-8") as handle:
        thesis = ThesisSchema.from_dict(json.load(handle))
    contracts = load_option_contracts(chain_path)
    return request_from_legacy(
        thesis=thesis,
        contracts=contracts,
        thesis_path=thesis_path,
        chain_path=chain_path,
        quote_quality=quote_quality,
        source="legacy_json",
    )
