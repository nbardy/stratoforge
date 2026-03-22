from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from stratoforge.domain.contracts import ChainIndex
from stratoforge.surface.arb_checks import SSVIBasicArbitrageReport, run_basic_ssvi_checks
from stratoforge.surface.ssvi import ssvi_implied_vol, ssvi_total_variance
from stratoforge.surface.surface_state import SSVIParameters, SSVIQuote, SSVISliceState, SSVISurfaceState


@dataclass(frozen=True)
class SSVIFitResult:
    surface_state: SSVISurfaceState
    quote_count: int
    rmse_total_variance: float
    rmse_iv: float
    max_abs_iv_error: float
    success: bool
    message: str
    nfev: int
    njev: int | None
    arbitrage_report: SSVIBasicArbitrageReport
    per_quote_errors: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_state": self.surface_state.to_dict(),
            "quote_count": self.quote_count,
            "rmse_total_variance": self.rmse_total_variance,
            "rmse_iv": self.rmse_iv,
            "max_abs_iv_error": self.max_abs_iv_error,
            "success": self.success,
            "message": self.message,
            "nfev": self.nfev,
            "njev": self.njev,
            "arbitrage_report": {
                "passed": self.arbitrage_report.passed,
                "parameter_bounds_ok": self.arbitrage_report.parameter_bounds_ok,
                "calendar_monotonicity_ok": self.arbitrage_report.calendar_monotonicity_ok,
                "positive_total_variance_ok": self.arbitrage_report.positive_total_variance_ok,
                "notes": list(self.arbitrage_report.notes),
            },
            "per_quote_errors": list(self.per_quote_errors),
        }


def _forward_price(spot: float, time_to_expiry: float, risk_free_rate: float, dividend_yield: float) -> float:
    return spot * math.exp((risk_free_rate - dividend_yield) * time_to_expiry)


def build_ssvi_quotes(
    chain_index: ChainIndex,
    *,
    asof_date: date,
    spot: float,
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
    max_bid_ask_pct: float = 0.25,
) -> tuple[SSVIQuote, ...]:
    quotes: list[SSVIQuote] = []
    for contract in chain_index.all_contracts():
        dte = max((contract.expiry - asof_date).days, 0)
        if dte <= 0 or contract.iv is None or contract.iv <= 0 or contract.mid <= 0:
            continue
        if contract.bid_ask_pct > max_bid_ask_pct:
            continue
        time_to_expiry = dte / 365.0
        forward = _forward_price(spot, time_to_expiry, risk_free_rate, dividend_yield)
        log_moneyness = math.log(contract.strike / forward)
        total_variance = (contract.iv**2) * time_to_expiry
        quotes.append(
            SSVIQuote(
                expiry=contract.expiry,
                time_to_expiry=time_to_expiry,
                strike=contract.strike,
                right=contract.right,
                forward=forward,
                log_moneyness=log_moneyness,
                total_variance=total_variance,
                iv=contract.iv,
                market_price=contract.mid,
                bid_ask_pct=contract.bid_ask_pct,
                open_interest=contract.open_interest,
                volume=contract.volume,
            )
        )
    return tuple(sorted(quotes, key=lambda quote: (quote.expiry, quote.strike, quote.right)))


def _infer_slice_states(quotes: tuple[SSVIQuote, ...], *, min_quotes_per_expiry: int) -> tuple[SSVISliceState, ...]:
    grouped: dict[date, list[SSVIQuote]] = {}
    for quote in quotes:
        grouped.setdefault(quote.expiry, []).append(quote)

    slices: list[SSVISliceState] = []
    for expiry, expiry_quotes in sorted(grouped.items()):
        if len(expiry_quotes) < min_quotes_per_expiry:
            continue
        atm_quote = min(expiry_quotes, key=lambda quote: abs(quote.log_moneyness))
        theta = atm_quote.total_variance
        slices.append(
            SSVISliceState(
                expiry=expiry,
                time_to_expiry=atm_quote.time_to_expiry,
                forward=atm_quote.forward,
                theta=theta,
                atm_iv=atm_quote.iv,
                quote_count=len(expiry_quotes),
            )
        )
    return tuple(slices)


def fit_power_law_ssvi(
    chain_index: ChainIndex,
    *,
    symbol: str,
    asof_date: date,
    spot: float,
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
    min_quotes_per_expiry: int = 5,
    max_bid_ask_pct: float = 0.25,
) -> SSVIFitResult:
    quotes = build_ssvi_quotes(
        chain_index,
        asof_date=asof_date,
        spot=spot,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        max_bid_ask_pct=max_bid_ask_pct,
    )
    slices = _infer_slice_states(quotes, min_quotes_per_expiry=min_quotes_per_expiry)
    if not slices:
        raise ValueError("Not enough liquid IV quotes to fit SSVI.")

    theta_by_expiry = {slice_state.expiry: slice_state.theta for slice_state in slices}
    fit_quotes = tuple(quote for quote in quotes if quote.expiry in theta_by_expiry)
    if len(fit_quotes) < 3:
        raise ValueError("Need at least three quotes across valid expiries to fit SSVI.")

    def residuals(x: np.ndarray) -> np.ndarray:
        params = SSVIParameters(rho=float(x[0]), eta=float(x[1]), lam=float(x[2]))
        values = [
            ssvi_total_variance(quote.log_moneyness, theta_by_expiry[quote.expiry], params) - quote.total_variance
            for quote in fit_quotes
        ]
        return np.array(values, dtype=float)

    result = least_squares(
        residuals,
        x0=np.array([-0.4, 1.0, 0.25], dtype=float),
        bounds=(np.array([-0.999, 1e-4, 0.0]), np.array([0.999, 50.0, 0.5])),
        method="trf",
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=200,
    )

    params = SSVIParameters(rho=float(result.x[0]), eta=float(result.x[1]), lam=float(result.x[2]))
    surface_state = SSVISurfaceState(symbol=symbol, asof_date=asof_date, parameters=params, slices=slices)
    arb_report = run_basic_ssvi_checks(surface_state)

    total_variance_errors: list[float] = []
    iv_errors: list[float] = []
    per_quote_errors: list[dict[str, Any]] = []
    for quote in fit_quotes:
        theta = theta_by_expiry[quote.expiry]
        model_total_variance = ssvi_total_variance(quote.log_moneyness, theta, params)
        model_iv = ssvi_implied_vol(quote.log_moneyness, theta, quote.time_to_expiry, params)
        total_variance_error = model_total_variance - quote.total_variance
        iv_error = model_iv - quote.iv
        total_variance_errors.append(total_variance_error)
        iv_errors.append(iv_error)
        per_quote_errors.append(
            {
                "expiry": quote.expiry.isoformat(),
                "strike": quote.strike,
                "right": quote.right,
                "log_moneyness": round(quote.log_moneyness, 6),
                "market_iv": round(quote.iv, 6),
                "model_iv": round(model_iv, 6),
                "iv_error": round(iv_error, 6),
                "market_total_variance": round(quote.total_variance, 6),
                "model_total_variance": round(model_total_variance, 6),
                "total_variance_error": round(total_variance_error, 6),
            }
        )

    rmse_total_variance = math.sqrt(sum(error * error for error in total_variance_errors) / len(total_variance_errors))
    rmse_iv = math.sqrt(sum(error * error for error in iv_errors) / len(iv_errors))
    return SSVIFitResult(
        surface_state=surface_state,
        quote_count=len(fit_quotes),
        rmse_total_variance=round(rmse_total_variance, 8),
        rmse_iv=round(rmse_iv, 8),
        max_abs_iv_error=round(max(abs(error) for error in iv_errors), 8),
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        njev=int(result.njev) if result.njev is not None else None,
        arbitrage_report=arb_report,
        per_quote_errors=tuple(per_quote_errors),
    )
