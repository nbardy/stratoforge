"""
Model calibration — fit parameters to observed market option prices.

Instead of guessing params, minimize pricing error across multiple
strikes/expiries from the actual option chain. This is the ONLY way
to get model prices you can trust.

Usage:
    from stratoforge.pricing.calibrate import calibrate_heston, calibrate_vg, calibrate_mjd

    # quotes = [(strike, T, market_mid, right), ...]
    params = calibrate_heston(spot, r, quotes)
    # params is a fitted HestonParams with real values

Each calibration returns fitted params + calibration diagnostics
(RMSE, per-strike errors) so you can judge fit quality.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

from .bates import BatesParams, bates_price
from .black_scholes import option_price
from .calibration_cache import CalibrationCache, CalibrationCacheEntry
from .heston import HestonParams, heston_price
from .merton_jump import MJDParams, mjd_price
from .variance_gamma import VGParams, vg_price


@dataclass(frozen=True)
class CalibrationResult:
    """Result of fitting model params to market quotes."""
    params: HestonParams | VGParams | MJDParams | BatesParams
    rmse: float
    max_error: float
    per_strike_errors: list[dict]
    n_quotes: int
    model: str

    def __str__(self) -> str:
        return (
            f"{self.model} calibration: RMSE=${self.rmse:.4f}, "
            f"MaxErr=${self.max_error:.4f}, N={self.n_quotes}\n"
            f"  Params: {self.params}"
        )


@dataclass(frozen=True)
class MarketQuote:
    """A single observed option price for calibration."""
    strike: float
    T: float
    market_price: float
    right: str = "C"
    weight: float = 1.0  # higher weight = more important to fit


DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[3] / "config" / "calibration_cache.json"


def _pricing_errors(
    model_prices: list[float],
    market_prices: list[float],
    weights: list[float],
) -> float:
    """Weighted sum of squared pricing errors."""
    total = 0.0
    for mp, mkt, w in zip(model_prices, market_prices, weights):
        total += w * (mp - mkt) ** 2
    return total


def _weighted_price_residuals(
    model_prices: list[float],
    market_prices: list[float],
    weights: list[float],
) -> np.ndarray:
    return np.array(
        [math.sqrt(w) * (mp - mkt) for mp, mkt, w in zip(model_prices, market_prices, weights)],
        dtype=float,
    )


def _initial_guess_heston(
    spot: float,
    quotes: list[MarketQuote],
    initial_params: HestonParams | None = None,
) -> np.ndarray:
    if initial_params is not None:
        guess = np.array(
            [
                initial_params.v0,
                initial_params.theta,
                initial_params.kappa,
                initial_params.xi,
                initial_params.rho,
            ],
            dtype=float,
        )
    else:
        atm_iv = max(q.market_price for q in quotes) / spot
        guess = np.array([atm_iv**2, atm_iv**2 * 0.5, 2.0, 0.5, -0.5], dtype=float)
    lower = np.array([0.01, 0.01, 0.1, 0.01, -0.99], dtype=float)
    upper = np.array([10.0, 10.0, 20.0, 3.0, 0.0], dtype=float)
    return np.clip(guess, lower + 1e-8, upper - 1e-8)


def _result_diagnostics(result: CalibrationResult) -> dict[str, object]:
    return {
        "model": result.model,
        "rmse": result.rmse,
        "max_error": result.max_error,
        "n_quotes": result.n_quotes,
        "per_strike_errors": result.per_strike_errors,
    }


def _result_from_cache_entry(entry: CalibrationCacheEntry) -> CalibrationResult:
    diagnostics = entry.diagnostics
    return CalibrationResult(
        params=entry.params,
        rmse=float(diagnostics.get("rmse", 0.0)),
        max_error=float(diagnostics.get("max_error", 0.0)),
        per_strike_errors=list(diagnostics.get("per_strike_errors", [])),
        n_quotes=int(diagnostics.get("n_quotes", len(entry.quote_slice))),
        model=str(diagnostics.get("model", entry.key.model)),
    )


def calibrate_heston(
    spot: float,
    r: float,
    quotes: list[MarketQuote],
    dividend_yield: float = 0.0,
    initial_params: HestonParams | None = None,
) -> CalibrationResult:
    """
    Fit Heston params to observed option prices via bounded least squares.

    Optimizes: v0, theta, kappa, xi, rho
    Bounds enforce Feller condition and reasonable ranges.
    """
    market_prices = [q.market_price for q in quotes]
    weights = [q.weight for q in quotes]

    def residuals(x: np.ndarray) -> np.ndarray:
        v0, theta, kappa, xi, rho = x
        params = HestonParams(v0=v0, theta=theta, kappa=kappa, xi=xi, rho=rho)
        model_prices: list[float] = []
        for q in quotes:
            try:
                p = heston_price(spot, q.strike, q.T, r, params, q.right, dividend_yield)
                model_prices.append(p)
            except Exception:
                return np.full(len(quotes), 1e5, dtype=float)
        return _weighted_price_residuals(model_prices, market_prices, weights)

    lower_bounds = np.array([0.01, 0.01, 0.1, 0.01, -0.99], dtype=float)
    upper_bounds = np.array([10.0, 10.0, 20.0, 3.0, 0.0], dtype=float)
    x0 = _initial_guess_heston(spot, quotes, initial_params)

    result = least_squares(
        residuals,
        x0,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        loss="linear",
        f_scale=1.0,
        max_nfev=150,
    )

    fitted = HestonParams(
        v0=float(result.x[0]),
        theta=float(result.x[1]),
        kappa=float(result.x[2]),
        xi=float(result.x[3]),
        rho=float(result.x[4]),
    )

    # Compute per-strike errors
    errors = []
    for q in quotes:
        mp = heston_price(spot, q.strike, q.T, r, fitted, q.right, dividend_yield)
        errors.append({
            "strike": q.strike, "T": round(q.T, 4), "right": q.right,
            "market": round(q.market_price, 4), "model": round(mp, 4),
            "error": round(mp - q.market_price, 4),
        })

    abs_errors = [abs(e["error"]) for e in errors]
    rmse = math.sqrt(sum(e**2 for e in abs_errors) / len(abs_errors))

    return CalibrationResult(
        params=fitted, rmse=round(rmse, 4),
        max_error=round(max(abs_errors), 4),
        per_strike_errors=errors, n_quotes=len(quotes), model="Heston",
    )


def calibrate_vg(
    spot: float,
    r: float,
    quotes: list[MarketQuote],
    dividend_yield: float = 0.0,
    initial_params: VGParams | None = None,
) -> CalibrationResult:
    """Fit VG params (sigma, theta, nu) to observed option prices."""
    market_prices = [q.market_price for q in quotes]
    weights = [q.weight for q in quotes]

    def objective(x: np.ndarray) -> float:
        sigma, theta, nu = x
        # Check VG validity: 1 - theta*nu - 0.5*sigma²*nu > 0
        if 1.0 - theta * nu - 0.5 * sigma**2 * nu <= 0:
            return 1e10
        params = VGParams(sigma=sigma, theta=theta, nu=nu)
        model_prices = []
        for q in quotes:
            try:
                p = vg_price(spot, q.strike, q.T, r, params, q.right, dividend_yield)
                model_prices.append(p)
            except Exception:
                return 1e10
        return _pricing_errors(model_prices, market_prices, weights)

    # Initial guess
    if initial_params is not None:
        x0 = np.array([initial_params.sigma, initial_params.theta, initial_params.nu], dtype=float)
    else:
        x0 = np.array([0.5, -0.1, 0.2], dtype=float)

    bounds = [
        (0.05, 5.0),     # sigma
        (-2.0, 0.0),     # theta (negative skew for equity)
        (0.01, 2.0),     # nu
    ]
    x0 = np.clip(
        x0,
        np.array([bound[0] for bound in bounds], dtype=float) + 1e-8,
        np.array([bound[1] for bound in bounds], dtype=float) - 1e-8,
    )

    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-12})

    fitted = VGParams(sigma=result.x[0], theta=result.x[1], nu=result.x[2])

    errors = []
    for q in quotes:
        mp = vg_price(spot, q.strike, q.T, r, fitted, q.right, dividend_yield)
        errors.append({
            "strike": q.strike, "T": round(q.T, 4), "right": q.right,
            "market": round(q.market_price, 4), "model": round(mp, 4),
            "error": round(mp - q.market_price, 4),
        })

    abs_errors = [abs(e["error"]) for e in errors]
    rmse = math.sqrt(sum(e**2 for e in abs_errors) / len(abs_errors))

    return CalibrationResult(
        params=fitted, rmse=round(rmse, 4),
        max_error=round(max(abs_errors), 4),
        per_strike_errors=errors, n_quotes=len(quotes), model="VG",
    )


def calibrate_mjd(
    spot: float,
    r: float,
    quotes: list[MarketQuote],
    dividend_yield: float = 0.0,
    initial_params: MJDParams | None = None,
) -> CalibrationResult:
    """Fit MJD params (sigma, lam, mu_j, sigma_j) to observed option prices."""
    market_prices = [q.market_price for q in quotes]
    weights = [q.weight for q in quotes]

    def objective(x: np.ndarray) -> float:
        sigma, lam, mu_j, sigma_j = x
        params = MJDParams(sigma=sigma, lam=lam, mu_j=mu_j, sigma_j=sigma_j)
        model_prices = []
        for q in quotes:
            try:
                p = mjd_price(spot, q.strike, q.T, r, params, q.right, dividend_yield)
                model_prices.append(p)
            except Exception:
                return 1e10
        return _pricing_errors(model_prices, market_prices, weights)

    if initial_params is not None:
        x0 = np.array(
            [initial_params.sigma, initial_params.lam, initial_params.mu_j, initial_params.sigma_j],
            dtype=float,
        )
    else:
        x0 = np.array([0.5, 1.0, -0.05, 0.15], dtype=float)

    bounds = [
        (0.05, 5.0),     # sigma
        (0.01, 10.0),    # lam (jumps/year)
        (-0.5, 0.1),     # mu_j (mean jump, usually negative)
        (0.01, 1.0),     # sigma_j (jump vol)
    ]
    x0 = np.clip(
        x0,
        np.array([bound[0] for bound in bounds], dtype=float) + 1e-8,
        np.array([bound[1] for bound in bounds], dtype=float) - 1e-8,
    )

    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-12})

    fitted = MJDParams(
        sigma=result.x[0], lam=result.x[1],
        mu_j=result.x[2], sigma_j=result.x[3],
    )

    errors = []
    for q in quotes:
        mp = mjd_price(spot, q.strike, q.T, r, fitted, q.right, dividend_yield)
        errors.append({
            "strike": q.strike, "T": round(q.T, 4), "right": q.right,
            "market": round(q.market_price, 4), "model": round(mp, 4),
            "error": round(mp - q.market_price, 4),
        })

    abs_errors = [abs(e["error"]) for e in errors]
    rmse = math.sqrt(sum(e**2 for e in abs_errors) / len(abs_errors))

    return CalibrationResult(
        params=fitted, rmse=round(rmse, 4),
        max_error=round(max(abs_errors), 4),
        per_strike_errors=errors, n_quotes=len(quotes), model="MJD",
    )


def calibrate_bates(
    spot: float,
    r: float,
    quotes: list[MarketQuote],
    dividend_yield: float = 0.0,
    initial_params: BatesParams | None = None,
) -> CalibrationResult:
    """Fit Bates params with least-squares on weighted price residuals."""
    market_prices = [q.market_price for q in quotes]
    weights = [q.weight for q in quotes]

    def residuals(x: np.ndarray) -> np.ndarray:
        v0, theta, kappa, xi, rho, lam, mu_j, sigma_j = x
        params = BatesParams(
            v0=v0,
            theta=theta,
            kappa=kappa,
            xi=xi,
            rho=rho,
            lam=lam,
            mu_j=mu_j,
            sigma_j=sigma_j,
        )
        model_prices: list[float] = []
        for q in quotes:
            try:
                model_prices.append(
                    bates_price(spot, q.strike, q.T, r, params, q.right, dividend_yield)
                )
            except Exception:
                return np.full(len(quotes), 1e5, dtype=float)
        return _weighted_price_residuals(model_prices, market_prices, weights)

    if initial_params is not None:
        x0 = np.array(
            [
                initial_params.v0,
                initial_params.theta,
                initial_params.kappa,
                initial_params.xi,
                initial_params.rho,
                initial_params.lam,
                initial_params.mu_j,
                initial_params.sigma_j,
            ],
            dtype=float,
        )
    else:
        atm_iv = max(q.market_price for q in quotes) / spot
        x0 = np.array([
            atm_iv**2,
            atm_iv**2 * 0.75,
            2.0,
            0.5,
            -0.5,
            0.75,
            -0.05,
            0.12,
        ], dtype=float)
    lower_bounds = np.array([0.01, 0.01, 0.1, 0.01, -0.99, 0.0, -0.5, 0.01])
    upper_bounds = np.array([10.0, 10.0, 20.0, 3.0, 0.0, 10.0, 0.1, 1.0])
    x0 = np.clip(x0, lower_bounds + 1e-8, upper_bounds - 1e-8)

    result = least_squares(
        residuals,
        x0,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        loss="linear",
        f_scale=1.0,
        max_nfev=150,
    )

    fitted = BatesParams(
        v0=result.x[0],
        theta=result.x[1],
        kappa=result.x[2],
        xi=result.x[3],
        rho=result.x[4],
        lam=result.x[5],
        mu_j=result.x[6],
        sigma_j=result.x[7],
    )

    errors = []
    for q in quotes:
        mp = bates_price(spot, q.strike, q.T, r, fitted, q.right, dividend_yield)
        errors.append({
            "strike": q.strike, "T": round(q.T, 4), "right": q.right,
            "market": round(q.market_price, 4), "model": round(mp, 4),
            "error": round(mp - q.market_price, 4),
        })

    abs_errors = [abs(e["error"]) for e in errors]
    rmse = math.sqrt(sum(e**2 for e in abs_errors) / len(abs_errors))

    return CalibrationResult(
        params=fitted,
        rmse=round(rmse, 4),
        max_error=round(max(abs_errors), 4),
        per_strike_errors=errors,
        n_quotes=len(quotes),
        model="Bates",
    )


def calibrate_all(
    spot: float,
    r: float,
    quotes: list[MarketQuote],
    dividend_yield: float = 0.0,
    scope_id: str = "",
    cache_path: str | Path | None = DEFAULT_CACHE_PATH,
    use_cache: bool = True,
) -> dict[str, CalibrationResult]:
    """Calibrate all supported structural models and return results keyed by model name."""
    tasks = [
        ("Heston", calibrate_heston),
        ("VG", calibrate_vg),
        ("MJD", calibrate_mjd),
        ("Bates", calibrate_bates),
    ]
    results: dict[str, CalibrationResult] = {}
    cache = CalibrationCache.load(cache_path) if use_cache and cache_path is not None and Path(cache_path).exists() else (
        CalibrationCache(cache_path) if use_cache and cache_path is not None else None
    )
    pending_tasks: list[tuple[str, object, object | None, object | None]] = []

    for name, calibrator in tasks:
        cache_key = (
            cache.make_key(
                model=name,
                scope_id=scope_id,
                spot=spot,
                risk_free_rate=r,
                dividend_yield=dividend_yield,
                quotes=quotes,
            )
            if cache is not None
            else None
        )
        if cache is not None and cache_key is not None:
            cached_entry = cache.get(cache_key)
            if cached_entry is not None:
                results[name] = _result_from_cache_entry(cached_entry)
                continue
            warm_entry = cache.latest_for_model(name, scope_id=scope_id)
            initial_params = warm_entry.params if warm_entry is not None else None
        else:
            initial_params = None
        pending_tasks.append((name, calibrator, cache_key, initial_params))

    if not pending_tasks:
        return results

    if len(pending_tasks) <= 1:
        name, calibrator, cache_key, initial_params = pending_tasks[0]
        try:
            result = calibrator(spot, r, quotes, dividend_yield, initial_params)
            results[name] = result
            if cache is not None and cache_key is not None:
                cache.put(
                    key=cache_key,
                    params=result.params,
                    diagnostics=_result_diagnostics(result),
                    quotes=quotes,
                )
                cache.save()
        except Exception as e:
            print(f"  {name} calibration failed: {e}")
        return results

    max_workers = min(len(pending_tasks), os.cpu_count() or 1)
    if max_workers <= 1:
        for name, calibrator, cache_key, initial_params in pending_tasks:
            try:
                result = calibrator(spot, r, quotes, dividend_yield, initial_params)
                results[name] = result
                if cache is not None and cache_key is not None:
                    cache.put(
                        key=cache_key,
                        params=result.params,
                        diagnostics=_result_diagnostics(result),
                        quotes=quotes,
                    )
            except Exception as e:
                print(f"  {name} calibration failed: {e}")
        if cache is not None and cache_path is not None:
            cache.save()
        return results

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(calibrator, spot, r, quotes, dividend_yield, initial_params): (name, cache_key)
            for name, calibrator, cache_key, initial_params in pending_tasks
        }
        for future in as_completed(future_map):
            name, cache_key = future_map[future]
            try:
                result = future.result()
                results[name] = result
                if cache is not None and cache_key is not None:
                    cache.put(
                        key=cache_key,
                        params=result.params,
                        diagnostics=_result_diagnostics(result),
                        quotes=quotes,
                    )
            except Exception as e:
                print(f"  {name} calibration failed: {e}")
    if cache is not None and cache_path is not None:
        cache.save()
    return results
