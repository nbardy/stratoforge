"""
Bates stochastic volatility with jumps option pricing model.

This extends Heston by multiplying the Heston characteristic function by a
Merton-style lognormal jump factor. It keeps the Heston stochastic-volatility
structure while adding explicit downside jump risk.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from .heston import (
    HestonParams,
    _heston_characteristic_function_cached,
    _heston_characteristic_function_vectorized,
    heston_call,
    heston_price,
)


@dataclass(frozen=True)
class BatesParams:
    """Bates model parameters: Heston plus lognormal jumps."""

    v0: float
    theta: float
    kappa: float
    xi: float
    rho: float
    lam: float
    mu_j: float
    sigma_j: float

    @property
    def heston_params(self) -> HestonParams:
        return HestonParams(
            v0=self.v0,
            theta=self.theta,
            kappa=self.kappa,
            xi=self.xi,
            rho=self.rho,
        )

    @property
    def mean_jump_compensation(self) -> float:
        return math.exp(self.mu_j + 0.5 * self.sigma_j * self.sigma_j) - 1.0


def _bates_characteristic_function_cached(
    u: complex,
    log_spot: float,
    T: float,
    r: float,
    q: float,
    params: BatesParams,
) -> complex:
    heston_cf = _heston_characteristic_function_cached(
        u,
        log_spot,
        T,
        r,
        q,
        params.heston_params,
    )
    if params.lam <= 1e-12:
        return heston_cf

    jump_term = cmath.exp(
        params.lam
        * T
        * (
            cmath.exp(1j * u * params.mu_j - 0.5 * params.sigma_j * params.sigma_j * u * u)
            - 1.0
            - 1j * u * params.mean_jump_compensation
        )
    )
    return heston_cf * jump_term


def _bates_characteristic_function_vectorized(
    u: np.ndarray,
    log_spot: float,
    T: float,
    r: float,
    q: float,
    params: BatesParams,
) -> np.ndarray:
    heston_cf = _heston_characteristic_function_vectorized(
        u,
        log_spot,
        T,
        r,
        q,
        params.heston_params,
    )
    if params.lam <= 1e-12:
        return heston_cf

    jump_term = np.exp(
        params.lam
        * T
        * (
            np.exp(1j * u * params.mu_j - 0.5 * params.sigma_j * params.sigma_j * u * u)
            - 1.0
            - 1j * u * params.mean_jump_compensation
        )
    )
    return heston_cf * jump_term


def bates_call(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    dividend_yield: float = 0.0,
) -> float:
    """Bates model call price via characteristic-function integration."""
    if T <= 0:
        return max(0.0, spot - strike)

    if params.lam <= 1e-12:
        return heston_call(
            spot=spot,
            strike=strike,
            T=T,
            r=r,
            params=params.heston_params,
            dividend_yield=dividend_yield,
        )

    q = dividend_yield
    log_spot = math.log(spot)
    log_strike = math.log(strike)
    discount = math.exp(-r * T)
    cf_neg_i = _bates_characteristic_function_cached(-1j, log_spot, T, r, q, params)

    def integrand_p1(u: float) -> float:
        phi = _bates_characteristic_function_cached(u - 1j, log_spot, T, r, q, params)
        return (cmath.exp(-1j * u * log_strike) * phi / (1j * u * cf_neg_i)).real

    def integrand_p2(u: float) -> float:
        phi = _bates_characteristic_function_cached(u, log_spot, T, r, q, params)
        return (cmath.exp(-1j * u * log_strike) * phi / (1j * u)).real

    p1_integral, _ = quad(integrand_p1, 1e-8, 200, limit=500)
    p2_integral, _ = quad(integrand_p2, 1e-8, 200, limit=500)

    p1 = 0.5 + p1_integral / math.pi
    p2 = 0.5 + p2_integral / math.pi
    call_price = spot * math.exp(-q * T) * p1 - strike * discount * p2
    return max(call_price, 0.0)


def bates_call_fixed_grid(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    dividend_yield: float = 0.0,
    *,
    grid_size: int = 512,
    upper_bound: float = 200.0,
) -> float:
    """Vectorized fixed-grid Bates call price used for fast-path benchmarking."""
    if T <= 0:
        return max(0.0, spot - strike)

    if params.lam <= 1e-12:
        from .heston import heston_call_fixed_grid

        return heston_call_fixed_grid(
            spot,
            strike,
            T,
            r,
            params.heston_params,
            dividend_yield,
            grid_size=grid_size,
            upper_bound=upper_bound,
        )

    q = dividend_yield
    log_spot = math.log(spot)
    log_strike = math.log(strike)
    u = np.linspace(1e-6, upper_bound, grid_size, dtype=float)
    exp_term = np.exp(-1j * u * log_strike)
    cf_neg_i = _bates_characteristic_function_vectorized(np.array([-1j]), log_spot, T, r, q, params)[0]
    phi_p1 = _bates_characteristic_function_vectorized(u - 1j, log_spot, T, r, q, params)
    phi_p2 = _bates_characteristic_function_vectorized(u, log_spot, T, r, q, params)

    integrand_p1 = np.real(exp_term * phi_p1 / (1j * u * cf_neg_i))
    integrand_p2 = np.real(exp_term * phi_p2 / (1j * u))
    p1 = 0.5 + np.trapezoid(integrand_p1, u) / math.pi
    p2 = 0.5 + np.trapezoid(integrand_p2, u) / math.pi
    call_price = spot * math.exp(-q * T) * p1 - strike * math.exp(-r * T) * p2
    return max(float(call_price), 0.0)


def bates_put(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    dividend_yield: float = 0.0,
) -> float:
    """Bates put price via put-call parity."""
    if T <= 0:
        return max(0.0, strike - spot)
    call = bates_call(spot, strike, T, r, params, dividend_yield)
    q = dividend_yield
    return call - spot * math.exp(-q * T) + strike * math.exp(-r * T)


def bates_put_fixed_grid(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    dividend_yield: float = 0.0,
    *,
    grid_size: int = 512,
    upper_bound: float = 200.0,
) -> float:
    """Vectorized fixed-grid Bates put price via put-call parity."""
    if T <= 0:
        return max(0.0, strike - spot)
    call = bates_call_fixed_grid(
        spot,
        strike,
        T,
        r,
        params,
        dividend_yield,
        grid_size=grid_size,
        upper_bound=upper_bound,
    )
    q = dividend_yield
    return call - spot * math.exp(-q * T) + strike * math.exp(-r * T)


def bates_price(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    right: str = "C",
    dividend_yield: float = 0.0,
) -> float:
    """Dispatch to call or put."""
    if right.upper() == "C":
        return bates_call(spot, strike, T, r, params, dividend_yield)
    return bates_put(spot, strike, T, r, params, dividend_yield)


def bates_price_fixed_grid(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    right: str = "C",
    dividend_yield: float = 0.0,
    *,
    grid_size: int = 512,
    upper_bound: float = 200.0,
) -> float:
    """Dispatch to the fixed-grid Bates pricer."""
    if right.upper() == "C":
        return bates_call_fixed_grid(
            spot,
            strike,
            T,
            r,
            params,
            dividend_yield,
            grid_size=grid_size,
            upper_bound=upper_bound,
        )
    return bates_put_fixed_grid(
        spot,
        strike,
        T,
        r,
        params,
        dividend_yield,
        grid_size=grid_size,
        upper_bound=upper_bound,
    )


def bates_vs_heston(
    spot: float,
    strike: float,
    T: float,
    r: float,
    params: BatesParams,
    right: str = "C",
    dividend_yield: float = 0.0,
) -> dict[str, float]:
    """Quick comparison helper used in tests and ad hoc benchmarking."""
    heston = heston_price(spot, strike, T, r, params.heston_params, right, dividend_yield)
    bates = bates_price(spot, strike, T, r, params, right, dividend_yield)
    return {
        "heston_price": round(heston, 6),
        "bates_price": round(bates, 6),
        "jump_premium": round(bates - heston, 6),
    }
