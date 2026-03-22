from __future__ import annotations

import math

from stratoforge.surface.surface_state import SSVIParameters


MIN_THETA = 1e-8


def ssvi_phi(theta: float, params: SSVIParameters) -> float:
    theta_safe = max(theta, MIN_THETA)
    return params.eta * (theta_safe ** (-params.lam))


def ssvi_total_variance(log_moneyness: float, theta: float, params: SSVIParameters) -> float:
    theta_safe = max(theta, MIN_THETA)
    phi_theta = ssvi_phi(theta_safe, params)
    shifted_k = phi_theta * log_moneyness + params.rho
    radical = math.sqrt((shifted_k * shifted_k) + (1.0 - params.rho * params.rho))
    total_variance = 0.5 * theta_safe * (1.0 + params.rho * phi_theta * log_moneyness + radical)
    return max(total_variance, 0.0)


def ssvi_implied_vol(log_moneyness: float, theta: float, time_to_expiry: float, params: SSVIParameters) -> float:
    if time_to_expiry <= 0:
        raise ValueError("time_to_expiry must be positive for SSVI implied volatility.")
    total_variance = ssvi_total_variance(log_moneyness, theta, params)
    return math.sqrt(total_variance / time_to_expiry)
