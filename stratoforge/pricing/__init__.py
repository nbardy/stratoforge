"""Reusable option pricing library for quotes, models, and exit proposals."""

from .bates import (
    BatesParams,
    bates_call,
    bates_call_fixed_grid,
    bates_price,
    bates_price_fixed_grid,
    bates_put,
    bates_put_fixed_grid,
)
from .black_scholes import (
    bs_call,
    bs_delta_call,
    bs_delta_put,
    bs_gamma,
    bs_put,
    implied_volatility_from_price,
    option_delta,
    option_price,
)
from .exit import price_option_exit
from .heston import (
    HestonParams,
    heston_call,
    heston_call_fixed_grid,
    heston_price,
    heston_price_fixed_grid,
    heston_put,
    heston_put_fixed_grid,
)
from .limits import (
    TICK_SIZE,
    LimitPriceResult,
    build_exit_tranches,
    limit_price,
    limit_price_put,
    recommend_limit,
    tranche_ladder,
)
from .merton_jump import (
    MJDParams,
    compare_all_models,
    mjd_call,
    mjd_price,
    mjd_put,
)
from .models import (
    OptionContractSpec,
    OptionMarketSnapshot,
    dte_and_time_to_expiry,
    normalize_expiry,
)
from .probe import build_probe_trades, price_option_probe
from .simulation import mc_option_pnl
from .variance_gamma import VGParams, vg_call, vg_price, vg_put

try:
    from .weekly import (
        CoverBucket,
        covered_buckets_for_strike,
        fetch_weekly_candidates,
        load_cover_inventory,
        nearest_weekly_expiry,
        project_weekly_candidate_scenario,
        probe_steps_for_price,
        realized_volatility,
        safe_cover_quantity,
    )
except ModuleNotFoundError as exc:
    if exc.name != "pandas":
        raise

    CoverBucket = object  # type: ignore[assignment]

    def _missing_weekly(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ImportError("pandas is required for stratoforge.pricing.weekly helpers")

    covered_buckets_for_strike = _missing_weekly
    fetch_weekly_candidates = _missing_weekly
    load_cover_inventory = _missing_weekly
    nearest_weekly_expiry = _missing_weekly
    project_weekly_candidate_scenario = _missing_weekly
    probe_steps_for_price = _missing_weekly
    realized_volatility = _missing_weekly
    safe_cover_quantity = _missing_weekly

__all__ = [
    "TICK_SIZE",
    "CoverBucket",
    "BatesParams",
    "HestonParams",
    "LimitPriceResult",
    "MJDParams",
    "OptionContractSpec",
    "OptionMarketSnapshot",
    "VGParams",
    "bates_call",
    "bates_call_fixed_grid",
    "bates_price",
    "bates_price_fixed_grid",
    "bates_put",
    "bates_put_fixed_grid",
    "bs_call",
    "bs_delta_call",
    "bs_delta_put",
    "bs_gamma",
    "bs_put",
    "build_exit_tranches",
    "build_probe_trades",
    "compare_all_models",
    "covered_buckets_for_strike",
    "dte_and_time_to_expiry",
    "fetch_weekly_candidates",
    "heston_call",
    "heston_call_fixed_grid",
    "heston_price",
    "heston_price_fixed_grid",
    "heston_put",
    "heston_put_fixed_grid",
    "implied_volatility_from_price",
    "limit_price",
    "limit_price_put",
    "load_cover_inventory",
    "mc_option_pnl",
    "mjd_call",
    "mjd_price",
    "mjd_put",
    "nearest_weekly_expiry",
    "normalize_expiry",
    "option_delta",
    "option_price",
    "price_option_exit",
    "price_option_probe",
    "project_weekly_candidate_scenario",
    "probe_steps_for_price",
    "realized_volatility",
    "recommend_limit",
    "safe_cover_quantity",
    "tranche_ladder",
    "vg_call",
    "vg_price",
    "vg_put",
]
