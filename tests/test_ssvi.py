from __future__ import annotations

from datetime import date, timedelta
import math
import unittest

from stratoforge.domain.contracts import ChainIndex, OptionContract
from stratoforge.domain.scenario_contract import ScenarioNode
from stratoforge.scoring import build_contract_scenario_tensor
from stratoforge.surface.arb_checks import run_basic_ssvi_checks
from stratoforge.surface.ssvi import ssvi_total_variance
from stratoforge.surface.ssvi_fit import fit_power_law_ssvi
from stratoforge.surface.surface_state import SSVIParameters, SSVISliceState, SSVISurfaceState


class SSVITests(unittest.TestCase):
    def test_ssvi_total_variance_is_positive(self) -> None:
        params = SSVIParameters(rho=-0.4, eta=1.2, lam=0.2)
        total_variance = ssvi_total_variance(log_moneyness=-0.15, theta=0.04, params=params)
        self.assertGreater(total_variance, 0.0)

    def test_basic_ssvi_checks_flag_decreasing_theta(self) -> None:
        params = SSVIParameters(rho=-0.3, eta=1.0, lam=0.2)
        surface_state = SSVISurfaceState(
            symbol="SPY",
            asof_date=date(2026, 3, 22),
            parameters=params,
            slices=(
                SSVISliceState(
                    expiry=date(2026, 4, 1),
                    time_to_expiry=10 / 365,
                    forward=100.0,
                    theta=0.05,
                    atm_iv=math.sqrt(0.05 / (10 / 365)),
                    quote_count=5,
                ),
                SSVISliceState(
                    expiry=date(2026, 4, 15),
                    time_to_expiry=24 / 365,
                    forward=100.0,
                    theta=0.04,
                    atm_iv=math.sqrt(0.04 / (24 / 365)),
                    quote_count=5,
                ),
            ),
        )
        report = run_basic_ssvi_checks(surface_state)
        self.assertFalse(report.calendar_monotonicity_ok)
        self.assertFalse(report.passed)

    def test_fit_power_law_ssvi_recovers_synthetic_surface(self) -> None:
        asof_date = date(2026, 3, 22)
        spot = 100.0
        params = SSVIParameters(rho=-0.35, eta=1.1, lam=0.2)
        theta_by_expiry = {
            asof_date + timedelta(days=14): 0.02,
            asof_date + timedelta(days=35): 0.04,
            asof_date + timedelta(days=70): 0.07,
        }
        contracts: list[OptionContract] = []
        for expiry, theta in theta_by_expiry.items():
            time_to_expiry = max((expiry - asof_date).days, 1) / 365.0
            for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
                log_moneyness = math.log(strike / spot)
                total_variance = ssvi_total_variance(log_moneyness, theta, params)
                iv = math.sqrt(total_variance / time_to_expiry)
                contracts.append(
                    OptionContract(
                        symbol="SPY",
                        expiry=expiry,
                        strike=strike,
                        right="P",
                        bid=1.0,
                        ask=1.02,
                        mid=1.01,
                        iv=iv,
                    )
                )

        fit = fit_power_law_ssvi(
            ChainIndex(tuple(contracts)),
            symbol="SPY",
            asof_date=asof_date,
            spot=spot,
            risk_free_rate=0.0,
            dividend_yield=0.0,
            min_quotes_per_expiry=5,
        )

        self.assertTrue(fit.success)
        self.assertLess(fit.rmse_iv, 1e-4)
        self.assertAlmostEqual(fit.surface_state.parameters.rho, params.rho, places=2)
        self.assertAlmostEqual(fit.surface_state.parameters.eta, params.eta, places=1)
        self.assertAlmostEqual(fit.surface_state.parameters.lam, params.lam, places=2)

    def test_surface_fit_flows_into_contract_tensor(self) -> None:
        asof_date = date(2026, 3, 22)
        spot = 100.0
        params = SSVIParameters(rho=-0.35, eta=1.1, lam=0.2)
        expiry = asof_date + timedelta(days=35)
        theta = 0.04
        contracts: list[OptionContract] = []
        for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
            time_to_expiry = 35 / 365.0
            log_moneyness = math.log(strike / spot)
            total_variance = ssvi_total_variance(log_moneyness, theta, params)
            iv = math.sqrt(total_variance / time_to_expiry)
            contracts.append(
                OptionContract(
                    symbol="SPY",
                    expiry=expiry,
                    strike=strike,
                    right="P",
                    bid=1.0,
                    ask=1.02,
                    mid=1.01,
                    iv=iv,
                )
            )

        chain = ChainIndex(tuple(contracts))
        fit = fit_power_law_ssvi(
            chain,
            symbol="SPY",
            asof_date=asof_date,
            spot=spot,
            min_quotes_per_expiry=5,
        )
        tensor = build_contract_scenario_tensor(
            chain,
            scenarios=(ScenarioNode(label="base", horizon_days=5, probability=1.0, spot_move_pct=-0.05),),
            asof_date=asof_date,
            spot_now=spot,
            risk_free_rate=0.0,
            calibrations={},
            surface_fit=fit,
        )

        entry = tensor[f"{expiry.isoformat()}|P|100"]["base"]
        self.assertIn("SSVI", entry["model_values"])
        self.assertEqual(entry["models_used"], ["BS"])


if __name__ == "__main__":
    unittest.main()
