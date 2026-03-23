from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stratoforge.pricing.bates import BatesParams
from stratoforge.pricing.calibration_cache import CalibrationCache, CalibrationCacheEntry, build_calibration_key


class CalibrationCacheScopingTests(unittest.TestCase):
    def test_latest_for_model_is_scoped_by_asset(self) -> None:
        quotes_spy_old = (
            {"strike": 100.0, "time_to_expiry": 0.10, "market_price": 5.0, "right": "P", "weight": 1.0},
        )
        quotes_spy_new = (
            {"strike": 100.0, "time_to_expiry": 0.10, "market_price": 5.5, "right": "P", "weight": 1.0},
        )
        quotes_ewy = (
            {"strike": 100.0, "time_to_expiry": 0.10, "market_price": 4.5, "right": "P", "weight": 1.0},
        )
        key_spy_old = build_calibration_key(
            model="Bates",
            scope_id="SPY",
            spot=658.0,
            risk_free_rate=0.045,
            dividend_yield=0.01,
            quotes=quotes_spy_old,
        )
        key_spy_new = build_calibration_key(
            model="Bates",
            scope_id="SPY",
            spot=658.0,
            risk_free_rate=0.045,
            dividend_yield=0.01,
            quotes=quotes_spy_new,
        )
        key_ewy = build_calibration_key(
            model="Bates",
            scope_id="EWY",
            spot=658.0,
            risk_free_rate=0.045,
            dividend_yield=0.01,
            quotes=quotes_ewy,
        )

        with TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "calibration_cache.json"
            cache = CalibrationCache(cache_path)
            cache._entries[key_spy_old.cache_id()] = CalibrationCacheEntry(
                key=key_spy_old,
                params=BatesParams(v0=0.1, theta=0.2, kappa=1.0, xi=0.3, rho=-0.4, lam=0.5, mu_j=-0.05, sigma_j=0.1),
                diagnostics={"rmse": 0.2, "max_error": 0.3, "n_quotes": 1, "model": "Bates"},
                quote_slice=quotes_spy_old,
                created_at="2026-03-22T10:00:00+00:00",
            )
            cache._entries[key_ewy.cache_id()] = CalibrationCacheEntry(
                key=key_ewy,
                params=BatesParams(v0=0.11, theta=0.21, kappa=1.1, xi=0.31, rho=-0.41, lam=0.6, mu_j=-0.06, sigma_j=0.11),
                diagnostics={"rmse": 0.1, "max_error": 0.2, "n_quotes": 1, "model": "Bates"},
                quote_slice=quotes_ewy,
                created_at="2026-03-25T10:00:00+00:00",
            )
            cache._entries[key_spy_new.cache_id()] = CalibrationCacheEntry(
                key=key_spy_new,
                params=BatesParams(v0=0.12, theta=0.22, kappa=1.2, xi=0.32, rho=-0.42, lam=0.7, mu_j=-0.07, sigma_j=0.12),
                diagnostics={"rmse": 0.05, "max_error": 0.1, "n_quotes": 1, "model": "Bates"},
                quote_slice=quotes_spy_new,
                created_at="2026-03-24T10:00:00+00:00",
            )
            cache.save()

            reloaded = CalibrationCache.load(cache_path)

        spy_entry = reloaded.latest_for_model("Bates", scope_id="SPY")
        overall_entry = reloaded.latest_for_model("Bates")

        self.assertIsNotNone(spy_entry)
        self.assertIsNotNone(overall_entry)
        self.assertEqual(spy_entry.key.scope_id, "SPY")
        self.assertEqual(spy_entry.params.v0, 0.12)
        self.assertEqual(overall_entry.key.scope_id, "EWY")
        self.assertEqual(overall_entry.params.v0, 0.11)


if __name__ == "__main__":
    unittest.main()
