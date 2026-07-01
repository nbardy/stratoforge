from __future__ import annotations

from datetime import date, datetime
import unittest

from stratoforge.v2.contracts import (
    ContractSnapshot,
    ConstraintSet,
    ForecastBranch,
    MacroForecast,
    MarketSnapshot,
    ModelPolicy,
    OptionInstrument,
    QuoteSnapshot,
    RunContext,
    ScoringPolicy,
    StratoforgeRunRequest,
    UnderlyingRef,
    UniversePolicy,
)
from stratoforge.v2.runner import run_stratoforge_v2


class StratoforgeV2ContractTests(unittest.TestCase):
    def test_minimal_run_request_is_constructible(self) -> None:
        underlying = UnderlyingRef(symbol="SPY")
        contract = ContractSnapshot(
            contract_id="SPY|2026-06-19|C|650|SMART|USD",
            instrument=OptionInstrument(
                symbol="SPY",
                expiry=date(2026, 6, 19),
                strike=650.0,
                right="C",
            ),
            quote=QuoteSnapshot(
                bid=10.0,
                ask=10.5,
                mid=10.25,
                provider="IBKR",
                quality="live",
            ),
        )
        request = StratoforgeRunRequest(
            context=RunContext(run_id="test-run", asof_date=date(2026, 5, 20)),
            forecast=MacroForecast(
                underlying=underlying,
                objective="rebound_window",
                intent="research",
                thesis="Test upside branch.",
                branches=(
                    ForecastBranch(
                        label="up",
                        probability=1.0,
                        horizon_days=30,
                        path_model="terminal",
                        spot_return=0.1,
                    ),
                ),
            ),
            market_snapshot=MarketSnapshot(
                snapshot_id="test-snapshot",
                underlying=underlying,
                spot=600.0,
                asof_time=datetime(2026, 5, 20, 14, 30),
                source="unit-test",
                quote_quality="live",
                contracts=(contract,),
            ),
            constraints=ConstraintSet(max_debit=5000.0),
            universe_policy=UniversePolicy(max_dte=90),
            model_policy=ModelPolicy(dynamic_repricer="Bates"),
            scoring_policy=ScoringPolicy(primary_score="risk_adjusted_ev"),
        )

        self.assertEqual(request.context.schema_version, "stratoforge.run.v2")
        self.assertEqual(request.forecast.branches[0].label, "up")
        self.assertEqual(request.market_snapshot.contracts[0].quote.quality, "live")

    def test_v2_runner_discovers_multileg_candidates(self) -> None:
        underlying = UnderlyingRef(symbol="SPY")
        contracts = []
        for expiry in (date(2026, 6, 19), date(2026, 7, 17)):
            for strike in (90.0, 100.0, 110.0, 120.0):
                for right in ("C", "P"):
                    intrinsic = max(100.0 - strike, 0.0) if right == "C" else max(strike - 100.0, 0.0)
                    mid = intrinsic + 3.0 + abs(strike - 100.0) * 0.05
                    contracts.append(
                        ContractSnapshot(
                            contract_id=f"SPY|{expiry.isoformat()}|{right}|{strike:g}|SMART|USD|100",
                            instrument=OptionInstrument(
                                symbol="SPY",
                                expiry=expiry,
                                strike=strike,
                                right=right,  # type: ignore[arg-type]
                            ),
                            quote=QuoteSnapshot(
                                bid=mid - 0.1,
                                ask=mid + 0.1,
                                mid=mid,
                                iv=0.25,
                                open_interest=100,
                                volume=25,
                                provider="unit-test",
                                quality="live",
                            ),
                        )
                    )

        request = StratoforgeRunRequest(
            context=RunContext(run_id="engine-test", asof_date=date(2026, 5, 20)),
            forecast=MacroForecast(
                underlying=underlying,
                objective="rebound_window",
                intent="research",
                thesis="Synthetic v2 engine test.",
                branches=(
                    ForecastBranch(
                        label="up",
                        probability=1.0,
                        horizon_days=30,
                        path_model="terminal",
                        spot_return=0.1,
                    ),
                ),
                tags=("bull_call_vertical", "long_straddle"),
            ),
            market_snapshot=MarketSnapshot(
                snapshot_id="engine-test-snapshot",
                underlying=underlying,
                spot=100.0,
                asof_time=datetime(2026, 5, 20, 14, 30),
                source="unit-test",
                quote_quality="live",
                contracts=tuple(contracts),
            ),
            constraints=ConstraintSet(
                max_debit=5000.0,
                allowed_families=("bull_call_vertical", "long_straddle"),
            ),
            universe_policy=UniversePolicy(max_dte=90, extra_strikes_per_anchor=4),
        )

        result = run_stratoforge_v2(request)
        families = {row.candidate.family for row in result.ranked_candidates}

        self.assertIn("bull_call_vertical", families)
        self.assertIn("long_straddle", families)
        self.assertGreater(result.diagnostics.ranked_candidate_count, 0)
        self.assertTrue(any(len(row.candidate.legs) > 1 for row in result.ranked_candidates))


if __name__ == "__main__":
    unittest.main()
