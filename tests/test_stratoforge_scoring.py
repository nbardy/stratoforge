from __future__ import annotations

from datetime import date
import unittest

from stratoforge.domain.contracts import ChainIndex, OptionContract
from stratoforge.domain.scenario_contract import ScenarioNode
from stratoforge.domain.setup import PotentialLeg, PotentialSetup
from stratoforge.domain.thesis import ThesisBranch, ThesisSchema
from stratoforge.pricing.bates import BatesParams
from stratoforge.pricing.calibrate import CalibrationResult
from stratoforge.pricing.heston import HestonParams
from stratoforge.scoring import (
    _consensus_model_weights,
    build_contract_scenario_tensor,
    build_scenario_nodes,
    score_candidate_universe,
)


class StratoforgeScoringTests(unittest.TestCase):
    def test_build_scenario_nodes_normalizes_probabilities(self) -> None:
        thesis = ThesisSchema(
            symbol="SPY",
            asof_date=date(2026, 3, 19),
            spot=100.0,
            objective="hold_down",
            branches=(
                ThesisBranch(label="a", horizon_days=5, move_pct=-0.05, probability=2.0),
                ThesisBranch(label="b", horizon_days=10, move_pct=-0.1, probability=1.0),
            ),
        )

        scenarios = build_scenario_nodes(thesis)

        self.assertAlmostEqual(sum(s.probability for s in scenarios), 1.0, places=6)
        self.assertAlmostEqual(scenarios[0].probability, 2.0 / 3.0, places=6)
        self.assertAlmostEqual(scenarios[1].probability, 1.0 / 3.0, places=6)

    def test_score_candidate_universe_ranks_by_score_including_penalties(self) -> None:
        expiry = date(2026, 4, 17)
        candidate_a = PotentialSetup(
            family="long_put",
            kernel="single_option",
            name="A",
            legs=(PotentialLeg(action="BUY", right="P", expiry=expiry, strike=100.0, qty=1),),
            entry_style="debit",
            path_model_required="terminal",
            assignment_risk="low",
            canonical_id="a",
            estimated_net_debit=50.0,
            anchor_source="spot",
            anchor_label="spot",
            anchor_price=100.0,
        )
        candidate_b = PotentialSetup(
            family="long_put",
            kernel="single_option",
            name="B",
            legs=(PotentialLeg(action="BUY", right="P", expiry=expiry, strike=95.0, qty=1),),
            entry_style="debit",
            path_model_required="terminal",
            assignment_risk="high",
            canonical_id="b",
            estimated_net_debit=40.0,
            anchor_source="spot",
            anchor_label="spot",
            anchor_price=100.0,
        )
        candidate_c = PotentialSetup(
            family="long_put",
            kernel="single_option",
            name="C",
            legs=(PotentialLeg(action="BUY", right="P", expiry=expiry, strike=90.0, qty=1),),
            entry_style="debit",
            path_model_required="terminal",
            assignment_risk="low",
            canonical_id="c",
            estimated_net_debit=30.0,
            anchor_source="spot",
            anchor_label="spot",
            anchor_price=100.0,
        )
        scenarios = (
            ScenarioNode(label="base", horizon_days=5, probability=1.0, spot_move_pct=0.0),
        )
        tensor = {
            "2026-04-17|P|100": {
                "base": {"pnl_from_mid": 10.0, "model_dispersion_per_contract": 0.0, "models_used": ["BS"]},
            },
            "2026-04-17|P|95": {
                "base": {"pnl_from_mid": 12.0, "model_dispersion_per_contract": 0.0, "models_used": ["BS"]},
            },
            "2026-04-17|P|90": {
                "base": {"pnl_from_mid": 11.0, "model_dispersion_per_contract": 15.0, "models_used": ["BS"]},
            },
        }

        ranked = score_candidate_universe(
            [candidate_a, candidate_b, candidate_c],
            contract_tensor=tensor,
            scenarios=scenarios,
        )

        self.assertEqual(ranked[0]["name"], "A")
        self.assertEqual(ranked[1]["name"], "C")
        self.assertEqual(ranked[2]["name"], "B")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        self.assertGreater(ranked[0]["score"], ranked[2]["score"])
        self.assertGreater(ranked[2]["expected_value"], ranked[0]["expected_value"])

    def test_consensus_weights_are_inverse_rmse_for_structural_models(self) -> None:
        model_values = {
            "Bates": 140.0,
            "Heston": 40.0,
        }
        calibrations = {
            "Bates": CalibrationResult(
                params=BatesParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6, lam=1.0, mu_j=-0.05, sigma_j=0.12),
                rmse=0.04,
                max_error=0.0,
                per_strike_errors=[],
                n_quotes=1,
                model="Bates",
            ),
            "Heston": CalibrationResult(
                params=HestonParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6),
                rmse=0.20,
                max_error=0.0,
                per_strike_errors=[],
                n_quotes=1,
                model="Heston",
            ),
        }

        names, weights = _consensus_model_weights(
            model_values,
            enabled_structural_models=("Bates", "Heston"),
            calibrations=calibrations,
        )

        self.assertEqual(names, ("Bates", "Heston"))
        self.assertAlmostEqual(weights[0], 20.0, places=6)
        self.assertAlmostEqual(weights[1], 5.0, places=6)
        weighted_value = sum(model_values[name] * weight for name, weight in zip(names, weights, strict=False)) / sum(weights)
        self.assertAlmostEqual(weighted_value, 120.0, places=6)

    def test_consensus_weights_preserve_fallback_behavior(self) -> None:
        model_values = {
            "intrinsic_now": 12.5,
            "BS": 99.0,
        }

        names, weights = _consensus_model_weights(
            model_values,
            enabled_structural_models=(),
            calibrations={},
        )

        self.assertEqual(names, ("intrinsic_now",))
        self.assertEqual(weights, (1.0,))

    def test_contract_tensor_uses_weighted_consensus_and_exposes_weights(self) -> None:
        asof_date = date(2026, 3, 19)
        expiry = date(2026, 4, 17)
        chain = ChainIndex(
            (
                OptionContract(
                    symbol="SPY",
                    expiry=expiry,
                    strike=600.0,
                    right="P",
                    bid=12.8,
                    ask=13.2,
                    mid=13.0,
                    iv=0.24,
                ),
            )
        )
        scenarios = (ScenarioNode(label="base", horizon_days=5, probability=1.0, spot_move_pct=0.0),)
        calibrations = {
            "Bates": CalibrationResult(
                params=BatesParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6, lam=1.0, mu_j=-0.05, sigma_j=0.12),
                rmse=0.04,
                max_error=0.0,
                per_strike_errors=[],
                n_quotes=1,
                model="Bates",
            ),
            "Heston": CalibrationResult(
                params=HestonParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6),
                rmse=0.20,
                max_error=0.0,
                per_strike_errors=[],
                n_quotes=1,
                model="Heston",
            ),
        }

        tensor = build_contract_scenario_tensor(
            chain,
            scenarios=scenarios,
            asof_date=asof_date,
            spot_now=658.0,
            risk_free_rate=0.045,
            dividend_yield=0.01,
            calibrations=calibrations,
            surface_fit=None,
            enabled_structural_models=("Bates", "Heston"),
        )

        entry = tensor["2026-04-17|P|600"]["base"]
        self.assertEqual(entry["models_used"], ["Bates", "Heston"])
        self.assertEqual(entry["model_weights"], {"Bates": 20.0, "Heston": 5.0})
        model_values = entry["model_values"]
        expected_weighted = (
            model_values["Bates"] * 20.0 + model_values["Heston"] * 5.0
        ) / 25.0
        self.assertAlmostEqual(entry["model_value"], expected_weighted, places=6)


if __name__ == "__main__":
    unittest.main()
