from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stratoforge.pricing.bates import BatesParams, bates_price, bates_price_fixed_grid
from stratoforge.pricing.heston import HestonParams, heston_price, heston_price_fixed_grid


SPOT = 658.0
MATURITIES = (5 / 365, 21 / 365, 63 / 365)
MONEYNESS_FACTORS = (0.75, 0.9, 1.0, 1.1, 1.25)
RIGHTS = ("C", "P")
GRID_SIZE = 1024
UPPER_BOUND = 250.0

HESTON_PARAM_SETS = (
    HestonParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6),
    HestonParams(v0=0.09, theta=0.07, kappa=1.2, xi=0.9, rho=-0.9),
)

BATES_PARAM_SETS = (
    BatesParams(v0=0.04, theta=0.05, kappa=3.0, xi=0.35, rho=-0.6, lam=0.75, mu_j=-0.05, sigma_j=0.12),
    BatesParams(v0=0.09, theta=0.07, kappa=1.2, xi=0.9, rho=-0.9, lam=2.0, mu_j=-0.12, sigma_j=0.25),
)


@dataclass(frozen=True)
class StressCase:
    model: str
    spot: float
    strike: float
    time_to_expiry: float
    right: str
    params: object

    @property
    def label(self) -> str:
        return (
            f"{self.model}|{self.right}|"
            f"T={self.time_to_expiry:.6f}|K={self.strike:.2f}"
        )


def _build_cases(model: str, params: tuple[object, ...]) -> list[StressCase]:
    cases: list[StressCase] = []
    for param_set in params:
        for time_to_expiry in MATURITIES:
            for factor in MONEYNESS_FACTORS:
                strike = SPOT * factor
                for right in RIGHTS:
                    cases.append(
                        StressCase(
                            model=model,
                            spot=SPOT,
                            strike=strike,
                            time_to_expiry=time_to_expiry,
                            right=right,
                            params=param_set,
                        )
                    )
    return cases


def _abs_errors(reference_prices: list[float], test_prices: list[float]) -> list[float]:
    return [abs(test - ref) for ref, test in zip(reference_prices, test_prices)]


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[idx]


def _evaluate_heston(cases: list[StressCase]) -> dict[str, object]:
    reference_prices: list[float] = []
    fixed_prices: list[float] = []

    start = perf_counter()
    for case in cases:
        reference_prices.append(
            heston_price(
                case.spot,
                case.strike,
                case.time_to_expiry,
                0.045,
                case.params,  # type: ignore[arg-type]
                case.right,
                0.01,
            )
        )
    reference_seconds = perf_counter() - start

    start = perf_counter()
    for case in cases:
        fixed_prices.append(
            heston_price_fixed_grid(
                case.spot,
                case.strike,
                case.time_to_expiry,
                0.045,
                case.params,  # type: ignore[arg-type]
                case.right,
                0.01,
                grid_size=GRID_SIZE,
                upper_bound=UPPER_BOUND,
            )
        )
    fixed_seconds = perf_counter() - start

    abs_error = _abs_errors(reference_prices, fixed_prices)
    rel_error = [
        abs_err / max(abs(ref_price), 1e-9)
        for abs_err, ref_price in zip(abs_error, reference_prices)
    ]
    return {
        "model": "Heston",
        "case_count": len(cases),
        "reference_seconds": round(reference_seconds, 6),
        "fixed_seconds": round(fixed_seconds, 6),
        "speedup": round(reference_seconds / fixed_seconds, 4) if fixed_seconds > 0 else math.inf,
        "mean_abs_error": round(mean(abs_error), 8),
        "median_abs_error": round(sorted(abs_error)[len(abs_error) // 2], 8),
        "p95_abs_error": round(_quantile(abs_error, 0.95), 8),
        "max_abs_error": round(max(abs_error), 8),
        "mean_rel_error": round(mean(rel_error), 8),
        "worst_cases": _worst_cases(cases, reference_prices, fixed_prices, abs_error, limit=5),
    }


def _evaluate_bates(cases: list[StressCase]) -> dict[str, object]:
    reference_prices: list[float] = []
    fixed_prices: list[float] = []

    start = perf_counter()
    for case in cases:
        reference_prices.append(
            bates_price(
                case.spot,
                case.strike,
                case.time_to_expiry,
                0.045,
                case.params,  # type: ignore[arg-type]
                case.right,
                0.01,
            )
        )
    reference_seconds = perf_counter() - start

    start = perf_counter()
    for case in cases:
        fixed_prices.append(
            bates_price_fixed_grid(
                case.spot,
                case.strike,
                case.time_to_expiry,
                0.045,
                case.params,  # type: ignore[arg-type]
                case.right,
                0.01,
                grid_size=GRID_SIZE,
                upper_bound=UPPER_BOUND,
            )
        )
    fixed_seconds = perf_counter() - start

    abs_error = _abs_errors(reference_prices, fixed_prices)
    rel_error = [
        abs_err / max(abs(ref_price), 1e-9)
        for abs_err, ref_price in zip(abs_error, reference_prices)
    ]
    return {
        "model": "Bates",
        "case_count": len(cases),
        "reference_seconds": round(reference_seconds, 6),
        "fixed_seconds": round(fixed_seconds, 6),
        "speedup": round(reference_seconds / fixed_seconds, 4) if fixed_seconds > 0 else math.inf,
        "mean_abs_error": round(mean(abs_error), 8),
        "median_abs_error": round(sorted(abs_error)[len(abs_error) // 2], 8),
        "p95_abs_error": round(_quantile(abs_error, 0.95), 8),
        "max_abs_error": round(max(abs_error), 8),
        "mean_rel_error": round(mean(rel_error), 8),
        "worst_cases": _worst_cases(cases, reference_prices, fixed_prices, abs_error, limit=5),
    }


def _worst_cases(
    cases: list[StressCase],
    reference_prices: list[float],
    fixed_prices: list[float],
    abs_errors: list[float],
    *,
    limit: int,
) -> list[dict[str, object]]:
    ranked = sorted(
        enumerate(abs_errors),
        key=lambda item: item[1],
        reverse=True,
    )[:limit]
    worst: list[dict[str, object]] = []
    for index, abs_error in ranked:
        case = cases[index]
        worst.append(
            {
                "label": case.label,
                "reference": round(reference_prices[index], 8),
                "fixed": round(fixed_prices[index], 8),
                "abs_error": round(abs_error, 8),
            }
        )
    return worst


def _build_report() -> dict[str, object]:
    heston_report = _evaluate_heston(_build_cases("Heston", HESTON_PARAM_SETS))
    bates_report = _evaluate_bates(_build_cases("Bates", BATES_PARAM_SETS))

    safe_to_activate = (
        heston_report["p95_abs_error"] <= 0.05
        and heston_report["max_abs_error"] <= 0.15
        and heston_report["speedup"] >= 1.1
        and bates_report["p95_abs_error"] <= 0.05
        and bates_report["max_abs_error"] <= 0.2
        and bates_report["speedup"] >= 1.2
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "spot": SPOT,
        "maturities_days": [round(T * 365) for T in MATURITIES],
        "moneyness_factors": list(MONEYNESS_FACTORS),
        "grid_size": GRID_SIZE,
        "upper_bound": UPPER_BOUND,
        "recommendation": "safe_to_activate" if safe_to_activate else "hold_inactive",
        "models": [heston_report, bates_report],
    }


def _write_report(report: dict[str, object]) -> tuple[Path, Path]:
    output_dir = Path(__file__).resolve().parents[1] / "analysis" / "2026-03-23"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "fixed_grid_stress_validation.json"
    md_path = output_dir / "fixed_grid_stress_validation.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Fixed-Grid Stress Validation",
        "",
        f"- recommendation: `{report['recommendation']}`",
        f"- spot: `{report['spot']}`",
        f"- maturities_days: `{report['maturities_days']}`",
        f"- moneyness_factors: `{report['moneyness_factors']}`",
        f"- grid_size: `{report['grid_size']}`",
        f"- upper_bound: `{report['upper_bound']}`",
        "",
    ]
    for model in report["models"]:  # type: ignore[index]
        lines.extend(
            [
                f"## {model['model']}",
                "",
                f"- cases: `{model['case_count']}`",
                f"- reference_seconds: `{model['reference_seconds']}`",
                f"- fixed_seconds: `{model['fixed_seconds']}`",
                f"- speedup: `{model['speedup']}`",
                f"- mean_abs_error: `{model['mean_abs_error']}`",
                f"- median_abs_error: `{model['median_abs_error']}`",
                f"- p95_abs_error: `{model['p95_abs_error']}`",
                f"- max_abs_error: `{model['max_abs_error']}`",
                f"- mean_rel_error: `{model['mean_rel_error']}`",
                "",
                "Worst cases:",
            ]
        )
        for row in model["worst_cases"]:  # type: ignore[index]
            lines.append(
                f"- `{row['label']}` ref=`{row['reference']}` fixed=`{row['fixed']}` abs_err=`{row['abs_error']}`"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


class FixedGridStressValidationTests(unittest.TestCase):
    def test_fixed_grid_heston_and_bates_stress_grid(self) -> None:
        report = _build_report()
        self.assertIn(report["recommendation"], {"safe_to_activate", "hold_inactive"})

        heston_report = next(model for model in report["models"] if model["model"] == "Heston")
        bates_report = next(model for model in report["models"] if model["model"] == "Bates")

        self.assertLessEqual(heston_report["p95_abs_error"], 0.05)
        self.assertLessEqual(heston_report["max_abs_error"], 0.15)
        self.assertLessEqual(bates_report["p95_abs_error"], 0.05)
        self.assertLessEqual(bates_report["max_abs_error"], 0.2)


if __name__ == "__main__":
    report = _build_report()
    json_path, md_path = _write_report(report)
    print(f"recommendation={report['recommendation']}")
    print(f"json={json_path}")
    print(f"md={md_path}")
