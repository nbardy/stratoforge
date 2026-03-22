from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from stratoforge.surface.ssvi import ssvi_total_variance
from stratoforge.surface.surface_state import SSVIParameters, SSVISliceState, SSVISurfaceState


@dataclass(frozen=True)
class SSVIBasicArbitrageReport:
    parameter_bounds_ok: bool
    calendar_monotonicity_ok: bool
    positive_total_variance_ok: bool
    notes: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.parameter_bounds_ok and self.calendar_monotonicity_ok and self.positive_total_variance_ok


def _check_parameter_bounds(params: SSVIParameters) -> tuple[bool, list[str]]:
    notes: list[str] = []
    if not (-0.999 < params.rho < 0.999):
        notes.append("rho must lie strictly inside (-1, 1).")
    if params.eta <= 0:
        notes.append("eta must be positive.")
    if not (0.0 <= params.lam <= 0.5):
        notes.append("lam should lie in [0, 0.5] for the power-law SSVI form.")
    return (len(notes) == 0), notes


def _check_calendar_monotonicity(slices: Iterable[SSVISliceState]) -> tuple[bool, list[str]]:
    ordered = sorted(slices, key=lambda slice_state: slice_state.time_to_expiry)
    notes: list[str] = []
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if current.theta + 1e-12 < previous.theta:
            notes.append(
                f"Theta term structure falls from {previous.expiry.isoformat()} to {current.expiry.isoformat()}."
            )
    return (len(notes) == 0), notes


def _check_positive_total_variance(surface_state: SSVISurfaceState) -> tuple[bool, list[str]]:
    notes: list[str] = []
    sample_grid = (-0.5, -0.25, 0.0, 0.25, 0.5)
    for slice_state in surface_state.slices:
        for log_moneyness in sample_grid:
            total_variance = ssvi_total_variance(log_moneyness, slice_state.theta, surface_state.parameters)
            if total_variance <= 0:
                notes.append(
                    f"Non-positive total variance at expiry={slice_state.expiry.isoformat()} "
                    f"log_moneyness={log_moneyness}."
                )
    return (len(notes) == 0), notes


def run_basic_ssvi_checks(surface_state: SSVISurfaceState) -> SSVIBasicArbitrageReport:
    bounds_ok, bound_notes = _check_parameter_bounds(surface_state.parameters)
    monotonic_ok, monotonic_notes = _check_calendar_monotonicity(surface_state.slices)
    positive_ok, positive_notes = _check_positive_total_variance(surface_state)
    return SSVIBasicArbitrageReport(
        parameter_bounds_ok=bounds_ok,
        calendar_monotonicity_ok=monotonic_ok,
        positive_total_variance_ok=positive_ok,
        notes=tuple(bound_notes + monotonic_notes + positive_notes),
    )
