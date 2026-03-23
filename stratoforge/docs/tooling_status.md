# Stratoforge Tooling Status

## Canonical Entry Point

Use:

- `custom_scripts/run_stratoforge.py`

The older:

- `custom_scripts/score_strategy_universe.py`

is kept only as a compatibility wrapper.

The raw scan-only helper:

- `custom_scripts/scan_strategy_universe.py`

is for debugging or search-space inspection only. It is not the default decision path.

## Current Default Scored Flow

1. load thesis
2. build relevant search space and chain slice
3. fit `SSVI` surface state
4. calibrate structural models
5. gate structural models by fit quality
6. build contract-scenario tensor with `Bates`-first decision pricing
7. enumerate and score candidate structures with penalty-adjusted `score`
8. write scored JSON + markdown summary

## Current Model Policy

- `SSVI` is the canonical surface model and diagnostic state
- `Bates` is the default decision model
- `Heston` is the structural fallback when `Bates` is unavailable
- `BS` is the final sanity fallback

`VG` and `MJD` are not treated as default co-equal consensus voters.

The scored output reports:

- `surface_summary`
- `calibration_summary`
- `model_policy`
- per-scenario `models_used`
- per-scenario `model_values`
- candidate `score`
- penalty components used by the scorer

## Current Speed Policy

- reuse calibration cache when the quote slice matches
- warm start from the latest cached fit of the same model within the same asset scope when it does not
- `Bates` production calibration currently uses `linear` loss
- keep the current `quad()` Heston/Bates paths as the reference implementation
- fixed-grid `Heston` and `Bates` are active in live scoring after stress validation cleared them on the supported grid

## Current Benchmarks

Available benchmark scripts:

- `custom_scripts/benchmark_heston_calibration.py`
- `custom_scripts/benchmark_heston_subset_sensitivity.py`
- `custom_scripts/benchmark_bates_subset_sensitivity.py`
- `custom_scripts/benchmark_bates_calibration.py`
- `custom_scripts/benchmark_fixed_grid_pricers.py`
- `custom_scripts/benchmark_stratoforge_model_gating_holdout.py`

Supporting validation tests/artifacts:

- `tests/test_fixed_grid_stress.py`
- `analysis/2026-03-23/spy_model_gating_holdout.md`
- `analysis/2026-03-23/fixed_grid_stress_validation.md`

## Current Recommendation

If the goal is usability and correct ranking, use the scored canonical entrypoint now.

Current practical interpretation:

- trust `Bates` as the default decision model on the current saved SPY-style validation
- treat `SSVI` as surface context and diagnostics, not as the default ranking model
- use the holdout benchmark artifacts before promoting multi-model blending back into the default ranker
