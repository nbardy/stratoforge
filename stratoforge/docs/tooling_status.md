# Stratoforge Tooling Status

## Canonical Entry Point

Use:

- `custom_scripts/run_stratoforge.py`

The older:

- `custom_scripts/score_strategy_universe.py`

is kept only as a compatibility wrapper.

## Current Default Scored Flow

1. load thesis
2. build relevant search space and chain slice
3. fit `SSVI` surface state
4. calibrate structural models
5. gate structural models by fit quality
6. build contract-scenario tensor
7. enumerate and score candidate structures with penalty-adjusted `score`
8. write scored JSON + markdown summary

## Current Model Policy

- `SSVI` is the canonical surface model
- `Bates` is the primary structural repricer
- `Heston` is the structural fallback
- `BS` is the fallback / sanity anchor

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
- keep the fixed-grid Heston/Bates paths alongside the reference paths until parity is proven at calibration and end-to-end levels

## Current Benchmarks

Available benchmark scripts:

- `custom_scripts/benchmark_heston_calibration.py`
- `custom_scripts/benchmark_heston_subset_sensitivity.py`
- `custom_scripts/benchmark_bates_subset_sensitivity.py`
- `custom_scripts/benchmark_bates_calibration.py`
- `custom_scripts/benchmark_fixed_grid_pricers.py`

## Current Recommendation

If the goal is usability and correct ranking, use the scored canonical entrypoint now.

If the goal is the next major speed improvement, the next step is:

- fixed-grid Heston/Bates behind a feature flag
- calibration parity check
- end-to-end ranking parity check
