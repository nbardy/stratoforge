# Stratoforge

Strategy search engine for multi-leg option structures.

Stratoforge takes a macro thesis with scenario branches, turns it into a constrained options search space, prices candidates under scenario tensors, and returns scored/ranked structures.

## Current Model Stack

- `SSVI` for the canonical surface state
- `Bates` as the primary structural repricer
- `Heston` as the structural fallback
- `BS` as the fallback / sanity anchor

Model usage is fit-gated at runtime. The live decision path is `Bates` first, then `Heston`, then `BS`; weaker models are still exposed in diagnostics, but are not averaged into the default ranker.

## Canonical Flow

When used from `ikbr_trader`, the canonical entrypoint is the parent-repo runner:

```bash
uv run python custom_scripts/run_stratoforge.py --thesis ... --chain ...
```

This writes scored analysis artifacts under `analysis/{YYYY-MM-DD}/` and returns:

- `surface_summary`
- `calibration_summary`
- `model_policy`
- ranked candidates with scenario breakdowns

Ranking uses a penalty-adjusted `score`, not EV alone.

The legacy wrapper remains available:

```bash
uv run python custom_scripts/score_strategy_universe.py --thesis ... --chain ...
```

Raw scan-only debugging remains available:

```bash
uv run python custom_scripts/scan_strategy_universe.py --thesis ... --chain ...
```

Use that only when you explicitly want an unranked candidate universe.

## How it works

1. Define a thesis: directional view, scenario branches with probabilities, and constraint rules
2. Stratoforge enumerates candidate structures from a grammar of strategy families (verticals, calendars, diagonals, butterflies, etc.)
3. Each candidate is priced under every scenario branch using calibrated stochastic models
4. Candidates are scored by expected value across the scenario tensor and ranked

## Architecture

- `domain/` — Canonical thesis, contract, scenario, and setup types
- `grammar/` — Strategy topology definitions and enumeration
- `search/` — Search-space building, validation, canonicalization
- `surface/` — `SSVI` surface fitting and arbitrage checks
- `pricing/` — `BS`, `Heston`, `Bates`, `VG`, `MJD`, calibration, cache, fast paths
- `scoring.py` — Scenario tensor construction and candidate ranking
- `reporting/` — Analysis output writers

## Usage

```python
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.scoring import run_scored_stratoforge

thesis = ThesisSchema.from_file("my_thesis.json")
results = run_scored_stratoforge(thesis, chain_index, calibration)
```

See `docs/` for the full spec, strategy taxonomy, and design goals.

## Performance Notes

- Calibration is cached and warm-started across repeated runs on the same chain slice.
- Bates production calibration uses `linear` loss.
- Fixed-grid `Heston` and `Bates` pricers exist alongside the reference `quad()` implementations.
- Fixed-grid `Heston` and `Bates` are active in the live scorer after stress validation cleared them for the supported short/medium maturity grid.

See [tooling_status.md](stratoforge/docs/tooling_status.md) for the current production recommendation.

## Dependencies

Stratoforge depends on a pricing stack for `BS`, `Heston`, `Bates`, `VG`, and `MJD`. When used as a submodule of `ikbr_trader` / FinAgent, the parent repo provides the chain ingestion, calibration runners, and analysis entrypoints.

## Install

```bash
uv sync
```
