# Stratoforge

Strategy search engine for multi-leg option structures.

Stratoforge takes a macro thesis (objective, scenario branches, probability weights) and generates, scores, and ranks candidate option strategies across the full structure space.

## Architecture

- `domain/` — Canonical types: contracts, theses, scenarios, setups
- `grammar/` — Strategy grammar models and enumeration
- `search/` — Search space builders, validators, canonicalization
- `scoring.py` — Scenario tensor scoring with pluggable pricing models
- `reporting/` — Analysis output writers

## Dependencies

Stratoforge depends on an `option_pricing` package for model-based pricing (Black-Scholes, Heston, Variance Gamma, Merton Jump Diffusion). When used as a submodule of ikbr_trader, this is provided by the parent repo.

## Install

```bash
uv sync
```
