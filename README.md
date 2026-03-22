# Stratoforge

Strategy search engine for multi-leg option structures.

Stratoforge takes a macro thesis (objective, scenario branches, probability weights) and generates, scores, and ranks candidate option strategies across the full structure space.

## How it works

1. Define a thesis: directional view, scenario branches with probabilities, and constraint rules
2. Stratoforge enumerates candidate structures from a grammar of strategy families (verticals, calendars, diagonals, butterflies, etc.)
3. Each candidate is priced under every scenario branch using calibrated stochastic models
4. Candidates are scored by expected value across the scenario tensor and ranked

## Architecture

```
domain/      Canonical types: contracts, theses, scenarios, setups
grammar/     Strategy grammar models, family registry, and enumeration
search/      Search space builders, validators, canonicalization
scoring.py   Scenario tensor scoring with multi-model pricing
reporting/   Analysis output writers
```

## Usage

```python
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.scoring import run_scored_stratoforge

thesis = ThesisSchema.from_file("my_thesis.json")
results = run_scored_stratoforge(thesis, chain_index, calibration)
```

See `docs/` for the full spec, strategy taxonomy, and design goals.

## Dependencies

Stratoforge depends on an `option_pricing` package for model-based pricing (Black-Scholes, Heston, Variance Gamma, Merton Jump Diffusion). When used as a submodule of [FinAgent](https://github.com/nbardy/finagent), this is provided by the parent repo.

## Install

```bash
uv sync
```
