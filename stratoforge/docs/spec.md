# Stratoforge Spec

## Overview

Stratoforge is a thesis-driven option strategy search engine.

It should take a structured macro thesis, construct a relevant contract universe, generate candidate strategies across many family types, evaluate them under a common scenario tensor, and rank them with explicit constraints and explainable scores.

## Top-Level Flow

1. Load a thesis
2. Build a shared contract universe
3. Generate strategy templates from that universe
4. Price all contracts under all thesis scenarios
5. Compose candidate strategy PnL from contract-level vectors
6. Apply hard filters
7. Rank survivors
8. Save typed output

## Thesis Schema

Proposed fields:

```python
@dataclass
class ThesisBranch:
    label: str
    horizon_days: int
    move_pct: float
    probability: float
    path_style: str = "terminal"
    vol_shift: float = 0.0
    skew_shift: float = 0.0
    rate_shift: float = 0.0

@dataclass
class ThesisConstraints:
    max_debit: float | None = None
    max_margin: float | None = None
    max_bid_ask_pct: float = 0.15
    min_open_interest: int = 100
    max_contracts_per_trade: int | None = None
    max_legs: int | None = None
    forbid_assignment_risk: bool = False
    require_pnl_at: dict[str, float] = field(default_factory=dict)
    forbid_pnl_below: dict[str, float] = field(default_factory=dict)

@dataclass
class ThesisSchema:
    symbol: str
    asof_date: str
    spot: float
    objective: str
    intent: str
    path_model: str
    branches: list[ThesisBranch]
    constraints: ThesisConstraints
    allowed_families: list[str]
```

## Contract Universe Builder

The contract universe builder should create a shared leg pool for all families.

It should:

- map each thesis branch to one or more relevant expiries
- map each branch landing spot to nearby strike ladders
- include both calls and puts
- include front and back expiries when calendars and diagonals are allowed
- fetch live quotes, IV, Greeks, OI, volume, and bid/ask width
- score branch relevance for each contract
- filter out unusable contracts before the family stage

### Expiry Selection

For each thesis branch:

- include expiries near the branch horizon
- include neighboring expiries for calendar and diagonal families
- optionally include one shorter and one longer anchor expiry

Example:

- branch at `4d` should include same-week expiry
- branch at `11d` should include next-week expiry
- calendar-aware universe should include both front and back expiries around those windows

### Strike Selection

For each branch:

- compute the branch landing spot
- include a strike ladder around that landing spot
- include a small number of neighboring ladders around current spot for carry and mild-up structures

The builder should not include all strikes by default.
It should include a thesis-centered strike envelope.

## Contract Snapshot Record

Each contract should carry:

- symbol
- expiry
- strike
- right
- bid
- ask
- mid
- last
- IV
- delta
- gamma
- theta
- vega
- open interest
- volume
- branch relevance score
- liquidity score
- model price fields

## Scenario Tensor

This is the core optimization object.

For each contract and each scenario node, store:

- modeled value
- intrinsic value
- PnL from entry mark
- model dispersion

This should be computed once and reused.

### Path Models

- `terminal`
  Use for same-expiry static structures where terminal payoff is sufficient.
- `linear_path`
  Allowed only as a labeled approximation.
- `multi_step`
  Required for calendars, diagonals, and any structure whose value depends on an intermediate node.

## Strategy Family Interface

Each strategy family should implement something like:

```python
class StrategyFamily(Protocol):
    family_name: str

    def generate_candidates(
        self,
        thesis: ThesisSchema,
        contracts: list[ContractSnapshot],
    ) -> list[StrategyCandidate]:
        ...
```

Each candidate should carry:

- family name
- leg definitions
- entry debit or credit
- margin estimate
- assignment risk flags
- scenario PnL vector
- model disagreement metrics

## Leg Representation

Proposed leg schema:

```python
@dataclass
class StrategyLeg:
    symbol: str
    expiry: str
    strike: float
    right: str
    quantity: int
    action: str
```

## Candidate Representation

```python
@dataclass
class StrategyCandidate:
    family: str
    name: str
    legs: list[StrategyLeg]
    entry_debit: float
    entry_credit: float
    margin_estimate: float | None
    used_fallback: bool
    scenario_pnls: dict[str, float]
    return_on_capital: float | None
    probability_of_profit: float | None
    worst_branch: str
    worst_branch_pnl: float
    notes: list[str]
```

## Family Coverage

The generator registry should be able to cover about 30 families.

Each family should be a separate generator, not a special case inside one giant function.

Examples:

- `vertical_put`
- `vertical_call`
- `calendar_put`
- `calendar_call`
- `diagonal_put`
- `diagonal_call`
- `fly_put`
- `fly_call`
- `broken_wing_fly_put`
- `iron_condor`
- `iron_fly`
- `put_backspread`
- `call_backspread`
- `put_ratio`
- `call_ratio`
- `risk_reversal`
- `collar`

## Scoring

The engine should not rank by EV alone.

### Hard Filters First

Examples:

- `PnL(+2%) >= 0`
- `PnL(-6%) >= 0`
- `max_debit <= budget`
- `margin <= limit`
- `bid_ask_pct <= limit`
- `open_interest >= minimum`

### Score Second

Suggested score:

```text
score
= expected_value
- slippage_penalty
- assignment_penalty
- model_dispersion_penalty
- concentration_penalty
```

Secondary columns:

- return on hedge capital
- probability of loss
- CVaR or expected shortfall
- worst-branch PnL
- PnL at specific thesis branches

## Pricing Models

The engine should support:

- market mid
- Black-Scholes
- Variance Gamma
- Heston
- Merton jump diffusion

Executable decisions should still prefer live market data.
Model consensus should be used for sanity and ranking quality, not fantasy fills.

## Output Contract

Every scan should write:

- typed input JSON
- typed output JSON
- short markdown summary

Suggested paths:

- `analysis/{YYYY-MM-DD}/stratoforge_input.json`
- `analysis/{YYYY-MM-DD}/stratoforge_output.json`
- `analysis/{YYYY-MM-DD}/stratoforge_summary.md`

## Performance Notes

Do not reprice the same option repeatedly per strategy.

Instead:

- build a contract-level scenario tensor once
- use vector sums to assemble strategy PnL

This is what makes thousands of candidates practical.

## Practical V1 Build Order

1. Thesis schema dataclasses
2. Contract universe builder
3. Contract tensor builder
4. Three to five family generators
5. Scoring and filtering
6. Ranked report
7. Add the rest of the family registry

## Open Questions

- How aggressive should thesis-centered strike expansion be by default?
- Should family generators work from raw contracts or branch-tagged contract buckets?
- How should assignment risk be approximated for short American-style legs?
- What is the right default penalty for model disagreement?
- When should the engine switch from full enumeration to heuristic search?
