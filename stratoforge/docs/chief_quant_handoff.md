# Stratoforge Handoff For Chief Quant Research

## Executive Summary

We want a system that turns a structured macro thesis into a wide but relevant set of option strategy setups, then passes those setups to a common scorer and ranker.

This is not a single-strategy optimizer.
It is a thesis-to-universe-to-families-to-score pipeline.

The goal is to stop hand-guessing structures and instead let the system search broadly across many advanced strategy families under one coherent thesis.

## What We Are Building

We are building a thesis-driven options strategy search engine.

High-level flow:

1. Encode the thesis once
2. Build a shared contract universe from that thesis
3. Generate potential setups across many strategy families
4. Score all setups under a common scenario tensor
5. Rank and filter the survivors

The key design choice is that the family generators should only propose relevant setups.
They should not each fetch their own contracts or invent their own scenario model.

## What We Need From Each Strategy Family

For each family, we need a generator that can answer:

- what option rights are required
- how many legs are required
- what the leg ratios are
- how strikes should be chosen from the thesis
- how expiries should be chosen from the thesis
- what path model is required for proper scoring
- what structural risks exist

In other words, each family must define a rule for turning:

- a thesis
- a contract universe

into:

- a list of potential setups

## What A Strategy Generator Must Know

Each family definition should include:

- family id
- human name
- minimum and maximum leg count
- allowed option rights by leg
- allowed quantity ratios by leg
- strike relationship rules
- expiry relationship rules
- whether stock is allowed as a leg
- whether the family is debit, credit, or either
- whether assignment risk is material
- whether early exercise matters
- what path model is required

Example:

- a put butterfly knows:
  - same expiry
  - all puts
  - `1 / -2 / 1` quantity ratio
  - three ordered strikes
  - terminal scoring is acceptable

- a put diagonal knows:
  - two expiries
  - mixed front/back decay
  - strike ordering rule
  - multi-step scoring is required

## What The Thesis Schema Is

The thesis schema is the single source of truth for what the user believes.

It should describe:

- underlying
- current spot
- objective
- branch scenarios
- probabilities
- horizon dates
- path style
- vol and skew assumptions
- budget and constraint rules

Proposed conceptual type:

```python
ThesisSchema(
    symbol="SPY",
    asof_date="YYYY-MM-DD",
    spot=...,
    objective="instant_crash | hold_down | rebound_window | carry",
    branches=[
        ThesisBranch(
            label="mild_up",
            horizon_days=4,
            move_pct=0.02,
            probability=0.35,
            path_style="terminal",
            vol_shift=...,
            skew_shift=...,
        ),
        ThesisBranch(
            label="crash",
            horizon_days=4,
            move_pct=-0.06,
            probability=0.05,
            path_style="terminal",
            vol_shift=...,
            skew_shift=...,
        ),
    ],
    constraints=...,
    allowed_families=[...],
)
```

## What We Mean By "Potential Setups"

A potential setup is not yet a ranked trade idea.

It is a candidate structure instance produced by a family generator.

For example:

- `SPY Mar20 650/645 put vertical`
- `SPY Mar20 660/655/650 put fly`
- `SPY Mar20/Mar27 660 put calendar`

These are normalized setup instances.
They should generally be created as one-lot or ratio-normalized templates before sizing.

## What A Generator Should Return

Each family generator should return a typed `PotentialSetup` object.

Conceptually:

```python
PotentialSetup(
    family="put_vertical",
    name="SPY Mar20 650/645 put vertical",
    legs=[
        {"action": "BUY", "right": "P", "expiry": "20260320", "strike": 650, "qty": 1},
        {"action": "SELL", "right": "P", "expiry": "20260320", "strike": 645, "qty": 1},
    ],
    entry_style="debit",
    path_model_required="terminal",
    assignment_risk="low",
    thesis_tags=["crash_branch", "mild_down_branch"],
)
```

At this stage, we are returning structure definitions, not final scores.

## How Dates Should Be Chosen

Dates should come from thesis horizons, not from arbitrary fixed menus.

Rules:

- for each branch horizon, include expiries near the branch date
- for calendars and diagonals, include front/back pairs around the branch horizon
- optionally include one shorter and one longer anchor expiry
- preserve weekly and monthly expiries if they are liquid

Examples:

- if the thesis says `4d mild_up`, same-week expiry is relevant
- if the thesis says `11d hold_down`, next-week expiry is relevant
- if a family needs term structure, use both a front and back expiry around the branch window

## How Strikes Should Be Chosen

Strikes should be thesis-centered.

We are not looking for a naive full-chain brute force on every contract by default.

We want:

- strikes around current spot
- strikes around each branch landing spot
- neighboring strikes needed to complete flies, condors, ladders, and ratios

Example:

If spot is `668` and we have branches near:

- `682`
- `655`
- `642`
- `628`

then the builder should include ladders around those locations, not just ATM.

## What The Contract Builder Does

The contract builder takes the thesis and returns a shared universe of relevant contracts.

It should:

- collect all needed calls and puts
- across all relevant expiries
- across all relevant strikes
- with live quote and liquidity metadata
- plus branch relevance tags

This is the upstream pool for all family generators.

Without this shared universe, each family generator will become inconsistent and expensive.

## What The Scorer Expects

The scorer should receive a list of `PotentialSetup` objects and a scenario tensor.

It should then compute:

- entry debit or credit
- scenario PnL vector
- EV
- return on capital
- probability of loss
- worst branch
- CVaR or expected shortfall
- assignment risk penalties
- slippage penalties
- model disagreement penalties

The scorer should also apply hard constraints like:

- `PnL(+2) >= 0`
- `PnL(-6) >= 0`
- `max_debit <= budget`
- `margin <= limit`

## What Return Type We Expect From The System

The system should return ranked candidates, not a single answer.

Conceptually:

```python
RankedStrategyResult(
    setup=PotentialSetup(...),
    entry_debit=...,
    scenario_pnls={...},
    expected_value=...,
    return_on_capital=...,
    probability_of_profit=...,
    worst_branch=...,
    score=...,
    notes=[...],
)
```

The final system output should be a ranked list of these results.

## What We Are Looking For In The Research Phase

We are looking for a framework that can:

- support about 30 families without special-case chaos
- produce many candidates per family
- stay fast enough for practical iteration
- remain interpretable to a human
- handle terminal and multi-step path models

We are not looking for:

- black-box RL
- a single giant optimization over raw contract positions with no family structure
- a system that only works for one-family scans

## Core Architectural Principle

The expensive object is not the strategy.
The expensive object is the contract-level scenario tensor.

Therefore:

- compute contract scenario values once
- reuse them across all family generators
- assemble strategy PnL by vector composition

This is what makes 30 families realistic instead of combinatorially hopeless.

## Practical System Components

The build should likely separate into:

- thesis schema module
- contract universe builder
- contract scenario tensor builder
- family registry
- family generators
- scorer and filter engine
- analysis writer

## Open Research Questions

- How thesis-centered should strike expansion be by default?
- Should families generate from raw contracts or branch-tagged buckets?
- How should assignment risk be approximated before execution time?
- Which families require multi-step scoring and which can safely use terminal scoring?
- When should search move from full enumeration to heuristic pruning?

## Bottom Line

We want:

- one thesis in
- one shared contract universe out
- many normalized setup candidates from many families
- one common scorer
- one ranked result set

That is the system we are building.
