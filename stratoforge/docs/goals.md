# Stratoforge Goals

## Mission

Build a thesis-driven options strategy scanner that can take a macro view, generate a wide but relevant contract universe, enumerate many advanced option structure families, and rank the resulting candidates on scenario-aware economics instead of hand-picked intuition.

## Why This Exists

The current workflow is too manual.

We can price individual ideas and run targeted scans, but we do not yet have a general engine that can:

- encode a macro thesis once
- search broadly across strikes and expiries
- express many strategy families in a common way
- compare them under the same scenario set
- rank them on a user-defined objective with hard branch constraints

Stratoforge is the missing optimizer layer.

## Primary Goals

- Accept a structured thesis with spot branches, horizons, probabilities, and path assumptions.
- Build one shared live contract universe for the thesis instead of letting each strategy family pick contracts independently.
- Support a large family registry, targeting roughly 30 advanced option structures.
- Evaluate each candidate under the same scenario tensor.
- Rank candidates on expected value plus constraint-aware penalties.
- Expose both learning-mode and executable-mode outputs.
- Save typed inputs and outputs under `analysis/{YYYY-MM-DD}/`.

## User Outcome

Given a thesis like:

- mild upside branch
- middle grind-down branch
- crash branch

the system should return:

- the best structures for that thesis
- why they rank well
- where they fail
- what they cost
- how path-sensitive they are

## Scope For V1

- Single-underlying scans
- Live IBKR-first contract snapshots
- Shared thesis schema
- Shared contract universe builder
- Strategy-family generators
- Scenario scoring with `book / hedge / combined`
- Hard branch constraints like `PnL(+2) >= 0`
- Ranking by EV, return on hedge capital, worst branch, and loss probability

## Non-Goals For V1

- Full order execution automation
- Intraday dynamic hedging
- Cross-underlying optimization
- Reinforcement learning or opaque black-box search
- Pretending calendars and diagonals can be ranked correctly without path nodes

## Design Principles

- One thesis, one universe, many families
- IBKR-first for live decisions
- No silent fallback for executable pricing
- Path-aware treatment for calendars and diagonals
- Hard constraints before score sorting
- Reuse contract-level scenario vectors across strategy families

## Success Criteria

- A user can define a thesis once and scan thousands of candidates quickly.
- The engine can compare at least 5 core families correctly end to end.
- The architecture scales to about 30 families without redesign.
- The top-ranked ideas are meaningfully better than manual guessing.
- The output is inspectable enough that a human can understand why the top ideas won.

## Target Family List

Initial core:

- vertical spreads
- calendars
- diagonals
- butterflies
- broken-wing butterflies
- condors
- broken-wing condors
- backspreads
- ratio spreads
- collars

Expanded target:

- iron condors
- iron butterflies
- jade lizards
- seagulls
- risk reversals
- call ladders
- put ladders
- double diagonals
- double calendars
- time flies
- skip-strike flies
- ratio flies
- ratio condors
- box-like carry structures
- custom weighted multi-leg structures

## Near-Term Milestones

1. Thesis schema
2. Contract universe builder
3. Family registry and generator interface
4. Scenario tensor and scoring engine
5. Ranked candidate report
6. Add more family types until the registry covers the target menu
