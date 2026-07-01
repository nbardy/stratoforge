# Stratoforge 2 Redesign

## Goal

Stratoforge 2 turns a macro forecast into optimized option trades:

1. ingest a typed macro forecast
2. freeze a typed market snapshot
3. build a broad but relevant contract universe
4. price contracts once into a scenario tensor
5. generate candidate structures across many families
6. solve for the best risk-adjusted candidates
7. emit ranked analysis and optional executor-ready drafts

The engine should optimize trade ideas, not submit orders. Live execution remains a separate FinAgent step with IBKR quote checks, proposal audit, and explicit user confirmation.

## What Is Wrong With V1

V1 has the right shape but weak contracts:

- The input schema is permissive and unversioned.
- Contract identity is too narrow: expiry, strike, and right are not enough for mixed symbols, venues, currencies, or broker conIds.
- Calendar and diagonal structures are labeled `multi_step`, but the scorer still mostly uses per-branch terminal values.
- Model failures are often swallowed and only partially visible in output.
- The grammar enumerator is hand-shaped and undercovers institutional structures.
- Solver quality is mostly "enumerate then sort"; it does not search the payoff surface aggressively.
- Execution handoff is not a first-class contract, so ranked ideas and order proposals are too easy to blur.

## V2 Boundary

The stable API is in `stratoforge.v2.contracts`.

Core request:

```python
StratoforgeRunRequest(
    context=RunContext(...),
    forecast=MacroForecast(...),
    market_snapshot=MarketSnapshot(...),
    constraints=ConstraintSet(...),
    universe_policy=UniversePolicy(...),
    model_policy=ModelPolicy(...),
    scoring_policy=ScoringPolicy(...),
)
```

Core result:

```python
StratoforgeRunResult(
    context=...,
    request_digest=...,
    scenario_tensor=ScenarioTensor(...),
    ranked_candidates=(RankedCandidate(...),),
    diagnostics=RunDiagnostics(...),
    execution_drafts=(ExecutionDraft(...),),
)
```

The most important rule: Stratoforge consumes immutable market snapshots. It should not hide quote fetching, IBKR state, stale delayed data, or Yahoo fallback inside the optimizer.

## Input Contracts

`MacroForecast` is the user belief:

- underlying
- objective
- intent
- plain-English thesis
- scenario branches with probabilities, horizons, spot returns, vol/skew/rate shifts, jump shifts, and confidence
- optional path nodes for multi-step paths
- optional surface transforms for ATM vol, term structure, skew, smile curvature, event vol crush, persistence, and jump intensity
- optional objective spec that turns labels like `instant_crash` or `carry` into real scoring utility

`MarketSnapshot` is the market truth frozen for the run:

- spot and timestamp
- quote source and quote quality
- rates and dividend assumptions
- full option contract snapshots
- provider, bid, ask, mid, IV, greeks, OI, volume, conId, exchange, currency, and quote freshness

`ConstraintSet` is the fail-fast rulebook:

- budget, margin, notional, contract, and leg caps
- liquidity and quote-quality limits
- required scenario PnL floors
- allowed or forbidden families
- unbounded-loss and naked-short guards

`UniversePolicy`, `ModelPolicy`, and `ScoringPolicy` make the optimizer behavior explicit instead of burying it inside functions.

`CalibrationState` is part of the pricing contract:

- model role
- quote universe id
- objective function
- parameter constraints
- no-arb and fit gates
- holdout and walk-forward metrics
- fallback reason
- cache key

## Output Contracts

`ScenarioTensor` is the expensive reusable object. It stores per-contract, per-scenario, per-node values with:

- decision value
- entry value
- PnL from entry
- intrinsic value
- per-model values
- model role and confidence
- fallback provenance
- quote quality

`StrategyCandidate` is a normalized one-unit structure:

- stable candidate id
- family and name
- typed legs
- path-model requirement
- estimated debit, credit, margin, max loss
- assignment and unbounded-loss flags

`RankedCandidate` is the solved result:

- candidate
- scenario PnL vector
- expected value
- return on capital
- probability of profit and loss
- expected shortfall
- score components
- execution readiness
- blocking reasons and explanation

`ExecutionDraft` is optional and must stay separate from ranking. It can draft an executor JSON candidate, but it must carry `requires_live_reprice=True` unless the snapshot is live, fresh, executable-quality, and still inside the quoted spread policy.

`ExecutionHandoff` is the preferred bridge to FinAgent:

- source analysis/thesis/chain paths
- candidate id and rank
- generated time, quote snapshot time, and quote TTL
- objective, intent, path model, strategy, and reason
- normalized legs with IBKR expiry, strike, right, ratio, exchange, currency, multiplier, conId, and local symbol when available
- pricing evidence for every leg
- gate status, blocked reasons, fallback provenance, and missing IBKR fields
- order policy hints only, never permission to submit

`FamilyGenerationDiagnostics` records generated, rejected, and capped counts by family so coverage failures are visible instead of hidden inside a final candidate count.

## Universe Coverage

V2 should not be limited to the current static grammar list. The family registry should cover these groups:

- directional: long calls, long puts, synthetics, stock replacement
- verticals: debit and credit call/put spreads
- calendars and diagonals: single, double, diagonal, double diagonal, time fly
- volatility: straddles, strangles, reverse condors, backspreads
- range income: condors, iron flies, broken-wing condors, jade lizards
- butterflies: call, put, iron, broken-wing, skip-strike, ratio fly
- ratio and ladders: call/put ratio, call/put backspread, call/put ladder
- overlays: covered call, PMCC overlay, collar, fence, seagull
- carry and special cases: boxes, conversions, reversals, only in research mode unless explicitly allowed

Each family should implement a generator interface over `MarketSnapshot`, branch buckets, and `UniversePolicy`. Families return candidates; they do not price candidates, fetch quotes, or decide final ranking.

The v2 generator stack should be staged:

- `ThesisNormalizer`: branch targets, dated nodes, objective utility, hard and soft constraints.
- `ContractUniverseBuilder`: branch-aware expiries and strikes using DTE ratios, deltas, moneyness, expected moves, and tail envelopes.
- `LegPool`: scenario-valued reusable legs with quote, liquidity, greek, exercise, borrow, and dividend context.
- `FamilyKernelRegistry`: precise kernels for single, ordered vertical, ratio/backspread, fly, condor, mixed-right iron, front/back term, double-term, and stock-overlay families.
- `CandidateEmitter`: normalized one-lot templates with structural invariants enforced.
- `FilterDiagnostics`: generated/rejected/capped counts by family and reason.
- `SizerOptimizer`: size frontier candidates under debit, margin, portfolio exposure, and branch constraints.

## Better Solving

The default solver should be hybrid:

- Enumerate high-signal family templates around branch anchors.
- Use beam search per family to keep top structures by cheap approximate payoff.
- Build the full scenario tensor once and vector-compose strategy PnL.
- Rank on a Pareto front before final scoring so high-ROC, low-tail-risk ideas are not buried by raw EV.
- Use local mutation around top structures: widen/narrow strikes, roll expiries, alter ratios, and retest.
- Cache contract tensor rows, calibration state, family generation output, and score vectors by input digest.
- Batch Heston/Bates pricing across strikes and contracts instead of scalar pricing one contract at a time.
- Batch calibration residuals so structural calibration does not call scalar pricers per quote.
- Defer expensive diagnostic models until finalists or audit mode.
- Report multiple winner lists: best EV, best ROC with valid capital, best low-slippage, best tail hedge, and per-family frontier winners.

The first production target should be thousands to tens of thousands of candidates per run, not millions of unfiltered combinations.

## Pricing And Scenario Semantics

Model roles must be explicit:

- `BS`: market-IV anchor and fallback
- `SSVI`: current surface state
- `Bates`: primary dynamic repricer
- `Heston`: dynamic fallback
- `VG` and `MJD`: diagnostics unless they clear holdout gates

No equal-weight model averaging by default. Use the best model for its role, gate it, and report every fallback.

Multi-step paths should be real tensors, not labels. Calendars, diagonals, event jumps, and early-exit structures need path nodes because interim option value matters more than terminal intrinsic value.

Objective names must map to utility functions:

- `instant_crash`: optimize 1d/7d hedge PnL, expected shortfall, and drawdown coverage.
- `hold_down`: optimize survival through multiple down or flat nodes with branch PnL floors.
- `rebound_window`: reward convex upside after a timed recovery while penalizing failure branches.
- `carry`: optimize income net of tail loss, assignment risk, slippage, and liquidity.
- `income_overlay`: optimize premium harvested against existing exposure, with explicit encumbrance and assignment costs.

## Execution Safety

Stratoforge 2 must produce analysis first.

Only a separate FinAgent proposal builder may turn an `ExecutionHandoff` into `orders/{YYYY-MM-DD}/...json`. That builder must pull fresh IBKR quotes, portfolio, open orders, and account summary first.

The handoff layer must:

- state `intent`
- state `reason`
- use `BAG` orders for spread entries and exits
- default option entries to `Adaptive Patient`
- include model value versus limit
- block if live bid/ask is missing for executable mode
- require live reprice when the snapshot is delayed, stale, synthetic, or fallback-derived
- preserve the source `candidate_id`, `run_id`, and input digest for audit

Executable proposal creation is blocked if any leg is unqualified, lacks a two-sided IBKR quote, lacks required greeks or model anchors for option buys, uses stale quotes, uses Yahoo/disk/manual-IV fallback, or uses delayed market data without explicit acceptance.

## Build Order

1. Land and test `stratoforge.v2.contracts`.
2. Build a v1 adapter: current thesis/chain JSON to `StratoforgeRunRequest`.
3. Build the typed market snapshot loader and validators.
4. Build the scenario tensor with explicit model diagnostics and path nodes.
5. Port verticals, calendars, diagonals, backspreads, and butterflies as v2 families.
6. Add hybrid solver passes: enumerate, beam prune, local mutate, Pareto rank.
7. Add output writer for ranked analysis plus optional execution drafts.
8. Keep v1 runner as compatibility until v2 can reproduce known META/MU/SPY artifacts.

## First Slice

The first implementation slice should not be "all families." It should be:

- typed request/result contracts
- v1 artifact adapter
- live/delayed quote-quality validator
- v2 vertical spread family
- v2 tensor row builder using BS fallback only
- ranked output with explicit diagnostics

That slice proves the new boundary and lets us compare v1 versus v2 on existing analysis artifacts before expanding coverage.
