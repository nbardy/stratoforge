# Stratoforge Frontier Architecture

## Thesis

Stratoforge should not treat `BS`, `Heston`, `VG`, and future models as co-equal voters in a naive consensus.

The frontier design is a layered system:

1. surface state model
2. dynamic repricing model
3. historical/regime prior model
4. strategy scoring and gating layer

This is the right way to combine cross-sectional fit, forward dynamics, and macro-thesis structure selection.

## Executive Decision

If we are going aggressive, the target stack is:

- `BS` only as fallback, sanity anchor, and executable reference
- `SSVI` as the canonical same-time surface fit
- `Bates` as the primary dynamic repricer
- historical regime model over surface and realized-vol state
- optional `rough Heston` or `rough Bergomi` as the research frontier target

`VG` should not be a primary model in the frontier stack unless it proves itself on new holdout and walk-forward benchmarks.

`Heston` remains a transitional dynamic model because it is already implemented and reasonably strong, but it is not the intended end-state.

## Why This Stack

### BS

`BS` is not a structural market model here.

It is useful for:

- direct market-IV translation
- executable sanity checks
- fast fallback pricing
- spread or quote sanity baselines

It is not the canonical state model.

### SSVI

`SSVI` is the canonical market surface model.

It is the best next upgrade because it gives:

- materially better cross-sectional fit
- arbitrage-aware parameterization
- stable full-surface representation
- compact state variables that can be tracked through time

This is the right object to call "today's surface state."

### Bates

`Bates` is the primary dynamic repricer.

Why:

- plain Heston underfits short-dated downside crash wings
- macro-thesis hedges care about jump risk
- a Heston-plus-jumps model matches the use case better than a pure diffusion stoch-vol model

In other words:

- `SSVI` fits the market surface now
- `Bates` is used to evolve price/vol/jump state under scenarios

### Historical Regime Layer

The historical layer should not be hidden inside calibration.

It should explicitly estimate:

- regime state
- realized vol state
- jump/fear state
- persistence and transition probabilities

Candidate models:

- HMM or regime-switching filter
- realized-vol / GARCH-style state features
- Kalman or particle filter over latent surface state

This layer should inform:

- thesis priors
- scenario probabilities
- vol/jump shift priors
- confidence weighting in the scorer

### Rough-Vol Research Target

`rough Heston` or `rough Bergomi` is the frontier research track.

This should not block the main frontier build, but it is the correct long-run research target if we want better vol dynamics than Bates.

It only makes sense once:

- we have proper surface-fit benchmarks
- we have scenario repricing benchmarks
- we have infrastructure for batched or surrogate pricing

## Model Roles

Stratoforge should assign explicit roles to models.

### Role A: Market Anchor

- `BS` with market IV
- purpose: sanity, executable fallback, surface translation

### Role B: Surface State

- `SSVI`
- purpose: best same-time fit and compact surface state

### Role C: Dynamic Repricer

- `Bates` primary
- `Heston` interim fallback
- `rough Heston` or `rough Bergomi` research path

### Role D: Historical Prior

- HMM / state-space / realized-vol regime model
- purpose: scenario priors and confidence adjustment

### Role E: Scoring Gate

- fit-quality gate
- spread-normalized error gate
- holdout gate
- walk-forward gate

No model gets a vote if it fails its gate.

## Core Architectural Rule

Do not do equal-weight model averaging by default.

The scoring engine should use:

- best-in-role model
- fit-quality-weighted secondary references
- fallback policy

Examples:

- if `SSVI` fit is strong and `Bates` passes dynamic calibration quality, use `SSVI + Bates`
- if `Bates` fit fails, fall back to `SSVI + Heston`
- if the structural dynamic model fails entirely, fall back to `SSVI + BS`

`VG` should only enter if it wins benchmarks on:

- holdout pricing
- spread-normalized fit
- walk-forward repricing

## Frontier Calibration Order

### Step 1: Surface Fit

Fit `SSVI` to the option chain.

Store:

- surface parameters
- fit diagnostics
- no-arbitrage checks
- spread-normalized errors

### Step 2: Dynamic Fit

Fit `Bates` to either:

- raw liquid quotes
- or a reduced calibration set derived from the `SSVI` state

Store:

- fitted parameters
- dynamic fit diagnostics
- jump-state diagnostics

### Step 3: Historical State Update

Update regime state using:

- recent realized returns
- realized vol proxies
- current surface deformation from `SSVI`
- optional macro state features

Store:

- regime label
- transition probabilities
- shock persistence estimate

### Step 4: Scenario Tensor

For each thesis branch:

- evolve spot
- evolve surface state
- evolve jump/fear state
- price contract values under the chosen dynamic model

### Step 5: Candidate Scoring

Use:

- EV
- shortfall
- spread sensitivity
- path sensitivity
- model confidence
- regime consistency

## Suggested Module Layout

Add the following new modules under `stratoforge/stratoforge/`:

### Surface

- `surface/ssvi.py`
- `surface/ssvi_fit.py`
- `surface/arb_checks.py`
- `surface/surface_state.py`

### Dynamics

- `dynamics/bates.py`
- `dynamics/bates_fit.py`
- `dynamics/heston_fit.py`
- `dynamics/scenario_reprice.py`

### Regime

- `regime/features.py`
- `regime/hmm.py`
- `regime/state.py`

### Policy

- `policy/model_gating.py`
- `policy/fallbacks.py`
- `policy/model_stack.py`

### Benchmarks

- `benchmarks/surface_fit_benchmark.py`
- `benchmarks/dynamic_reprice_benchmark.py`
- `benchmarks/walk_forward_benchmark.py`

## Scoring Policy

The scorer should not ask "which single model is true?"

It should ask:

- what is today's surface?
- what dynamic engine should evolve that surface?
- how trustworthy is that engine today?
- what does the historical regime suggest about persistence and jump risk?

Then rank structures using:

- expected value
- expected shortfall
- loss probability
- return on hedge capital
- spread and slippage penalties
- model confidence penalties

## What To Deprecate

The following current ideas should be deprecated over time:

- naive equal-weight consensus across poorly fitting models
- `VG` as default co-equal model
- calibration policy based only on current absolute price RMSE
- single-layer thinking where the pricer is expected to encode regime dynamics

## Benchmark Policy

Every model change should be evaluated on:

- in-sample price RMSE
- spread-normalized error
- holdout quote error
- walk-forward repricing error
- end-to-end runtime
- stability of ranked top candidates

The benchmark hierarchy should be:

1. does it fit the current surface better?
2. does it predict nearby future quotes better?
3. does it materially change candidate ranking quality?
4. is the runtime acceptable?

No model becomes default on in-sample fit alone.

## Phased Build

### Phase 1

Replace the current structural default with:

- `BS` fallback
- `Heston` transitional default
- fit-quality gating

Also:

- switch Heston to faster solver policy
- add proper fit benchmark suite

### Phase 2

Add `SSVI` as the canonical surface layer.

This is the first real frontier upgrade.

### Phase 3

Add `Bates` and make it the primary dynamic repricer when fit quality passes gating.

### Phase 4

Add historical regime state over:

- `SSVI` parameters
- realized-vol features
- jump/fear features

Use this to shape thesis priors and scenario confidence.

### Phase 5

Research `rough Heston` or `rough Bergomi` with:

- batched pricing
- surrogate or JIT acceleration
- walk-forward benchmark requirement

## Immediate Recommendation

For the next implementation step:

1. keep `BS` as fallback only
2. stop treating `VG` as a default vote
3. add `SSVI`
4. add `Bates`
5. add model gating before consensus

This is the best aggressive path for Stratoforge.
