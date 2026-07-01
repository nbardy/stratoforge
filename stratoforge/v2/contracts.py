from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal


SchemaVersion = Literal["stratoforge.run.v2"]
Currency = str

Objective = Literal[
    "instant_crash",
    "hold_down",
    "carry",
    "rebound_window",
    "vol_expansion",
    "vol_compression",
    "stock_replacement",
    "income_overlay",
]
ObjectiveMetric = Literal[
    "expected_value",
    "return_on_capital",
    "expected_shortfall",
    "max_loss",
    "probability_of_loss",
    "probability_of_profit",
    "drawdown_coverage",
    "carry_yield",
    "theta_burn",
    "liquidity_cost",
    "model_confidence",
]
Intent = Literal["add", "replace", "trim", "close", "research"]
PathModel = Literal["terminal", "linear_path", "multi_step", "event_jump"]
Action = Literal["BUY", "SELL"]
Right = Literal["C", "P"]
LegType = Literal["option", "stock", "cash"]
QuoteQuality = Literal["live", "delayed", "stale", "synthetic", "fallback", "missing"]
EntryMark = Literal["mid", "natural", "model", "limit_cap", "manual"]
PricingRole = Literal["market_anchor", "surface_state", "dynamic_repricer", "fallback", "diagnostic"]
FallbackPolicy = Literal["fail_loud", "allow_research_only", "allow_rank_only"]
ExecutionReadiness = Literal["analysis_only", "proposal_ready", "needs_live_reprice", "blocked"]
SearchMode = Literal["enumerate", "beam", "local_search", "hybrid"]


@dataclass(frozen=True)
class UnderlyingRef:
    symbol: str
    sec_type: str = "STK"
    exchange: str = "SMART"
    currency: Currency = "USD"
    con_id: int | None = None


@dataclass(frozen=True)
class RunContext:
    run_id: str
    schema_version: SchemaVersion = "stratoforge.run.v2"
    created_at: datetime | None = None
    asof_date: date | None = None
    source: str = "manual"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForecastBranch:
    label: str
    probability: float
    horizon_days: int
    path_model: PathModel
    spot_return: float
    vol_shift: float = 0.0
    skew_shift: float = 0.0
    rate_shift: float = 0.0
    dividend_shift: float = 0.0
    jump_intensity_shift: float = 0.0
    confidence: float = 1.0
    rationale: str = ""


@dataclass(frozen=True)
class SurfaceTransform:
    branch_label: str
    atm_vol_shift: float = 0.0
    term_structure_shift: float = 0.0
    skew_shift: float = 0.0
    smile_curvature_shift: float = 0.0
    event_vol_crush: float = 0.0
    vol_persistence: float = 1.0
    jump_intensity_shift: float = 0.0


@dataclass(frozen=True)
class PathNode:
    branch_label: str
    node_label: str
    day: int
    spot_return: float
    vol_shift: float = 0.0
    skew_shift: float = 0.0
    jump_intensity_shift: float = 0.0


@dataclass(frozen=True)
class ObjectiveSpec:
    objective: Objective
    primary_metric: ObjectiveMetric
    maximize: tuple[ObjectiveMetric, ...] = ("expected_value",)
    minimize: tuple[ObjectiveMetric, ...] = ("expected_shortfall", "max_loss")
    branch_floor_labels: tuple[str, ...] = ()
    branch_floor_values: tuple[float, ...] = ()
    tail_loss_alpha: float = 0.05
    minimum_probability_of_profit: float | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MacroForecast:
    underlying: UnderlyingRef
    objective: Objective
    intent: Intent
    thesis: str
    branches: tuple[ForecastBranch, ...]
    objective_spec: ObjectiveSpec | None = None
    path_nodes: tuple[PathNode, ...] = ()
    surface_transforms: tuple[SurfaceTransform, ...] = ()
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConstraintSet:
    max_debit: float | None = None
    max_margin: float | None = None
    max_notional: float | None = None
    max_contracts: int | None = None
    max_legs: int | None = None
    min_open_interest: int = 0
    min_volume: int = 0
    max_bid_ask_pct: float | None = None
    max_quote_age_seconds: int | None = None
    required_pnl: tuple[tuple[str, float], ...] = ()
    forbidden_families: tuple[str, ...] = ()
    allowed_families: tuple[str, ...] = ()
    forbid_unbounded_loss: bool = True
    forbid_naked_short_options: bool = True


@dataclass(frozen=True)
class UniversePolicy:
    search_mode: SearchMode = "hybrid"
    min_dte: int = 1
    max_dte: int = 730
    expiries_per_branch: int = 4
    front_back_pairs_per_branch: int = 8
    strike_window_pct: float = 0.35
    extra_strikes_per_anchor: int = 6
    include_stock_legs: bool = False
    keep_filtered_contracts_for_diagnostics: bool = True


@dataclass(frozen=True)
class ModelPolicy:
    fallback_policy: FallbackPolicy = "allow_rank_only"
    market_anchor: str = "BS"
    surface_state: str = "SSVI"
    dynamic_repricer: str = "Bates"
    dynamic_fallback: str = "Heston"
    diagnostic_models: tuple[str, ...] = ("VG", "MJD")
    require_surface_arb_checks: bool = True
    require_holdout_gate: bool = False


@dataclass(frozen=True)
class CalibrationState:
    model: str
    role: PricingRole
    quote_universe_id: str
    objective_function: str
    weighted: bool
    parameter_constraints: tuple[str, ...]
    rmse: float | None
    spread_normalized_rmse: float | None = None
    holdout_rmse: float | None = None
    walk_forward_rmse: float | None = None
    passed_gate: bool = False
    fallback_reason: str | None = None
    cache_key: str | None = None


@dataclass(frozen=True)
class ScoringPolicy:
    primary_score: str = "risk_adjusted_ev"
    optimize_for: tuple[str, ...] = ("expected_value", "return_on_capital", "expected_shortfall")
    hard_filter_first: bool = True
    ev_weight: float = 1.0
    shortfall_weight: float = 1.0
    slippage_weight: float = 1.0
    model_uncertainty_weight: float = 1.0
    assignment_weight: float = 1.0
    concentration_weight: float = 1.0
    liquidity_weight: float = 1.0


@dataclass(frozen=True)
class StratoforgeRunRequest:
    context: RunContext
    forecast: MacroForecast
    market_snapshot: "MarketSnapshot"
    constraints: ConstraintSet = field(default_factory=ConstraintSet)
    universe_policy: UniversePolicy = field(default_factory=UniversePolicy)
    model_policy: ModelPolicy = field(default_factory=ModelPolicy)
    scoring_policy: ScoringPolicy = field(default_factory=ScoringPolicy)


@dataclass(frozen=True)
class OptionInstrument:
    symbol: str
    expiry: date
    strike: float
    right: Right
    exchange: str = "SMART"
    currency: Currency = "USD"
    multiplier: int = 100
    con_id: int | None = None
    local_symbol: str | None = None


@dataclass(frozen=True)
class QuoteSnapshot:
    bid: float | None = None
    ask: float | None = None
    mid: float | None = None
    last: float | None = None
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    open_interest: int | None = None
    volume: int | None = None
    quote_time: datetime | None = None
    provider: str = "unknown"
    quality: QuoteQuality = "missing"


@dataclass(frozen=True)
class ContractSnapshot:
    contract_id: str
    instrument: OptionInstrument
    quote: QuoteSnapshot
    branch_tags: tuple[str, ...] = ()
    liquidity_score: float | None = None
    relevance_score: float | None = None
    rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarketSnapshot:
    snapshot_id: str
    underlying: UnderlyingRef
    spot: float
    asof_time: datetime
    source: str
    quote_quality: QuoteQuality
    risk_free_rate: float = 0.0
    dividend_yield: float = 0.0
    contracts: tuple[ContractSnapshot, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class StrategyLeg:
    leg_id: str
    leg_type: LegType
    action: Action
    ratio: int
    contract_id: str | None = None
    instrument: OptionInstrument | UnderlyingRef | None = None


@dataclass(frozen=True)
class StrategyCandidate:
    candidate_id: str
    family: str
    structure_name: str
    legs: tuple[StrategyLeg, ...]
    generation_source: str
    path_model_required: PathModel
    entry_mark: EntryMark = "mid"
    estimated_debit: float | None = None
    estimated_credit: float | None = None
    estimated_margin: float | None = None
    max_loss_estimate: float | None = None
    assignment_risk: str = "unknown"
    unbounded_loss: bool = False
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelValue:
    model: str
    role: PricingRole
    value: float | None
    confidence: float
    used_for_decision: bool
    fallback_used: bool = False
    failure_reason: str | None = None


@dataclass(frozen=True)
class ContractScenarioValue:
    contract_id: str
    branch_label: str
    node_label: str
    decision_value: float
    entry_value: float
    pnl_from_entry: float
    intrinsic_value: float
    model_values: tuple[ModelValue, ...]
    model_dispersion: float
    quote_quality: QuoteQuality


@dataclass(frozen=True)
class ScenarioTensor:
    tensor_id: str
    contract_values: tuple[ContractScenarioValue, ...]
    decision_model: str
    calibrations: tuple[CalibrationState, ...] = ()
    fallback_count: int = 0
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioPnl:
    branch_label: str
    pnl: float
    probability: float
    path_model: PathModel
    worst_node_label: str | None = None
    model_dispersion: float = 0.0


@dataclass(frozen=True)
class ScoreBreakdown:
    expected_value: float
    return_on_capital: float | None
    probability_of_profit: float
    probability_of_loss: float
    expected_shortfall: float
    max_loss: float
    slippage_penalty: float = 0.0
    assignment_penalty: float = 0.0
    model_uncertainty_penalty: float = 0.0
    concentration_penalty: float = 0.0
    liquidity_penalty: float = 0.0
    score: float = 0.0


@dataclass(frozen=True)
class RankedCandidate:
    rank: int
    candidate: StrategyCandidate
    scenario_pnls: tuple[ScenarioPnl, ...]
    score: ScoreBreakdown
    execution_readiness: ExecutionReadiness
    blocking_reasons: tuple[str, ...] = ()
    explanation: tuple[str, ...] = ()


@dataclass(frozen=True)
class NormalizedExecutionLeg:
    symbol: str
    action: Action
    ratio: int
    quantity: int
    expiry_yyyy_mm_dd: date | None = None
    expiry_ibkr: str | None = None
    strike: float | None = None
    right: Right | None = None
    multiplier: int = 100
    exchange: str = "SMART"
    currency: Currency = "USD"
    con_id: int | None = None
    local_symbol: str | None = None


@dataclass(frozen=True)
class PricingEvidence:
    leg_id: str
    quote_quality: QuoteQuality
    bid: float | None = None
    ask: float | None = None
    mid: float | None = None
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    ibkr_model_price: float | None = None
    repo_model_anchor: float | None = None
    quote_present: bool = False
    missing_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionGate:
    status: ExecutionReadiness
    user_confirm_required: bool = True
    can_auto_submit: bool = False
    used_fallback: bool = False
    fallback_source: str | None = None
    blocked_reasons: tuple[str, ...] = ()
    missing_ibkr_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class OrderPolicyHint:
    order_type: Literal["LMT"] = "LMT"
    algo: str = "Adaptive"
    algo_priority: str = "Patient"
    tif: str = "DAY"
    tick_size: float | None = None
    limit_cap: float | None = None
    limit_floor: float | None = None
    tranche_count: int = 1
    requires_bag: bool = True


@dataclass(frozen=True)
class ExecutionHandoff:
    schema_version: Literal["stratoforge.execution_handoff.v2"]
    source_analysis_path: str
    source_thesis_path: str | None
    source_chain_path: str | None
    candidate_id: str
    rank: int
    generated_at: datetime
    quote_snapshot_at: datetime | None
    quote_ttl_seconds: int | None
    objective: Objective
    intent: Intent
    path_model: PathModel
    strategy: str
    reason: str
    legs: tuple[NormalizedExecutionLeg, ...]
    pricing_evidence: tuple[PricingEvidence, ...]
    gate: ExecutionGate
    order_policy: OrderPolicyHint


@dataclass(frozen=True)
class ExecutionDraft:
    candidate_id: str
    intent: Intent
    proposal_kind: Literal["analysis_only", "executor_json"] = "analysis_only"
    order_action: Action | None = None
    limit_price: float | None = None
    limit_source: EntryMark | None = None
    tif: str = "DAY"
    algo: str | None = "Adaptive"
    algo_priority: str | None = "Patient"
    requires_live_reprice: bool = True
    reason: str = ""


@dataclass(frozen=True)
class RunDiagnostics:
    input_digest: str
    market_snapshot_digest: str
    generated_candidate_count: int
    ranked_candidate_count: int
    filtered_candidate_count: int
    pricing_failure_count: int
    fallback_count: int
    elapsed_ms: int | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilyGenerationDiagnostics:
    family: str
    generated_count: int
    rejected_count: int
    capped_count: int
    rejection_reasons: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class StratoforgeRunResult:
    context: RunContext
    request_digest: str
    scenario_tensor: ScenarioTensor
    ranked_candidates: tuple[RankedCandidate, ...]
    diagnostics: RunDiagnostics
    family_diagnostics: tuple[FamilyGenerationDiagnostics, ...] = ()
    execution_handoffs: tuple[ExecutionHandoff, ...] = ()
    execution_drafts: tuple[ExecutionDraft, ...] = ()
