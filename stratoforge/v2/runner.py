from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from time import perf_counter

from stratoforge.v2.contracts import RunDiagnostics, StratoforgeRunRequest, StratoforgeRunResult
from stratoforge.v2.families import generate_candidates
from stratoforge.v2.handoff import build_execution_handoffs
from stratoforge.v2.serialization import to_jsonable
from stratoforge.v2.solver import solve_candidates
from stratoforge.v2.tensor import build_scenario_tensor
from stratoforge.v2.universe import build_universe


def _digest(value: object) -> str:
    raw = json.dumps(to_jsonable(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def run_stratoforge_v2(request: StratoforgeRunRequest) -> StratoforgeRunResult:
    start = perf_counter()
    universe = build_universe(request)
    generation = generate_candidates(request, universe)
    tensor = build_scenario_tensor(request, universe)
    solved = solve_candidates(request, universe, tensor, generation.candidates)
    handoffs = build_execution_handoffs(
        request=request,
        universe=universe,
        ranked_candidates=solved.ranked_candidates,
    )
    elapsed_ms = int((perf_counter() - start) * 1000)
    diagnostics = RunDiagnostics(
        input_digest=_digest(request.forecast),
        market_snapshot_digest=_digest(request.market_snapshot),
        generated_candidate_count=len(generation.candidates),
        ranked_candidate_count=len(solved.ranked_candidates),
        filtered_candidate_count=solved.filtered_candidate_count,
        pricing_failure_count=len(tensor.tensor.failures),
        fallback_count=tensor.tensor.fallback_count,
        elapsed_ms=elapsed_ms,
        warnings=(
            f"rejected_contract_count={universe.rejected_contract_count}",
            "initial_v2_uses_bs_market_iv_decision_model",
        ),
    )
    return StratoforgeRunResult(
        context=replace(request.context, created_at=request.context.created_at),
        request_digest=_digest(request),
        scenario_tensor=tensor.tensor,
        ranked_candidates=solved.ranked_candidates,
        diagnostics=diagnostics,
        family_diagnostics=generation.diagnostics,
        execution_handoffs=handoffs,
    )
