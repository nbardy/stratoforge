from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from stratoforge.v2.contracts import RankedCandidate, StratoforgeRunRequest, StratoforgeRunResult
from stratoforge.v2.serialization import to_jsonable


def _slug(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def default_output_base(request: StratoforgeRunRequest, analysis_root: str | Path) -> Path:
    asof = request.context.asof_date or request.market_snapshot.asof_time.date()
    date_dir = Path(analysis_root) / asof.isoformat()
    date_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")
    topic = _slug(
        f"stratoforge2_{request.forecast.underlying.symbol}_{request.forecast.objective}_{timestamp}"
    )
    return date_dir / topic


def _candidate_line(candidate: RankedCandidate) -> str:
    return (
        f"- `#{candidate.rank}` `{candidate.candidate.family}` "
        f"`score={candidate.score.score}` "
        f"`EV={candidate.score.expected_value}` "
        f"`ROC={candidate.score.return_on_capital}` "
        f"`P(loss)={candidate.score.probability_of_loss:.2%}` "
        f"`max_loss={candidate.score.max_loss}` "
        f"`{candidate.candidate.structure_name}`"
    )


def summary_markdown(result: StratoforgeRunResult, *, top_n: int = 25) -> str:
    request = result.context
    ranked = result.ranked_candidates
    family_counts = Counter(candidate.candidate.family for candidate in ranked)
    multi_leg = sum(1 for candidate in ranked if len(candidate.candidate.legs) > 1)
    lines = [
        f"# Stratoforge 2 Run — {result.context.run_id}",
        "",
        f"- schema: `{result.context.schema_version}`",
        f"- request_digest: `{result.request_digest}`",
        f"- generated_candidates: `{result.diagnostics.generated_candidate_count}`",
        f"- ranked_candidates: `{result.diagnostics.ranked_candidate_count}`",
        f"- filtered_candidates: `{result.diagnostics.filtered_candidate_count}`",
        f"- tensor_rows: `{len(result.scenario_tensor.contract_values)}`",
        f"- multi_leg_ranked: `{multi_leg}`",
        f"- pricing_fallback_count: `{result.diagnostics.fallback_count}`",
        "",
        "## Family Counts",
        "",
    ]
    del request
    for family, count in sorted(family_counts.items()):
        lines.append(f"- `{family}`: `{count}`")
    lines.extend(["", "## Generation Diagnostics", ""])
    for diagnostic in result.family_diagnostics:
        lines.append(
            f"- `{diagnostic.family}` generated=`{diagnostic.generated_count}` "
            f"rejected=`{diagnostic.rejected_count}` capped=`{diagnostic.capped_count}`"
        )
    lines.extend(["", f"## Top {min(top_n, len(ranked))}", ""])
    for candidate in ranked[:top_n]:
        lines.append(_candidate_line(candidate))
    return "\n".join(lines) + "\n"


def write_result(
    *,
    result: StratoforgeRunResult,
    output_path: str | Path,
    top_n: int = 25,
) -> tuple[Path, Path]:
    base = Path(output_path)
    if base.suffix:
        json_path = base
        md_path = base.with_suffix(".md")
    else:
        json_path = base.with_suffix(".json")
        md_path = base.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(to_jsonable(result), indent=2), encoding="utf-8")
    md_path.write_text(summary_markdown(result, top_n=top_n), encoding="utf-8")
    return json_path, md_path
