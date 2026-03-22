from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from stratoforge.domain.setup import PotentialSetup
from stratoforge.domain.thesis import ThesisSchema
from stratoforge.search.search_space import SearchSpace


REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = REPO_ROOT / "analysis"


def _slugify(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")


def _default_output_base(thesis: ThesisSchema) -> Path:
    date_dir = ANALYSIS_ROOT / thesis.asof_date.isoformat()
    date_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")
    topic = _slugify(f"stratoforge_{thesis.symbol}_{thesis.objective}_{timestamp}")
    return date_dir / topic


def _summary_markdown(thesis: ThesisSchema, search_space: SearchSpace, candidates: list[PotentialSetup]) -> str:
    counts = Counter(candidate.family for candidate in candidates)
    lines = [
        f"# Stratoforge Candidate Universe — {thesis.symbol}",
        "",
        f"- as_of: `{thesis.asof_date.isoformat()}`",
        f"- objective: `{thesis.objective}`",
        f"- spot: `{thesis.spot}`",
        f"- branches: `{len(thesis.branches)}`",
        f"- candidate_count: `{len(candidates)}`",
        f"- expiries: `{len(search_space.expiries)}`",
        f"- expiry_pairs: `{len(search_space.expiry_pairs)}`",
        f"- strike_pool: `{len(search_space.strike_pool)}`",
        "",
        "## Family Counts",
        "",
    ]
    for family, count in sorted(counts.items()):
        lines.append(f"- `{family}`: `{count}`")

    lines.extend(["", "## Sample Candidates", ""])
    for candidate in candidates[:10]:
        lines.append(
            f"- `{candidate.family}` `{candidate.entry_style}` "
            f"`{candidate.estimated_net_debit}` "
            f"`{candidate.name}`"
        )
    return "\n".join(lines) + "\n"


def write_candidate_universe(
    *,
    thesis: ThesisSchema,
    search_space: SearchSpace,
    candidates: list[PotentialSetup],
    output_path: str | Path | None = None,
) -> tuple[Path, Path]:
    base = Path(output_path) if output_path is not None else _default_output_base(thesis)
    if base.suffix:
        json_path = base
        md_path = base.with_suffix(".md")
    else:
        json_path = base.with_suffix(".json")
        md_path = base.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "thesis": thesis.to_dict(),
        "search_space": search_space.to_dict(),
        "candidate_count": len(candidates),
        "family_counts": dict(Counter(candidate.family for candidate in candidates)),
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_summary_markdown(thesis, search_space, candidates), encoding="utf-8")
    return json_path, md_path
