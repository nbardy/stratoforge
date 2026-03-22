from __future__ import annotations

from stratoforge.domain.setup import PotentialLeg, PotentialSetup


def _leg_token(leg: PotentialLeg) -> str:
    return (
        f"{leg.action[0]}{leg.qty}"
        f"{leg.right}{leg.expiry.isoformat().replace('-', '')}"
        f"@{leg.strike:g}"
    )


def canonical_setup_id(family: str, legs: tuple[PotentialLeg, ...]) -> str:
    ordered = sorted(
        legs,
        key=lambda leg: (
            leg.expiry.isoformat(),
            leg.right,
            leg.strike,
            leg.action,
            leg.qty,
        ),
    )
    return f"{family}|" + "|".join(_leg_token(leg) for leg in ordered)


def dedupe_setups(
    setups: list[PotentialSetup],
    limit_per_family: int | None = None,
) -> list[PotentialSetup]:
    by_key: dict[str, PotentialSetup] = {}
    family_counts: dict[str, int] = {}
    ordered: list[PotentialSetup] = []
    for setup in setups:
        if setup.canonical_id in by_key:
            continue
        current_count = family_counts.get(setup.family, 0)
        if limit_per_family is not None and current_count >= limit_per_family:
            continue
        by_key[setup.canonical_id] = setup
        family_counts[setup.family] = current_count + 1
        ordered.append(setup)
    return ordered
