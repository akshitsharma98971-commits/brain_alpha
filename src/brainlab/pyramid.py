"""Step 1: Find a Pyramid Gap across region x delay x dataset category."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brainlab.catalog import CatalogStore
from brainlab.ledger import TrialLedger

# Curated research themes inspired by Finding Alphas, Inside the Black Box,
# Quantitative Strategies for Achieving Alpha, and The Book of Alternative Data.
CATEGORY_THEME_SEEDS: dict[str, list[str]] = {
    "Analyst": [
        "analyst revision velocity and forecast dispersion",
        "earnings surprise persistence and consensus drift",
    ],
    "Fundamental": [
        "cash conversion quality and operating accruals",
        "capital allocation efficiency and return on invested capital",
    ],
    "Earnings": [
        "earnings quality and post-earnings announcement drift",
        "revenue surprise versus margin sustainability",
    ],
    "Model": [
        "multifactor earnings quality divergence",
        "cross-model valuation and revision spread",
    ],
    "Option": [
        "implied versus realized volatility skew",
        "option term structure and tail risk pricing",
    ],
    "Short Interest": [
        "short interest crowding and borrow utilization pressure",
        "short covering asymmetry versus fundamental quality",
    ],
    "News": [
        "news sentiment momentum and attention dispersion",
        "media tone divergence from price reaction",
    ],
    "Sentiment": [
        "sentiment dispersion and behavioral underreaction",
        "crowd optimism versus fundamental cash backing",
    ],
    "Institutions": [
        "institutional ownership accumulation and crowding",
        "smart money flow divergence from retail volume",
    ],
    "Insiders": [
        "insider cluster buying and conviction",
        "net insider accumulation versus valuation",
    ],
    "Imbalance": [
        "order flow imbalance and liquidity friction",
    ],
    "Risk": [
        "idiosyncratic volatility and downside semivariance asymmetry",
    ],
    "Price Volume": [
        "volume-confirmed efficiency and intraday volatility compression",
    ],
    "Social Media": [
        "social attention spikes versus institutional quality",
    ],
    "Macro": [
        "macro sensitivity dispersion across sectors",
    ],
    "Other": [
        "alternative supply chain and operating efficiency",
    ],
}


@dataclass(frozen=True)
class PyramidGap:
    region: str
    delay: int
    dataset_category: str
    dataset_count: int
    usable_fields: int
    underused_usable_fields: int
    draft_count: int
    confirmed_count: int
    passed_count: int
    priority_score: float
    suggested_theme: str


def find_pyramid_gaps(
    catalog: CatalogStore,
    ledger: TrialLedger,
    *,
    region: str = "USA",
    delay: int = 1,
    min_coverage: float = 0.70,
    preferred_categories: list[str] | None = None,
) -> list[PyramidGap]:
    """Rank under-tested region x delay x category gaps with high-coverage data."""
    catalog_rows = catalog.dataset_categories(min_coverage=min_coverage)
    coverage_rows = ledger.pyramid_coverage(region=region, delay=delay)
    tested_by_cat: dict[str, dict[str, Any]] = {
        row["dataset_category"].casefold(): row for row in coverage_rows
    }
    preferred_set = {c.casefold() for c in (preferred_categories or [])}

    gaps: list[PyramidGap] = []
    for row in catalog_rows:
        cat = str(row["dataset_category"])
        usable = int(row["usable_fields"] or 0)
        if usable <= 0:
            continue
        tested = tested_by_cat.get(cat.casefold(), {})
        draft = int(tested.get("draft_count", 0))
        confirmed = int(tested.get("confirmed_count", 0))
        passed = int(tested.get("passed_count", 0))
        underused = int(row["underused_usable_fields"] or 0)

        # Higher score for zero confirmed/passed cells with rich, underused catalog data.
        gap_bonus = 100.0 if confirmed == 0 else 25.0 / (confirmed + 1)
        draft_penalty = draft * 2.0
        data_score = min(usable, 500) * 0.08 + min(underused, 200) * 0.12
        pref_bonus = 50.0 if cat.casefold() in preferred_set else 0.0
        # Slight preference for non-price-volume orthogonal categories when uncrowded
        ortho_bonus = 10.0 if cat not in {"Price Volume", "Other"} else 0.0
        priority = round(gap_bonus + data_score + pref_bonus + ortho_bonus - draft_penalty, 2)

        seeds = CATEGORY_THEME_SEEDS.get(cat) or [f"{cat.lower()} quality and mispricing"]
        suggested_theme = seeds[draft % len(seeds)]
        gaps.append(
            PyramidGap(
                region=region,
                delay=delay,
                dataset_category=cat,
                dataset_count=int(row["dataset_count"] or 0),
                usable_fields=usable,
                underused_usable_fields=underused,
                draft_count=draft,
                confirmed_count=confirmed,
                passed_count=passed,
                priority_score=priority,
                suggested_theme=suggested_theme,
            )
        )
    gaps.sort(
        key=lambda g: (-g.priority_score, g.confirmed_count, -g.usable_fields, g.dataset_category)
    )
    return gaps
