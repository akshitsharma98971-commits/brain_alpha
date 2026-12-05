"""Deterministic, local-only alpha idea drafts; no provider or BRAIN calls."""

from __future__ import annotations

import re

from brainlab.llm import AlphaIdea, CatalogField, SanitizedResearchContext


class OfflineIdeaGenerator:
    """Build minimal type-safe ideas from catalog metadata without calling an LLM."""

    def _score_fields(
        self, context: SanitizedResearchContext, *, exclude_ids: set[str] | None = None
    ) -> list[CatalogField]:
        excluded = set(context.used_field_ids) | (exclude_ids or set())
        available = [f for f in context.catalog_fields if f.field_id not in excluded]
        if not available:
            raise ValueError("No unused local catalog fields remain for an offline draft.")

        theme_terms = set(re.findall(r"[a-z0-9]+", context.theme.casefold()))
        scored = []
        for field in available:
            field_text = (
                " ".join((field.field_id, field.description, field.category, field.subcategory))
                .casefold()
                .replace("_", " ")
            )
            field_terms = set(re.findall(r"[a-z0-9]+", field_text))
            matches = len(theme_terms & field_terms)
            efficiency_match = int("efficiency" in field_terms)
            coverage = float(field.coverage) if field.coverage is not None else -1.0
            scored.append((matches, efficiency_match, coverage, field))

        minimum_matches = min(2, len(theme_terms))
        filtered = [row for row in scored if row[0] >= minimum_matches]
        if not filtered:
            raise ValueError(
                "The local catalog has no fields matching at least two theme terms; "
                "offline mode will not draft an unrelated signal. Try a more specific catalog term."
            )
        filtered.sort(key=lambda row: (row[0], row[1], row[2], row[3].field_id), reverse=True)
        return [row[3] for row in filtered]

    def _build_idea(self, field: CatalogField, context: SanitizedResearchContext) -> AlphaIdea:
        op_names = {op.name for op in context.operator_catalog}
        inner = field.field_id
        if field.data_type.upper() == "VECTOR" and "vec_avg" in op_names:
            inner = f"vec_avg({field.field_id})"
        expression = f"rank({inner})" if "rank" in op_names else inner
        description = field.description.strip() or field.field_id

        return AlphaIdea.model_validate(
            {
                "hypothesis": (
                    f"The catalog field {description} may contain a cross-sectional signal related "
                    f"to {context.theme}. This simple draft is a starting point for testing, not a "
                    "claim that the relationship exists."
                ),
                "inefficiency": (
                    "Catalog metadata alone cannot establish an inefficiency; any effect must be "
                    "checked with historical simulation and robustness tests."
                ),
                "counterparty": (
                    "Market participants who react differently to information in this field."
                ),
                "horizon": "Unknown until a full simulation and stability checks are completed.",
                "expected_sign": (
                    "Unspecified. Verify whether higher values are favorable from the catalog "
                    "documentation before interpreting this ranked signal."
                ),
                "failure_conditions": (
                    "Falsified if IS Sharpe < 1.0, turnover >= 0.30, "
                    "or sub-universe Sharpe drops below 70%."
                ),
                "falsification_test": "Stop if baseline IS Sharpe < 0.85 or single-year PnL > 40%.",
                "dataset_category": field.category,
                "fields": [field.field_id],
                "expression": expression,
                "category_target": "Regular",
                "settings": {
                    "instrumentType": "EQUITY",
                    "region": "USA",
                    "delay": 1,
                    "universe": "TOP3000",
                    "language": "FASTEXPR",
                    "neutralization": "SECTOR",
                    "truncation": 0.02,
                    "decay": 3,
                    "pasteurization": "ON",
                    "unitHandling": "VERIFY",
                    "nanHandling": "ON",
                },
                "why_not_a_clone": (
                    "This is a one-field offline heuristic draft. Catalog metadata does not show "
                    "whether its idea is novel or distinct from existing alphas."
                ),
                "known_risks": [
                    "The offline generator does not infer or verify the field's semantics.",
                    "No simulation metrics or evidence of predictive value are available.",
                ],
            }
        )

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        ranked = self._score_fields(context)
        return self._build_idea(ranked[0], context)

    def generate_ideas(self, context: SanitizedResearchContext, count: int = 3) -> list[AlphaIdea]:
        ranked = self._score_fields(context)
        return [self._build_idea(field, context) for field in ranked[: max(1, count)]]
