"""Deterministic, local-only alpha idea drafts; no provider or BRAIN calls."""

from __future__ import annotations

import re

from brainlab.llm import AlphaIdea, SanitizedResearchContext


class OfflineIdeaGenerator:
    """Build a minimal idea from catalog metadata without calling an LLM."""

    def generate_idea(self, context: SanitizedResearchContext) -> AlphaIdea:
        available_fields = [
            field
            for field in context.catalog_fields
            if field.field_id not in context.used_field_ids
        ]
        if not available_fields:
            raise ValueError("No unused local catalog fields remain for an offline draft.")

        theme_terms = set(re.findall(r"[a-z0-9]+", context.theme.casefold()))
        scored_fields = []
        for field in available_fields:
            field_text = " ".join(
                (field.field_id, field.description, field.category, field.subcategory)
            ).casefold().replace("_", " ")
            field_terms = set(re.findall(r"[a-z0-9]+", field_text))
            matches = len(theme_terms & field_terms)
            # Prefer literal theme matches; use coverage only to break relevance ties.
            efficiency_match = int("efficiency" in field_terms)
            coverage = float(field.coverage) if field.coverage is not None else -1.0
            scored_fields.append((matches, efficiency_match, coverage, field))

        minimum_matches = min(2, len(theme_terms))
        scored_fields = [row for row in scored_fields if row[0] >= minimum_matches]
        if not scored_fields:
            raise ValueError(
                "The local catalog has no fields matching at least two theme terms; "
                "offline mode will not draft an unrelated signal. Try a more specific catalog term."
            )

        field = max(
            scored_fields,
            key=lambda row: (row[0], row[1], row[2], row[3].field_id),
        )[3]
        has_rank = any(operator.name == "rank" for operator in context.operator_catalog)
        expression = f"rank({field.field_id})" if has_rank else field.field_id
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
