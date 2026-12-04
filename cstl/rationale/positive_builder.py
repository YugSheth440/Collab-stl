"""Positive STL training-set builder from collaborative debate outputs."""

from __future__ import annotations

from typing import Any

from cstl.config import AcceptanceConfig
from cstl.data.serializers import (
    to_stl_positive_extraction,
    to_stl_positive_sft_record,
)
from cstl.rationale.quality_filter import evaluate_rationale_quality
from cstl.schemas import CollaborativeRationale, FilterDecision, SampleInput


class PositiveRationaleBuilder:
    """Filters debate results with dataset-side gold labels and builds STL positive records."""

    def __init__(self, acceptance_config: AcceptanceConfig) -> None:
        self.acceptance_config = acceptance_config

    def build(
        self,
        items: list[tuple[SampleInput, CollaborativeRationale]],
        gold_answers: dict[str, str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[FilterDecision]]:
        """Return (stl_sft_records, stl_extraction_records, filter_decisions)."""
        sft_records: list[dict[str, Any]] = []
        extractions: list[dict[str, Any]] = []
        decisions: list[FilterDecision] = []

        for sample, rationale in items:
            gold = gold_answers.get(sample.question_id)
            decision = evaluate_rationale_quality(
                rationale=rationale,
                gold_answer=gold,
                acceptance=self.acceptance_config,
            )
            decisions.append(decision)
            if decision.eligible_positive:
                extractions.append(to_stl_positive_extraction(rationale))
                sft_records.append(to_stl_positive_sft_record(sample, rationale))

        return sft_records, extractions, decisions
