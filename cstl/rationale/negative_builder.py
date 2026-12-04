"""Negative STL rationale builder preserving original STL semantics."""

from __future__ import annotations

import re
from typing import Any

from cstl.config import CSTLConfig
from cstl.data.serializers import to_stl_negative_extraction, to_stl_negative_sft_record
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import PROMPT_VERSIONS, build_stl_negative_prompt
from cstl.schemas import (
    CollaborativeRationale,
    FilterDecision,
    NegativeRationaleRecord,
    SampleInput,
)


def parse_stl_negative_response(raw_text: str) -> tuple[str, str]:
    """Parse CAPTION and EXPLANATION sections matching stl/extraction_neg.py."""
    cap_m = re.search(r"CAPTION:\s*(.*?)\s*(?:EXPLANATION:|$)", raw_text, re.DOTALL | re.IGNORECASE)
    expl_m = re.search(r"EXPLANATION:\s*(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    caption = cap_m.group(1).strip() if cap_m else ""
    explanation = expl_m.group(1).strip() if expl_m else ""
    if explanation.count("0") > 50:
        return "", ""
    return caption, explanation


def _format_verified_debate_context(rationale: CollaborativeRationale) -> str | None:
    """Extract only grounded visual facts / verified evidence (never unverified guesses)."""
    parts: list[str] = []
    if rationale.adjudication and rationale.adjudication.supporting_evidence:
        parts.extend(f"- {ev}" for ev in rationale.adjudication.supporting_evidence)
    elif rationale.ledger_snapshots:
        latest = rationale.ledger_snapshots[-1]
        parts.extend(f"- {item.claim}" for item in latest.visual_facts)
    return "\n".join(parts) if parts else None


class NegativeRationaleBuilder:
    """Generates STL-compatible negative rationales for incorrect options of eligible samples."""

    def __init__(self, vlm: VLMInterface, config: CSTLConfig) -> None:
        self.vlm = vlm
        self.config = config

    def build_for_sample(
        self,
        sample: SampleInput,
        rationale: CollaborativeRationale,
        decision: FilterDecision,
        image: Any = None,
    ) -> list[NegativeRationaleRecord]:
        """Generate one negative rationale per incorrect choice using the correct answer as guide."""
        if not decision.eligible_positive or not decision.gold_answer:
            return []

        correct_choice = decision.gold_answer
        img = image if image is not None else sample.image_path
        debate_ctx = (
            _format_verified_debate_context(rationale)
            if self.config.acceptance.include_negative_debate_context
            else None
        )

        records: list[NegativeRationaleRecord] = []
        for choice in sample.choices:
            if choice.letter == correct_choice:
                continue

            prompt = build_stl_negative_prompt(
                question=sample.question_text,
                correct_choice=correct_choice,
                incorrect_choice=choice.letter,
                debate_context=debate_ctx,
            )
            result = self.vlm.generate(
                image=img,
                prompt=prompt,
                generation_config=self.config.generation,
                conversation_context=None,
                prompt_version=PROMPT_VERSIONS["stl_negative"],
                role_tag="stl_negative",
            )
            caption, explanation = parse_stl_negative_response(result.text)
            parse_ok = bool(caption and explanation)
            records.append(
                NegativeRationaleRecord(
                    question_id=sample.question_id,
                    incorrect_choice=choice.letter,
                    correct_choice=correct_choice,
                    caption=caption,
                    explanation=explanation,
                    parse_status="ok" if parse_ok else "failed",
                    raw_output=result.text,
                    error=None if parse_ok else "Missing CAPTION or EXPLANATION",
                )
            )
        return records

    def build_dataset(
        self,
        items: list[tuple[SampleInput, CollaborativeRationale, FilterDecision]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[NegativeRationaleRecord]]:
        """Build STL negative SFT JSON records and extraction JSON records."""
        sft_records: list[dict[str, Any]] = []
        extractions: list[dict[str, Any]] = []
        all_neg_records: list[NegativeRationaleRecord] = []

        for sample, rationale, decision in items:
            neg_list = self.build_for_sample(sample=sample, rationale=rationale, decision=decision)
            for neg in neg_list:
                all_neg_records.append(neg)
                if neg.parse_status != "failed" and neg.caption and neg.explanation:
                    extractions.append(to_stl_negative_extraction(neg))
                    sft_records.append(to_stl_negative_sft_record(sample, neg))

        return sft_records, extractions, all_neg_records
