"""Structured Pydantic schemas for C-STL agents, ledger, and rationale records.

Gold labels are intentionally excluded from `SampleInput` and all agent/debate
schemas so inference and adjudication cannot access ground-truth answers.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ParseStatus = Literal["ok", "repaired", "failed"]
EvidenceStatus = Literal[
    "visual_fact",
    "supported",
    "disputed",
    "unsupported",
    "alternative",
    "unresolved",
]
AdjudicationStatus = Literal["accepted", "rejected", "uncertain"]


def normalize_choice_label(value: str | None) -> str | None:
    """Normalize choice strings like 'a', 'A', '(A)', or '(a) text' to '(a)'."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    match = re.search(r"\(([a-zA-Z])\)", stripped)
    if match:
        return f"({match.group(1).lower()})"
    if len(stripped) == 1 and stripped.isalpha():
        return f"({stripped.lower()})"
    match_prefix = re.match(r"^([a-zA-Z])[).:\s]", stripped)
    if match_prefix:
        return f"({match_prefix.group(1).lower()})"
    return stripped


class ChoiceOption(BaseModel):
    """Single multiple-choice option."""

    letter: str
    text: str

    @field_validator("letter")
    @classmethod
    def _normalize_letter(cls, value: str) -> str:
        normalized = normalize_choice_label(value)
        if not normalized:
            raise ValueError("Choice letter cannot be empty")
        return normalized


class SampleInput(BaseModel):
    """Sanitized multimodal sample passed to inference/debate (no gold label)."""

    question_id: str
    image_path: str
    question_text: str
    choices: list[ChoiceOption] = Field(default_factory=list)
    category: str | None = None

    def format_question_and_choices(self) -> str:
        """Render question text and choices consistently."""
        if self.choices and "(a)" not in self.question_text.lower():
            lines = [self.question_text.strip()]
            for choice in self.choices:
                lines.append(f"{choice.letter} {choice.text}")
            return "\n".join(lines)
        return self.question_text.strip()


class GenerationMetadata(BaseModel):
    """Runtime and resource telemetry for a model call or sample."""

    backend: str = "mock"
    model_name: str = "mock"
    prompt_version: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    peak_vram_mb: float | None = None


class AgentResponse(BaseModel):
    """Structured Round 0 independent response from Agent A or Agent B."""

    agent_id: str
    prompt_version: str = ""
    caption: str = ""
    observations: list[str] = Field(default_factory=list)
    inferences: list[str] = Field(default_factory=list)
    reasoning: str = ""
    answer: str | None = None
    evidence: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parse_status: ParseStatus = "ok"
    raw_output: str = ""
    error: str | None = None

    @field_validator("answer")
    @classmethod
    def _normalize_answer(cls, value: str | None) -> str | None:
        return normalize_choice_label(value)


class ClaimChallenge(BaseModel):
    """Single targeted critique raised against another agent's claim."""

    target_claim: str
    challenge_type: Literal[
        "contradiction",
        "missing_evidence",
        "unsupported_inference",
        "alternative_interpretation",
    ] = "missing_evidence"
    explanation: str
    grounding_evidence: list[str] = Field(default_factory=list)


class ChallengeResponse(BaseModel):
    """Structured Round 1 challenge output from Agent B."""

    agent_id: str
    target_agent_id: str
    prompt_version: str = ""
    challenges: list[ClaimChallenge] = Field(default_factory=list)
    alternative_hypotheses: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    agrees_with_target: bool = False
    summary: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parse_status: ParseStatus = "ok"
    raw_output: str = ""
    error: str | None = None


class RevisionResponse(BaseModel):
    """Structured Round 2 revision output from Agent A or Agent B."""

    agent_id: str
    round_index: int = Field(ge=1)
    prompt_version: str = ""
    previous_answer: str | None = None
    revised_answer: str | None = None
    changed_answer: bool = False
    what_changed_and_why: str = ""
    caption: str = ""
    reasoning: str = ""
    evidence: list[str] = Field(default_factory=list)
    unresolved_uncertainty: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parse_status: ParseStatus = "ok"
    raw_output: str = ""
    error: str | None = None

    @field_validator("previous_answer", "revised_answer")
    @classmethod
    def _normalize_answers(cls, value: str | None) -> str | None:
        return normalize_choice_label(value)


class EvidenceItem(BaseModel):
    """Single provenance-tracked item inside the EvidenceLedger."""

    item_id: str
    claim: str
    support: list[str] = Field(default_factory=list)
    kind: Literal["observation", "inference", "hypothesis", "question"] = "observation"
    status: EvidenceStatus = "supported"
    source_agents: list[str] = Field(default_factory=list)
    round_index: int = 0
    challenge_notes: list[str] = Field(default_factory=list)


class EvidenceLedger(BaseModel):
    """Structured debate state preserving provenance and disputed status."""

    visual_facts: list[EvidenceItem] = Field(default_factory=list)
    supported_claims: list[EvidenceItem] = Field(default_factory=list)
    disputed_claims: list[EvidenceItem] = Field(default_factory=list)
    unsupported_claims: list[EvidenceItem] = Field(default_factory=list)
    alternative_hypotheses: list[EvidenceItem] = Field(default_factory=list)
    unresolved_questions: list[EvidenceItem] = Field(default_factory=list)
    evidence_sources: dict[str, list[str]] = Field(default_factory=dict)


class AdjudicationResult(BaseModel):
    """Structured decision produced by Agent C (Adjudicator)."""

    agent_id: str = "agent_c"
    prompt_version: str = ""
    status: AdjudicationStatus = "uncertain"
    final_answer: str | None = None
    final_caption: str = ""
    final_rationale: str = ""
    supporting_evidence: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    unresolved_ambiguity: list[str] = Field(default_factory=list)
    decision_explanation: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    parse_status: ParseStatus = "ok"
    raw_output: str = ""
    error: str | None = None

    @field_validator("final_answer")
    @classmethod
    def _normalize_final_answer(cls, value: str | None) -> str | None:
        return normalize_choice_label(value)


class CollaborativeRationale(BaseModel):
    """Complete per-sample debate output (without gold labels)."""

    question_id: str
    image_path: str
    category: str | None = None
    mode: str
    model_name: str
    role_diversity_note: str
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    initial_agent_a: AgentResponse | None = None
    initial_agent_b: AgentResponse | None = None
    challenges: list[ChallengeResponse] = Field(default_factory=list)
    revisions_a: list[RevisionResponse] = Field(default_factory=list)
    revisions_b: list[RevisionResponse] = Field(default_factory=list)
    ledger_snapshots: list[EvidenceLedger] = Field(default_factory=list)
    adjudication: AdjudicationResult | None = None
    final_caption: str = ""
    final_rationale: str = ""
    final_answer: str | None = None
    rounds_executed: int = 0
    call_metadata: list[GenerationMetadata] = Field(default_factory=list)
    # Raw model text for free-form (non-JSON) modes such as original_stl, kept for parse diagnostics.
    raw_outputs: list[str] = Field(default_factory=list)
    error: str | None = None

    @field_validator("final_answer")
    @classmethod
    def _normalize_answer(cls, value: str | None) -> str | None:
        return normalize_choice_label(value)


class FilterDecision(BaseModel):
    """Dataset-side eligibility decision for positive STL training data."""

    eligible_positive: bool
    reasons: list[str] = Field(default_factory=list)
    gold_answer: str | None = None
    gold_match: bool | None = None


class NegativeRationaleRecord(BaseModel):
    """Negative explanation record for an incorrect choice."""

    question_id: str
    incorrect_choice: str
    correct_choice: str
    caption: str
    explanation: str
    parse_status: ParseStatus = "ok"
    raw_output: str = ""
    error: str | None = None


class DebateDatasetRecord(BaseModel):
    """Full provenance record emitted to JSONL (debate + dataset-side evaluation)."""

    sample: SampleInput
    rationale: CollaborativeRationale
    filter_decision: FilterDecision | None = None
    negative_rationales: list[NegativeRationaleRecord] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
