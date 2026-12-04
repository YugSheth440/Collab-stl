"""Agent C: Evidence-based adjudicator capable of returning 'uncertain'."""

from __future__ import annotations

from typing import Any

from cstl.agents.base_agent import BaseAgent
from cstl.config import GenerationConfig
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import PROMPT_VERSIONS, build_adjudicator_prompt
from cstl.schemas import (
    AdjudicationResult,
    AgentResponse,
    ChallengeResponse,
    EvidenceLedger,
    GenerationMetadata,
    RevisionResponse,
    SampleInput,
)

_ADJUDICATOR_KEYS = [
    "status",
    "final_answer",
    "final_caption",
    "final_rationale",
    "supporting_evidence",
    "unsupported_claims",
    "unresolved_ambiguity",
    "decision_explanation",
    "confidence",
]


class AdjudicatorAgent(BaseAgent):
    """Agent C: judges visual evidence support across debate turns."""

    def __init__(
        self,
        vlm: VLMInterface,
        generation_config: GenerationConfig,
        agent_id: str = "agent_c",
    ) -> None:
        super().__init__(agent_id=agent_id, vlm=vlm, generation_config=generation_config)

    def adjudicate(
        self,
        sample: SampleInput,
        image: Any,
        initial_a: AgentResponse,
        initial_b: AgentResponse,
        challenges: list[ChallengeResponse],
        revisions_a: list[RevisionResponse],
        revisions_b: list[RevisionResponse],
        ledger: EvidenceLedger,
    ) -> tuple[AdjudicationResult, list[GenerationMetadata]]:
        """Evaluate evidence support (not majority vote) and return accepted/rejected/uncertain."""
        debate_bundle = {
            "initial_agent_a": initial_a.model_dump(exclude={"raw_output"}),
            "initial_agent_b": initial_b.model_dump(exclude={"raw_output"}),
            "challenges": [c.model_dump(exclude={"raw_output"}) for c in challenges],
            "revisions_a": [r.model_dump(exclude={"raw_output"}) for r in revisions_a],
            "revisions_b": [r.model_dump(exclude={"raw_output"}) for r in revisions_b],
            "evidence_ledger": ledger.model_dump(),
        }
        prompt = build_adjudicator_prompt(
            question_and_choices=sample.format_question_and_choices(),
            debate_bundle=debate_bundle,
        )
        version = PROMPT_VERSIONS["adjudicator"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=AdjudicationResult,
            expected_keys=_ADJUDICATOR_KEYS,
            prompt_version=version,
            role_tag="agent_c_adjudicate",
            fixed_fields={"agent_id": self.agent_id, "prompt_version": version},
        )
