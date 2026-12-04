"""Agent A: Primary visual reasoning agent."""

from __future__ import annotations

from typing import Any

from cstl.agents.base_agent import BaseAgent
from cstl.config import GenerationConfig
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import (
    PROMPT_VERSIONS,
    build_agent_a_prompt,
    build_revision_prompt,
)
from cstl.schemas import (
    AgentResponse,
    ChallengeResponse,
    EvidenceLedger,
    GenerationMetadata,
    RevisionResponse,
    SampleInput,
)

_INITIAL_KEYS = [
    "caption",
    "observations",
    "inferences",
    "reasoning",
    "answer",
    "evidence",
    "uncertainty",
    "alternative_interpretations",
    "confidence",
]

_REVISION_KEYS = [
    "revised_answer",
    "changed_answer",
    "what_changed_and_why",
    "caption",
    "reasoning",
    "evidence",
    "unresolved_uncertainty",
    "confidence",
]


class ReasoningAgent(BaseAgent):
    """Agent A: independent visual reasoner and responder to challenges."""

    def __init__(
        self,
        vlm: VLMInterface,
        generation_config: GenerationConfig,
        agent_id: str = "agent_a",
    ) -> None:
        super().__init__(agent_id=agent_id, vlm=vlm, generation_config=generation_config)

    def run_initial(
        self,
        sample: SampleInput,
        image: Any,
    ) -> tuple[AgentResponse, list[GenerationMetadata]]:
        """Independently inspect image and question without seeing Agent B."""
        prompt = build_agent_a_prompt(sample.format_question_and_choices())
        version = PROMPT_VERSIONS["agent_a_initial"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=AgentResponse,
            expected_keys=_INITIAL_KEYS,
            prompt_version=version,
            role_tag="agent_a_init",
            fixed_fields={"agent_id": self.agent_id, "prompt_version": version},
        )

    def run_revision(
        self,
        sample: SampleInput,
        image: Any,
        previous_response: AgentResponse | RevisionResponse,
        challenge: ChallengeResponse,
        ledger: EvidenceLedger,
        round_index: int,
    ) -> tuple[RevisionResponse, list[GenerationMetadata]]:
        """Re-evaluate image, challenge, and ledger without forcing an answer change."""
        prev_answer = (
            previous_response.answer
            if isinstance(previous_response, AgentResponse)
            else previous_response.revised_answer
        )
        prev_payload = previous_response.model_dump(exclude={"raw_output"})
        challenge_payload = challenge.model_dump(exclude={"raw_output"})
        ledger_payload = ledger.model_dump()

        prompt = build_revision_prompt(
            agent_id=self.agent_id,
            question_and_choices=sample.format_question_and_choices(),
            own_previous=prev_payload,
            challenge=challenge_payload,
            ledger_summary=ledger_payload,
        )
        version = PROMPT_VERSIONS["revision"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=RevisionResponse,
            expected_keys=_REVISION_KEYS,
            prompt_version=version,
            role_tag=f"agent_a_revise_r{round_index}",
            fixed_fields={
                "agent_id": self.agent_id,
                "round_index": round_index,
                "prompt_version": version,
                "previous_answer": prev_answer,
            },
        )
