"""Agent B: Independent visual reasoner and evidence-based challenger."""

from __future__ import annotations

from typing import Any

from cstl.agents.base_agent import BaseAgent
from cstl.config import GenerationConfig
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import (
    PROMPT_VERSIONS,
    build_agent_b_initial_prompt,
    build_challenger_prompt,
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

_CHALLENGE_KEYS = [
    "challenges",
    "alternative_hypotheses",
    "unresolved_questions",
    "agrees_with_target",
    "summary",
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


class ChallengerAgent(BaseAgent):
    """Agent B: independent Round 0 reasoner, Round 1 challenger, Round 2 reviser."""

    def __init__(
        self,
        vlm: VLMInterface,
        generation_config: GenerationConfig,
        agent_id: str = "agent_b",
    ) -> None:
        super().__init__(agent_id=agent_id, vlm=vlm, generation_config=generation_config)

    def run_initial(
        self,
        sample: SampleInput,
        image: Any,
    ) -> tuple[AgentResponse, list[GenerationMetadata]]:
        """Produce an independent first-pass response before seeing Agent A."""
        prompt = build_agent_b_initial_prompt(sample.format_question_and_choices())
        version = PROMPT_VERSIONS["agent_b_initial"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=AgentResponse,
            expected_keys=_INITIAL_KEYS,
            prompt_version=version,
            role_tag="agent_b_init",
            fixed_fields={"agent_id": self.agent_id, "prompt_version": version},
        )

    def run_challenge(
        self,
        sample: SampleInput,
        image: Any,
        target_response: AgentResponse | RevisionResponse,
        own_initial: AgentResponse | RevisionResponse,
        round_index: int = 1,
    ) -> tuple[ChallengeResponse, list[GenerationMetadata]]:
        """Challenge Agent A's latest claims using image-grounded reasoning.

        Round 1 targets Agent A's initial response; later rounds target its latest revision.
        """
        prompt = build_challenger_prompt(
            question_and_choices=sample.format_question_and_choices(),
            agent_a_response=target_response.model_dump(exclude={"raw_output"}),
            agent_b_initial=own_initial.model_dump(exclude={"raw_output"}),
            is_followup_round=round_index > 1,
        )
        version = PROMPT_VERSIONS["agent_b_challenge"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=ChallengeResponse,
            expected_keys=_CHALLENGE_KEYS,
            prompt_version=version,
            role_tag="agent_b_challenge",
            fixed_fields={
                "agent_id": self.agent_id,
                "target_agent_id": target_response.agent_id,
                "prompt_version": version,
            },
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
        """Re-evaluate own response after exchange with Agent A."""
        prev_answer = (
            previous_response.answer
            if isinstance(previous_response, AgentResponse)
            else previous_response.revised_answer
        )
        prompt = build_revision_prompt(
            agent_id=self.agent_id,
            question_and_choices=sample.format_question_and_choices(),
            own_previous=previous_response.model_dump(exclude={"raw_output"}),
            challenge=challenge.model_dump(exclude={"raw_output"}),
            ledger_summary=ledger.model_dump(),
        )
        version = PROMPT_VERSIONS["revision"]
        return self._invoke_structured(
            image=image,
            prompt=prompt,
            schema_cls=RevisionResponse,
            expected_keys=_REVISION_KEYS,
            prompt_version=version,
            role_tag=f"agent_b_revise_r{round_index}",
            fixed_fields={
                "agent_id": self.agent_id,
                "round_index": round_index,
                "prompt_version": version,
                "previous_answer": prev_answer,
            },
        )
