"""Deterministic mock VLM backend for Phase B prototyping and unit tests."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from cstl.config import GenerationConfig
from cstl.model.vlm_interface import ModelCallResult, VLMInterface
from cstl.schemas import GenerationMetadata


@dataclass
class MockRule:
    """Pattern-matched scripted response or callback for deterministic testing."""

    role_substring: str
    response: str | Callable[[str, Any, int], str]


@dataclass
class RecordedCall:
    """Captured invocation details used in isolation and independence tests."""

    call_index: int
    role_tag: str
    prompt_version: str
    image: Any
    prompt: str
    conversation_context: list[dict[str, str]]


class MockVLM(VLMInterface):
    """Deterministic in-memory VLM supporting scripted outputs and default debates."""

    def __init__(
        self,
        rules: list[MockRule] | None = None,
        responses_by_role: dict[str, list[str] | str] | None = None,
        model_id: str = "mock-vlm-v1",
    ) -> None:
        self._model_id = model_id
        self._rules = rules or []
        self._responses_by_role: dict[str, list[str]] = {}
        if responses_by_role:
            for key, val in responses_by_role.items():
                self._responses_by_role[key] = [val] if isinstance(val, str) else list(val)
        self._role_cursors: dict[str, int] = {}
        self.calls: list[RecordedCall] = []

    @property
    def model_name(self) -> str:
        return self._model_id

    def generate(
        self,
        image: Any,
        prompt: str,
        generation_config: GenerationConfig,
        conversation_context: Sequence[dict[str, str]] | None = None,
        prompt_version: str = "",
        role_tag: str = "",
    ) -> ModelCallResult:
        call_index = len(self.calls)
        ctx = list(conversation_context or [])
        self.calls.append(
            RecordedCall(
                call_index=call_index,
                role_tag=role_tag,
                prompt_version=prompt_version,
                image=image,
                prompt=prompt,
                conversation_context=ctx,
            )
        )

        text = self._resolve_response(
            role_tag=role_tag,
            prompt=prompt,
            image=image,
            call_index=call_index,
        )

        in_tokens = max(1, len(prompt.split()))
        out_tokens = max(1, len(text.split()))
        return ModelCallResult(
            text=text,
            metadata=GenerationMetadata(
                backend="mock",
                model_name=self._model_id,
                prompt_version=prompt_version,
                latency_ms=1.0,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                peak_vram_mb=0.0,
            ),
        )

    def _resolve_response(
        self,
        role_tag: str,
        prompt: str,
        image: Any,
        call_index: int,
    ) -> str:
        if role_tag in self._responses_by_role and self._responses_by_role[role_tag]:
            idx = self._role_cursors.get(role_tag, 0)
            seq = self._responses_by_role[role_tag]
            self._role_cursors[role_tag] = idx + 1
            return seq[min(idx, len(seq) - 1)]

        for rule in self._rules:
            if rule.role_substring in role_tag or rule.role_substring in prompt:
                if callable(rule.response):
                    return rule.response(prompt, image, call_index)
                return rule.response

        return self._default_response(role_tag=role_tag, prompt=prompt)

    def _default_response(self, role_tag: str, prompt: str) -> str:
        first_choice = "(a)"
        second_choice = "(b)"
        question_section = prompt.split("Question:")[-1] if "Question:" in prompt else prompt
        choices = re.findall(r"^\(([a-z])\)\s+[^\n]+", question_section, re.MULTILINE)
        if choices:
            first_choice = f"({choices[0]})"
            second_choice = f"({choices[1]})" if len(choices) > 1 else first_choice

        if role_tag == "stl_positive" or role_tag.startswith("stl_sc_"):
            return (
                "CAPTION: The image shows clear visual cues relevant to the question.\n\n"
                f"REASONING: Combining the observed object state with the question points to {first_choice}.\n\n"
                f"CONCLUSION: {first_choice}"
            )

        if role_tag == "stl_negative":
            wrong_match = re.search(r"Explain why this answer is wrong:\s*(\([a-z]\))", prompt)
            wrong = wrong_match.group(1) if wrong_match else second_choice
            return (
                "CAPTION: Observable image details are inconsistent with that option.\n\n"
                f"EXPLANATION: Option {wrong} contradicts the visual evidence in the scene."
            )

        if role_tag == "agent_a_init":
            return json.dumps(
                {
                    "caption": "Visible primary subject and contextual cues directly relevant to the question.",
                    "observations": ["Primary object and surroundings are visible in the frame."],
                    "inferences": [f"Visual cues initially align with {first_choice}."],
                    "reasoning": f"Observed scene features suggest {first_choice}.",
                    "answer": first_choice,
                    "evidence": ["Primary object and surroundings are visible in the frame."],
                    "uncertainty": ["Fine background details may allow another interpretation."],
                    "alternative_interpretations": [f"Option {second_choice} could apply under an alternate reading."],
                    "confidence": 0.68,
                }
            )

        if role_tag == "agent_b_init":
            return json.dumps(
                {
                    "caption": "Independent inspection highlights contextual clues favoring a second option.",
                    "observations": ["Contextual state in the scene provides a distinct visual cue."],
                    "inferences": [f"Contextual cue supports {second_choice} over {first_choice}."],
                    "reasoning": f"Independent reading points toward {second_choice}.",
                    "answer": second_choice,
                    "evidence": ["Contextual state in the scene provides a distinct visual cue."],
                    "uncertainty": ["Foreground detail needs careful verification."],
                    "alternative_interpretations": [f"Option {first_choice} remains plausible if foreground dominates."],
                    "confidence": 0.66,
                }
            )

        if role_tag == "agent_b_challenge":
            return json.dumps(
                {
                    "challenges": [
                        {
                            "target_claim": f"Visual cues initially align with {first_choice}.",
                            "challenge_type": "missing_evidence",
                            "explanation": "Agent A's inference relies on an unverified assumption rather than the stronger contextual cue.",
                            "grounding_evidence": ["Contextual state in the scene provides a distinct visual cue."],
                        }
                    ],
                    "alternative_hypotheses": [f"Contextual state supports {second_choice}."],
                    "unresolved_questions": ["Whether foreground wear indicates duration or recent disturbance."],
                    "agrees_with_target": False,
                    "summary": f"Challenged {first_choice} for missing visual support; proposed {second_choice}.",
                    "confidence": 0.72,
                }
            )

        if role_tag.startswith("agent_a_revise"):
            return json.dumps(
                {
                    "revised_answer": second_choice,
                    "changed_answer": True,
                    "what_changed_and_why": f"Revised from {first_choice} to {second_choice} because the contextual cue is directly observable.",
                    "caption": "Visible scene details and contextual cue both support the revised option.",
                    "reasoning": f"After addressing the challenge, {second_choice} has stronger direct visual support.",
                    "evidence": [
                        "Primary object and surroundings are visible in the frame.",
                        "Contextual state in the scene provides a distinct visual cue.",
                    ],
                    "unresolved_uncertainty": ["Minor lighting ambiguity remains."],
                    "confidence": 0.78,
                }
            )

        if role_tag.startswith("agent_b_revise"):
            return json.dumps(
                {
                    "revised_answer": second_choice,
                    "changed_answer": False,
                    "what_changed_and_why": f"Retained {second_choice} because the contextual cue remains the strongest observable evidence.",
                    "caption": "Contextual cue and primary scene features remain consistent.",
                    "reasoning": f"Evidence continues to favor {second_choice}.",
                    "evidence": ["Contextual state in the scene provides a distinct visual cue."],
                    "unresolved_uncertainty": ["Minor lighting ambiguity remains."],
                    "confidence": 0.76,
                }
            )

        if role_tag == "agent_c_adjudicate":
            return json.dumps(
                {
                    "status": "accepted",
                    "final_answer": second_choice,
                    "final_caption": "Directly visible object and contextual state in the scene.",
                    "final_rationale": f"Both direct observations and resolved debate support {second_choice} without unsupported leaps.",
                    "supporting_evidence": [
                        "Primary object and surroundings are visible in the frame.",
                        "Contextual state in the scene provides a distinct visual cue.",
                    ],
                    "unsupported_claims": [f"Visual cues initially align with {first_choice}."],
                    "unresolved_ambiguity": [],
                    "decision_explanation": f"Evidence supports {second_choice} after Agent A revised its unsupported initial claim.",
                    "confidence": 0.81,
                }
            )

        return "{}"
