"""Version-controlled prompt templates preserving original STL semantics."""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSIONS: dict[str, str] = {
    "stl_positive": "stl_pos_v1",
    "stl_negative": "stl_neg_v1",
    "stl_negative_train": "stl_neg_train_v1",
    "agent_a_initial": "cstl_agent_a_v1",
    "agent_b_initial": "cstl_agent_b_init_v1",
    "agent_b_challenge": "cstl_challenger_v1",
    "revision": "cstl_revision_v1",
    "adjudicator": "cstl_adjudicator_v1",
    "json_repair": "cstl_json_repair_v1",
}

# Verbatim from stl/pos_prompts.py and stl/pos_samples.py
STL_POSITIVE_TEMPLATE = (
    "You are an image based question-answering expert. "
    "Given an image along with a multiple choice question, your task is to select the correct choice based on the image. "
    "Your response should strictly follow the format with three specific sections: CAPTION, REASONING and CONCLUSION. Response:\n"
    "###CAPTION:[Provide a detailed description of the image, particularly emphasizing the aspects related to the question.]\n\n"
    "###REASONING:[Provide a detailed thought process to answer the question.]\n\n"
    "###CONCLUSION:[Provide the correct choice based on the reasoning.]\n\n\n"
    "Question: {question_and_choices}\n"
    "Response:\n"
)

# Verbatim from stl/neg_prompts.py (used during negative rationale generation)
STL_NEGATIVE_PROMPT_TEMPLATE = (
    "You are an image based question-answering expert. "
    "Given an image along with a multiple choice question and an answer, your task is to explain why the answer is wrong. "
    "Your response should strictly follow the format with two specific sections: CAPTION and EXPLANATION. Response:\n"
    "###CAPTION:[Provide a detailed description of the image, particularly emphasizing the aspects related to the question.]\n\n"
    "###EXPLANATION:[Provide a detailed explanation for why the answer is wrong.]\n\n\n"
    "Question: {question}\n"
    "The correct choice is {correct_choice}.\n"
    "Explain why this answer is wrong: {incorrect_choice}\n"
    "Response:\n"
)

# Verbatim from stl/neg_samples.py (used in LLaVA SFT training targets)
STL_NEGATIVE_TRAIN_TEMPLATE = (
    "<image>\nYou are an image based question-answering expert. "
    "Given an image along with a multiple choice question and an answer, your task is to explain why the answer is wrong. "
    "Your response should strictly follow the format with two specific sections: CAPTION and EXPLANATION. Response:\n"
    "###CAPTION:[Provide a detailed description of the image, particularly emphasizing the aspects related to the question.]\n\n"
    "###EXPLANATION:[Provide a detailed explanation for why the answer is wrong.]\n\n\n"
    "Question: {question_text}\n"
    "Explain why this answer is wrong: {incorrect_choice}\n"
    "Response:\n"
)

_GROUNDING_GUARDRAILS = (
    "Strict grounding rules:\n"
    "- Report only details directly observable in the image. Never invent unseen objects, text, or events.\n"
    "- Explicitly separate direct visual observations from inferences.\n"
    "- Provide concise, evidence-based explanations (do not output hidden chain-of-thought).\n"
    "- Respond ONLY with a valid JSON object matching the exact schema below.\n"
)


def build_stl_positive_prompt(question_and_choices: str) -> str:
    """Build original STL positive rationale prompt."""
    return STL_POSITIVE_TEMPLATE.format(question_and_choices=question_and_choices.strip())


def build_stl_negative_prompt(
    question: str,
    correct_choice: str,
    incorrect_choice: str,
    debate_context: str | None = None,
) -> str:
    """Build original STL negative prompt, optionally enriched with verified debate facts."""
    base = STL_NEGATIVE_PROMPT_TEMPLATE.format(
        question=question.strip(),
        correct_choice=correct_choice,
        incorrect_choice=incorrect_choice,
    )
    if debate_context:
        insertion = (
            "Verified visual evidence from collaborative inspection (do not add unsupported claims):\n"
            f"{debate_context.strip()}\n\n"
            "Response:\n"
        )
        return base.rsplit("Response:\n", 1)[0] + insertion
    return base


def build_stl_negative_training_prompt(question_text: str, incorrect_choice: str) -> str:
    """Build exact STL negative SFT training human prompt (without gold answer hint)."""
    return STL_NEGATIVE_TRAIN_TEMPLATE.format(
        question_text=question_text.strip(),
        incorrect_choice=incorrect_choice,
    )


def build_agent_a_prompt(question_and_choices: str) -> str:
    """Build Round 0 independent primary reasoning prompt for Agent A."""
    return (
        "Role: Agent A (Primary Visual Reasoner).\n"
        "Inspect the image independently and answer the multiple-choice question.\n\n"
        f"{_GROUNDING_GUARDRAILS}\n"
        "Required JSON keys:\n"
        "{\n"
        '  "caption": "concise description of relevant directly observable image details",\n'
        '  "observations": ["directly visible fact 1", "..."],\n'
        '  "inferences": ["reasoning step linking observation to question"],\n'
        '  "reasoning": "concise evidence-based justification",\n'
        '  "answer": "(a)",\n'
        '  "evidence": ["specific visual evidence supporting answer"],\n'
        '  "uncertainty": ["missing or ambiguous visual detail"],\n'
        '  "alternative_interpretations": ["plausible competing reading of image/options"],\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        f"Question:\n{question_and_choices.strip()}\n"
    )


def build_agent_b_initial_prompt(question_and_choices: str) -> str:
    """Build Round 0 independent reasoning prompt for Agent B (before seeing Agent A)."""
    return (
        "Role: Agent B (Independent Visual Reasoner).\n"
        "Independently inspect the image and evaluate every candidate answer before seeing any other agent's output.\n\n"
        f"{_GROUNDING_GUARDRAILS}\n"
        "Required JSON keys:\n"
        "{\n"
        '  "caption": "concise description of relevant directly observable image details",\n'
        '  "observations": ["directly visible fact 1", "..."],\n'
        '  "inferences": ["reasoning step linking observation to question"],\n'
        '  "reasoning": "concise evidence-based justification",\n'
        '  "answer": "(a)",\n'
        '  "evidence": ["specific visual evidence supporting answer"],\n'
        '  "uncertainty": ["missing or ambiguous visual detail"],\n'
        '  "alternative_interpretations": ["plausible competing reading of image/options"],\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        f"Question:\n{question_and_choices.strip()}\n"
    )


def build_challenger_prompt(
    question_and_choices: str,
    agent_a_response: dict[str, Any],
    agent_b_initial: dict[str, Any],
    is_followup_round: bool = False,
) -> str:
    """Build evidence-based challenge prompt for Agent B.

    Round 1 shows both agents' initial responses; follow-up rounds show their latest revisions.
    """
    own_label = "Your Latest Revised Response" if is_followup_round else "Your Independent Initial Response"
    target_label = "Agent A Latest Revised Response" if is_followup_round else "Agent A Initial Response"
    return (
        "Role: Agent B (Evidence-Based Challenger).\n"
        "Review the original image, your own independent first-pass response, and Agent A's response.\n"
        "Identify exact claims in Agent A's response that are unsupported, missing visual evidence, "
        "contradicted by the image, or open to plausible alternative interpretations.\n"
        "Do NOT disagree merely for the sake of disagreement; if Agent A's claims are well-supported, say so.\n"
        "Distinguish direct contradiction from missing visual evidence.\n\n"
        f"{_GROUNDING_GUARDRAILS}\n"
        "Required JSON keys:\n"
        "{\n"
        '  "challenges": [\n'
        "    {\n"
        '      "target_claim": "exact claim from Agent A",\n'
        '      "challenge_type": "contradiction | missing_evidence | unsupported_inference | alternative_interpretation",\n'
        '      "explanation": "why this claim is weak or contradicted",\n'
        '      "grounding_evidence": ["visible image detail"]\n'
        "    }\n"
        "  ],\n"
        '  "alternative_hypotheses": ["plausible alternative hypothesis"],\n'
        '  "unresolved_questions": ["what the image alone cannot settle"],\n'
        '  "agrees_with_target": false,\n'
        '  "summary": "concise critique summary",\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        f"Question:\n{question_and_choices.strip()}\n\n"
        f"{own_label}:\n{json.dumps(agent_b_initial, ensure_ascii=False, indent=2)}\n\n"
        f"{target_label}:\n{json.dumps(agent_a_response, ensure_ascii=False, indent=2)}\n"
    )


def build_revision_prompt(
    agent_id: str,
    question_and_choices: str,
    own_previous: dict[str, Any],
    challenge: dict[str, Any],
    ledger_summary: dict[str, Any],
) -> str:
    """Build Round 2 revision prompt for Agent A or Agent B."""
    return (
        f"Role: {agent_id} (Evidence-Based Revision).\n"
        "Re-examine the original image, the challenge, and the shared evidence ledger.\n"
        "Revise your answer ONLY if the visual evidence or critique warrants it. "
        "Do NOT force a change if your original answer remains better supported.\n\n"
        f"{_GROUNDING_GUARDRAILS}\n"
        "Required JSON keys:\n"
        "{\n"
        '  "revised_answer": "(a)",\n'
        '  "changed_answer": false,\n'
        '  "what_changed_and_why": "explicit statement of what changed or why you kept your answer",\n'
        '  "caption": "updated concise visual description",\n'
        '  "reasoning": "concise updated evidence-based reasoning",\n'
        '  "evidence": ["supporting visual evidence"],\n'
        '  "unresolved_uncertainty": ["remaining ambiguity"],\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        f"Question:\n{question_and_choices.strip()}\n\n"
        f"Your Previous Response:\n{json.dumps(own_previous, ensure_ascii=False, indent=2)}\n\n"
        f"Challenge:\n{json.dumps(challenge, ensure_ascii=False, indent=2)}\n\n"
        f"Evidence Ledger Snapshot:\n{json.dumps(ledger_summary, ensure_ascii=False, indent=2)}\n"
    )


def build_adjudicator_prompt(
    question_and_choices: str,
    debate_bundle: dict[str, Any],
) -> str:
    """Build Agent C adjudication prompt."""
    return (
        "Role: Agent C (Evidence Adjudicator).\n"
        "Evaluate the original image, question, candidate choices, both initial responses, "
        "the challenge, revisions, and the evidence ledger.\n"
        "Rules:\n"
        "- Evaluate visual evidence support, NOT majority vote or popularity.\n"
        "- Do NOT assume agreement means correctness, and do NOT invent unseen evidence.\n"
        '- Return status "accepted" only if one answer is clearly grounded in observable evidence; '
        '"rejected" if reasoning is unsupported/contradicted; "uncertain" if the image leaves genuine ambiguity.\n\n'
        f"{_GROUNDING_GUARDRAILS}\n"
        "Required JSON keys:\n"
        "{\n"
        '  "status": "accepted | rejected | uncertain",\n'
        '  "final_answer": "(a) or null if uncertain/rejected",\n'
        '  "final_caption": "concise image-grounded caption",\n'
        '  "final_rationale": "concise evidence-backed rationale",\n'
        '  "supporting_evidence": ["verified visual evidence"],\n'
        '  "unsupported_claims": ["claims lacking image support"],\n'
        '  "unresolved_ambiguity": ["remaining ambiguity"],\n'
        '  "decision_explanation": "why this status was chosen",\n'
        '  "confidence": 0.0\n'
        "}\n\n"
        f"Question:\n{question_and_choices.strip()}\n\n"
        f"Debate Record:\n{json.dumps(debate_bundle, ensure_ascii=False, indent=2)}\n"
    )


def build_json_repair_prompt(raw_output: str, expected_keys: list[str]) -> str:
    """Build single controlled JSON repair re-prompt."""
    keys_str = ", ".join(expected_keys)
    return (
        "Your previous output could not be parsed as valid JSON.\n"
        f"Return ONLY a valid JSON object containing these keys: {keys_str}.\n"
        "Do not add new visual claims that were not in your previous response.\n\n"
        f"Previous output:\n{raw_output}\n"
    )
