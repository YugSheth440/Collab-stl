"""Tests for Pydantic schemas, JSON parsing, repair, and fail-safe behavior."""

import json

from cstl.config import GenerationConfig
from cstl.agents.reasoning_agent import ReasoningAgent
from cstl.model.mock_vlm import MockVLM
from cstl.schemas import SampleInput, ChoiceOption
from cstl.debate.debate_controller import parse_original_stl_response


def test_parse_original_stl_response():
    raw_text = """
    ###CAPTION: A mobile phone with a visible camera lens.
    ###REASONING: The camera lens indicates that the phone can take pictures.
    ###CONCLUSION: (a)
    """

    prompt = """
    Question: What can the phone be used for?
    (a) Taking pictures
    (b) Playing music
    (c) Making coffee
    """

    caption, rationale, choice = parse_original_stl_response(
        raw_text, prompt
    )

    assert caption != ""
    assert rationale != ""
    assert choice == "(a)"

def _sample() -> SampleInput:
    return SampleInput(
        question_id="q1",
        image_path="img/q1.png",
        question_text="What is shown?\n(a) Dog\n(b) Cat",
        choices=[ChoiceOption(letter="(a)", text="Dog"), ChoiceOption(letter="(b)", text="Cat")],
    )


def test_malformed_json_triggers_single_repair_and_succeeds():
    repaired_json = json.dumps(
        {
            "caption": "A small cat sitting on a mat.",
            "observations": ["Pointed ears and whiskers visible."],
            "inferences": ["Animal is a cat."],
            "reasoning": "Observed features match a cat.",
            "answer": "(b)",
            "evidence": ["Pointed ears and whiskers visible."],
            "uncertainty": [],
            "alternative_interpretations": [],
            "confidence": 0.9,
        }
    )
    mock = MockVLM(
        responses_by_role={
            "agent_a_init": ["NOT VALID JSON AT ALL"],
            "agent_a_init_repair": [repaired_json],
        }
    )
    agent = ReasoningAgent(vlm=mock, generation_config=GenerationConfig(repair_retries=1))
    resp, meta = agent.run_initial(_sample(), "img/q1.png")

    assert resp.parse_status == "repaired"
    assert resp.answer == "(b)"
    assert len(meta) == 2
    assert len(mock.calls) == 2
    assert mock.calls[1].role_tag == "agent_a_init_repair"


def test_malformed_json_fails_safely_without_fabricating_fields():
    mock = MockVLM(
        responses_by_role={
            "agent_a_init": ["broken { json"],
            "agent_a_init_repair": ["still broken { json"],
        }
    )
    agent = ReasoningAgent(vlm=mock, generation_config=GenerationConfig(repair_retries=1))
    resp, _ = agent.run_initial(_sample(), "img/q1.png")

    assert resp.parse_status == "failed"
    assert resp.answer is None
    assert resp.caption == ""
    assert resp.reasoning == ""
    assert resp.error is not None
    assert "INITIAL:" in resp.raw_output
    assert "REPAIR:" in resp.raw_output
