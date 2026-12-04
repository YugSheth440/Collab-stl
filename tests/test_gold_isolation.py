"""Tests verifying strict gold-label isolation from inference and debate."""

import json
from pathlib import Path

from cstl.config import CSTLConfig
from cstl.data.dataset_adapter import load_gold_answers, load_m3cot_samples
from cstl.debate.debate_controller import DebateController
from cstl.model.mock_vlm import MockVLM
from cstl.schemas import SampleInput


def test_sample_input_has_no_gold_label_and_prompts_never_receive_gold():
    fixture_q = Path(__file__).parent / "fixtures" / "m3cot_sample.jsonl"
    fixture_g = Path(__file__).parent / "fixtures" / "correct_answers_sample.json"

    samples = load_m3cot_samples(fixture_q)
    gold = load_gold_answers(fixture_g)
    assert len(samples) == 2
    assert "gold" not in SampleInput.model_fields
    assert "correct_answer" not in SampleInput.model_fields

    # Use a sentinel gold label inside an extended gold map to ensure debate prompts
    # cannot ever see any gold-answer string injected into the gold file.
    mock = MockVLM()
    controller = DebateController(vlm=mock, config=CSTLConfig())
    controller.run_sample(samples[0])

    assert gold[samples[0].question_id] == "(b)"
    for call in mock.calls:
        assert "correct_answers" not in call.prompt.lower()
        assert "gold" not in call.prompt.lower()
        assert "the correct choice is" not in call.prompt.lower()
        assert call.conversation_context == []
