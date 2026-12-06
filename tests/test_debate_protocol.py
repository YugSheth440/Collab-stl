"""Tests for multi-agent debate protocol, evidence ledger, and adjudication rules."""

import json

from cstl.config import CSTLConfig, DebateConfig
from cstl.debate.debate_controller import DebateController
from cstl.debate.evidence_ledger import EvidenceLedgerManager
from cstl.model.mock_vlm import MockVLM
from cstl.schemas import AgentResponse, ChoiceOption, SampleInput


def _sample() -> SampleInput:
    return SampleInput(
        question_id="q-debate-1",
        image_path="img/q1.png",
        question_text="What is shown?\n(a) Option A\n(b) Option B\n(c) Option C",
        choices=[
            ChoiceOption(letter="(a)", text="Option A"),
            ChoiceOption(letter="(b)", text="Option B"),
            ChoiceOption(letter="(c)", text="Option C"),
        ],
    )


def test_round0_independence_and_challenge_specificity():
    mock = MockVLM()
    cfg = CSTLConfig(debate=DebateConfig(max_rounds=1))
    controller = DebateController(vlm=mock, config=cfg)

    rationale = controller.run_sample(_sample())

    # Round 0 calls must happen first and neither sees the other's output.
    assert mock.calls[0].role_tag == "agent_a_init"
    assert mock.calls[1].role_tag == "agent_b_init"
    assert "Agent A Initial Response" not in mock.calls[1].prompt
    assert "Agent B" not in mock.calls[0].prompt

    # Round 1 challenge must occur after Round 0 and reference Agent A's specific claim.
    assert mock.calls[2].role_tag == "agent_b_challenge"
    assert rationale.initial_agent_a is not None
    assert rationale.challenges[0].challenges[0].target_claim in rationale.initial_agent_a.inferences


def test_debate_stops_at_configured_round_limit():
    mock = MockVLM()
    cfg = CSTLConfig(debate=DebateConfig(max_rounds=2))
    controller = DebateController(vlm=mock, config=cfg)

    rationale = controller.run_sample(_sample())

    assert rationale.rounds_executed == 2
    assert len(rationale.challenges) == 2
    assert len(rationale.revisions_a) == 2
    assert len(rationale.revisions_b) == 2


def test_agent_can_retain_original_answer_after_challenge():
    retain_json = json.dumps(
        {
            "revised_answer": "(a)",
            "changed_answer": False,
            "what_changed_and_why": "Retained (a) because direct visual evidence outweighs the challenge.",
            "caption": "Clear view supporting (a).",
            "reasoning": "Direct observation still backs (a).",
            "evidence": ["Direct foreground feature."],
            "unresolved_uncertainty": [],
            "confidence": 0.75,
        }
    )
    mock = MockVLM(responses_by_role={"agent_a_revise_r1": [retain_json]})
    controller = DebateController(vlm=mock, config=CSTLConfig())
    rationale = controller.run_sample(_sample())

    assert rationale.revisions_a[0].previous_answer == "(a)"
    assert rationale.revisions_a[0].revised_answer == "(a)"
    assert rationale.revisions_a[0].changed_answer is False


def test_adjudicator_can_return_uncertain_even_when_majority_agrees():
    # Both A and B agree on (a), yet Agent C marks the case uncertain due to missing evidence.
    agree_a = json.dumps(
        {
            "caption": "Blurry scene.",
            "observations": ["Object silhouette is partially occluded."],
            "inferences": ["Might be (a)."],
            "reasoning": "Guessing (a).",
            "answer": "(a)",
            "evidence": ["Object silhouette is partially occluded."],
            "uncertainty": ["Key detail is occluded."],
            "alternative_interpretations": ["Could also be (b)."],
            "confidence": 0.9,
        }
    )
    uncertain_c = json.dumps(
        {
            "status": "uncertain",
            "final_answer": None,
            "final_caption": "Partially occluded object.",
            "final_rationale": "Visible silhouette does not distinguish (a) from (b).",
            "supporting_evidence": ["Object silhouette is partially occluded."],
            "unsupported_claims": ["Might be (a)."],
            "unresolved_ambiguity": ["Occluded region prevents verification."],
            "decision_explanation": "Both agents agreed on (a), but agreement is unsupported by the image.",
            "confidence": 0.35,
        }
    )
    mock = MockVLM(
        responses_by_role={
            "agent_a_init": [agree_a],
            "agent_b_init": [agree_a],
            "agent_a_revise_r1": [
                json.dumps(
                    {
                        "revised_answer": "(a)",
                        "changed_answer": False,
                        "what_changed_and_why": "Kept (a).",
                        "caption": "Blurry scene.",
                        "reasoning": "Still (a).",
                        "evidence": ["Object silhouette is partially occluded."],
                        "unresolved_uncertainty": ["Occluded."],
                        "confidence": 0.9,
                    }
                )
            ],
            "agent_b_revise_r1": [
                json.dumps(
                    {
                        "revised_answer": "(a)",
                        "changed_answer": False,
                        "what_changed_and_why": "Kept (a).",
                        "caption": "Blurry scene.",
                        "reasoning": "Still (a).",
                        "evidence": ["Object silhouette is partially occluded."],
                        "unresolved_uncertainty": ["Occluded."],
                        "confidence": 0.9,
                    }
                )
            ],
            "agent_c_adjudicate": [uncertain_c],
        }
    )
    controller = DebateController(vlm=mock, config=CSTLConfig())
    rationale = controller.run_sample(_sample())

    assert rationale.adjudication is not None
    assert rationale.adjudication.status == "uncertain"
    assert rationale.final_answer is None


def test_unsupported_claims_not_converted_to_visual_facts():
    mgr = EvidenceLedgerManager()
    resp = AgentResponse(
        agent_id="agent_a",
        observations=["A red box sits on a table."],
        inferences=["The box contains fragile glass."],
        evidence=[],  # No cited evidence for inference
        answer="(a)",
    )
    mgr.record_initial(resp)
    snap = mgr.snapshot()

    # Single-agent claim is NOT silently elevated to visual_fact,
    # and inference without evidence is marked unsupported.
    assert len(snap.visual_facts) == 0
    assert any(item.claim == "The box contains fragile glass." for item in snap.unsupported_claims)
    assert any(item.source_agents == ["agent_a"] for item in snap.supported_claims)


def test_followup_round_challenges_latest_revision_not_initial():
    mock = MockVLM()
    cfg = CSTLConfig(debate=DebateConfig(max_rounds=2))
    controller = DebateController(vlm=mock, config=cfg)

    rationale = controller.run_sample(_sample())

    challenge_calls = [c for c in mock.calls if c.role_tag == "agent_b_challenge"]
    assert len(challenge_calls) == 2
    # Round 1 sees initial responses.
    assert "Agent A Initial Response" in challenge_calls[0].prompt
    # Round 2 must see Agent A's round-1 revision, not its initial response again.
    second = challenge_calls[1].prompt
    assert "Agent A Latest Revised Response" in second
    assert "Agent A Initial Response" not in second
    rev_a_r1 = rationale.revisions_a[0]
    assert rev_a_r1.what_changed_and_why in second
    assert rationale.revisions_a[1].previous_answer == rev_a_r1.revised_answer


def test_original_stl_no_retry_by_default_matches_upstream():
    bad = "Sorry, I cannot answer."
    mock = MockVLM(responses_by_role={"stl_positive": bad})
    cfg = CSTLConfig(mode="original_stl")
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert [c.role_tag for c in mock.calls] == ["stl_positive"]
    assert rationale.final_answer is None
    assert rationale.error is not None


def test_original_stl_retry_when_enabled():
    good = "CAPTION: A scene.\n\nREASONING: Cue points to (b).\n\nCONCLUSION: (b)"
    mock = MockVLM(responses_by_role={"stl_positive": "garbage", "stl_positive_retry": good})
    cfg = CSTLConfig(mode="original_stl")
    cfg.generation.stl_retry = True
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert [c.role_tag for c in mock.calls] == ["stl_positive", "stl_positive_retry"]
    assert rationale.final_answer == "(b)"
    assert rationale.error is None


def test_original_stl_keeps_raw_output_for_diagnostics():
    bad = "###CAPTION:[a scene]\n\n###"
    mock = MockVLM(responses_by_role={"stl_positive": bad})
    rationale = DebateController(vlm=mock, config=CSTLConfig(mode="original_stl")).run_sample(_sample())
    assert rationale.raw_outputs == [bad]


def _stl_text(choice: str) -> str:
    return f"CAPTION: A scene.\n\nREASONING: Cue points to {choice}.\n\nCONCLUSION: {choice}"


def test_self_consistency_majority_vote_is_compute_matched():
    from cstl.model.mock_vlm import MockRule

    answers = ["(b)", "garbage", "(a)", "(b)", "(c)", "(b)"]
    rule = MockRule(
        role_substring="stl_sc_",
        response=lambda prompt, image, idx: answers[idx] if answers[idx] == "garbage" else _stl_text(answers[idx]),
    )
    mock = MockVLM(rules=[rule])
    cfg = CSTLConfig(mode="stl_self_consistency")
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert len(mock.calls) == cfg.debate.self_consistency_samples == 6
    assert all(c.role_tag.startswith("stl_sc_") for c in mock.calls)
    assert rationale.final_answer == "(b)"
    assert "(b)" in rationale.final_rationale
    assert len(rationale.raw_outputs) == 6
    assert rationale.error is None


def test_self_consistency_handles_all_parse_failures_without_mutating_config():
    from cstl.model.mock_vlm import MockRule

    mock = MockVLM(rules=[MockRule(role_substring="stl_sc_", response="no sections here")])
    cfg = CSTLConfig(mode="stl_self_consistency")
    cfg.debate.self_consistency_samples = 3
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert len(mock.calls) == 3
    assert rationale.final_answer is None
    assert rationale.error is not None
    # Sampling settings are applied to a copy; the shared greedy config stays untouched.
    assert cfg.generation.do_sample is False


def _agent_json(answer: str, evidence: list[str] | None = None) -> str:
    return json.dumps(
        {
            "caption": "A visible object.",
            "observations": ["An object is visible."],
            "inferences": [f"The object suggests {answer}."],
            "reasoning": f"Visible cues support {answer}.",
            "answer": answer,
            "evidence": ["An object is visible."] if evidence is None else evidence,
            "uncertainty": [],
            "alternative_interpretations": [],
            "confidence": 0.8,
        }
    )


def test_selective_debate_skips_debate_when_round0_agrees():
    mock = MockVLM(responses_by_role={"agent_a_init": _agent_json("(b)"), "agent_b_init": _agent_json("(b)")})
    cfg = CSTLConfig(mode="cstl_selective_debate")
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert [c.role_tag for c in mock.calls] == ["agent_a_init", "agent_b_init"]
    assert rationale.final_answer == "(b)"
    assert rationale.rounds_executed == 0
    assert rationale.adjudication is None
    assert rationale.challenges == []
    assert rationale.mode == "cstl_selective_debate"


def test_selective_debate_runs_full_debate_when_round0_disagrees():
    mock = MockVLM()  # default mock: Agent A answers (a), Agent B answers (b)
    cfg = CSTLConfig(mode="cstl_selective_debate")
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    tags = [c.role_tag for c in mock.calls]
    assert "agent_b_challenge" in tags and "agent_c_adjudicate" in tags
    assert rationale.rounds_executed == 1
    assert rationale.adjudication is not None


def test_selective_debate_does_not_skip_when_both_answers_missing():
    unparsable = "not json at all"
    mock = MockVLM(responses_by_role={"agent_a_init": unparsable, "agent_b_init": unparsable})
    cfg = CSTLConfig(mode="cstl_selective_debate")
    cfg.generation.repair_retries = 0
    rationale = DebateController(vlm=mock, config=cfg).run_sample(_sample())

    assert "agent_c_adjudicate" in [c.role_tag for c in mock.calls]


def test_selective_debate_agreement_filter_rules():
    from cstl.config import AcceptanceConfig
    from cstl.rationale.quality_filter import evaluate_rationale_quality

    def run(evidence):
        mock = MockVLM(responses_by_role={
            "agent_a_init": _agent_json("(b)", evidence), "agent_b_init": _agent_json("(b)")})
        return DebateController(vlm=mock, config=CSTLConfig(mode="cstl_selective_debate")).run_sample(_sample())

    acc = AcceptanceConfig()
    ok = evaluate_rationale_quality(run(None), "(b)", acc)
    assert ok.eligible_positive, ok.reasons
    assert "gold_mismatch" in evaluate_rationale_quality(run(None), "(a)", acc).reasons
    no_ev = evaluate_rationale_quality(run([]), "(b)", acc)
    assert "insufficient_supporting_evidence" in no_ev.reasons


def test_generator_resumes_from_partial_file(tmp_path):
    """An interrupted run keeps finished samples and only runs the rest."""
    from cstl.rationale.collaborative_generator import CollaborativeRationaleGenerator

    samples = [_sample().model_copy(update={"question_id": qid}) for qid in ("q1", "q2", "q3")]
    out = tmp_path / "debate_results.jsonl"
    config = CSTLConfig(mode="original_stl")

    first = CollaborativeRationaleGenerator(vlm=MockVLM(), config=config)
    full = first.generate(samples=samples[:2], output_jsonl=out)
    # Simulate an interruption: the finished samples only exist in the partial file.
    partial = out.with_suffix(".partial.jsonl")
    partial.write_text("\n".join(r.model_dump_json() for r in full) + "\n{broken", encoding="utf-8")
    out.unlink()

    vlm = MockVLM()
    resumed = CollaborativeRationaleGenerator(vlm=vlm, config=config).generate(
        samples=samples, output_jsonl=out
    )
    assert [r.question_id for r in resumed] == ["q1", "q2", "q3"]
    assert len(vlm.calls) == 1  # only q3 was run
    assert not partial.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3
