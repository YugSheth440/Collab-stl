"""Tests for positive/negative filtering and compatibility with original stl/ scripts."""

import json
import subprocess
import sys
from pathlib import Path

from cstl.config import AcceptanceConfig, CSTLConfig
from cstl.data.dataset_adapter import load_gold_answers, load_m3cot_samples
from cstl.data.serializers import atomic_write_json
from cstl.debate.debate_controller import DebateController
from cstl.model.mock_vlm import MockVLM
from cstl.rationale.negative_builder import NegativeRationaleBuilder
from cstl.rationale.positive_builder import PositiveRationaleBuilder
from cstl.schemas import AdjudicationResult, CollaborativeRationale

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_rationale(
    qid: str,
    status: str,
    answer: str | None,
    evidence: list[str] | None = None,
) -> CollaborativeRationale:
    return CollaborativeRationale(
        question_id=qid,
        image_path=f"playground/data/m3cot/images/{qid}.png",
        mode="cstl_debate",
        model_name="mock",
        role_diversity_note="test",
        adjudication=AdjudicationResult(
            status=status,  # type: ignore[arg-type]
            final_answer=answer,
            final_caption="Observed scene.",
            final_rationale="Evidence-backed reasoning.",
            supporting_evidence=evidence if evidence is not None else ["Visible cue."],
            unsupported_claims=[],
        ),
        final_caption="Observed scene.",
        final_rationale="Evidence-backed reasoning.",
        final_answer=answer,
    )


def test_positive_filtering_excludes_uncertain_rejected_and_gold_mismatch():
    samples = load_m3cot_samples(REPO_ROOT / "tests" / "fixtures" / "m3cot_sample.jsonl")
    gold = load_gold_answers(REPO_ROOT / "tests" / "fixtures" / "correct_answers_sample.json")

    builder = PositiveRationaleBuilder(AcceptanceConfig())
    items = [
        (samples[0], _make_rationale(samples[0].question_id, "accepted", "(b)")),
        (samples[1], _make_rationale(samples[1].question_id, "uncertain", "(c)")),
    ]
    sft, extractions, decisions = builder.build(items, gold)
    assert len(sft) == 1
    assert decisions[0].eligible_positive is True
    assert decisions[1].eligible_positive is False
    assert "adjudication_status:uncertain" in decisions[1].reasons

    # Rejected, gold-mismatched, or leaked-unsupported-claim samples are also excluded
    leaked = _make_rationale(samples[0].question_id, "accepted", "(b)")
    assert leaked.adjudication is not None
    leaked.adjudication.unsupported_claims = ["Evidence-backed reasoning."]
    items_bad = [
        (samples[0], _make_rationale(samples[0].question_id, "rejected", "(b)")),
        (samples[1], _make_rationale(samples[1].question_id, "accepted", "(a)")),  # gold is (c)
        (samples[0], leaked),
    ]
    sft2, _, decisions2 = builder.build(items_bad, gold)
    assert len(sft2) == 0
    assert "adjudication_status:rejected" in decisions2[0].reasons
    assert "gold_mismatch" in decisions2[1].reasons
    assert "unsupported_claim_leaked_into_rationale" in decisions2[2].reasons


def test_outputs_compatible_with_existing_stl_scripts(tmp_path: Path):
    fixture_q = REPO_ROOT / "tests" / "fixtures" / "m3cot_sample.jsonl"
    fixture_g = REPO_ROOT / "tests" / "fixtures" / "correct_answers_sample.json"
    samples = load_m3cot_samples(fixture_q)
    gold = load_gold_answers(fixture_g)

    mock = MockVLM()
    cfg = CSTLConfig()
    controller = DebateController(vlm=mock, config=cfg)
    rat0 = controller.run_sample(samples[0])  # MockVLM selects second choice (b) -> matches gold

    pos_builder = PositiveRationaleBuilder(cfg.acceptance)
    pos_sft, pos_ext, decisions = pos_builder.build([(samples[0], rat0)], gold)
    assert len(pos_sft) == 1
    assert pos_sft[0]["type"] == "1"

    neg_builder = NegativeRationaleBuilder(vlm=mock, config=cfg)
    neg_sft, neg_ext, _ = neg_builder.build_dataset([(samples[0], rat0, decisions[0])])
    # 4 choices -> 3 incorrect options
    assert len(neg_sft) == 3
    assert all(rec["type"] == "2" for rec in neg_sft)
    # Training human prompt must NOT leak "The correct choice is ..."
    assert all("The correct choice is" not in rec["conversations"][0]["value"] for rec in neg_sft)

    # Verify existing stl/ scripts can directly consume our exported extractions & SFT files
    pos_ext_path = atomic_write_json(tmp_path / "pos_ext.json", pos_ext)
    neg_ext_path = atomic_write_json(tmp_path / "neg_ext.json", neg_ext)
    pos_out = tmp_path / "stl_pos.json"
    neg_out = tmp_path / "stl_neg.json"
    merged_out = tmp_path / "stl_merged.json"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "stl" / "pos_samples.py"),
            "--questions_file",
            str(fixture_q),
            "--extractions_file",
            str(pos_ext_path),
            "--output_file",
            str(pos_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "stl" / "neg_samples.py"),
            "--extractions_file",
            str(neg_ext_path),
            "--questions_file",
            str(fixture_q),
            "--output_file",
            str(neg_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "stl" / "final_training_set.py"),
            "--input_files",
            str(pos_out),
            str(neg_out),
            "--output_file",
            str(merged_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "stl" / "accuracy.py"),
            "--extracted_file",
            str(pos_ext_path),
            "--correct_answers_file",
            str(fixture_g),
        ],
        check=True,
    )

    merged_data = json.loads(merged_out.read_text(encoding="utf-8"))
    assert len(merged_data) == 4
    assert {item["type"] for item in merged_data} == {"1", "2"}
