"""End-to-end deterministic mocked tests and CLI smoke verification."""

import json
from pathlib import Path

from cstl.cli import main as cli_main
from cstl.config import CSTLConfig
from cstl.data.dataset_adapter import load_m3cot_samples
from cstl.debate.debate_controller import DebateController
from cstl.model.mock_vlm import MockVLM

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deterministic_rerun_with_mock_vlm():
    samples = load_m3cot_samples(REPO_ROOT / "tests" / "fixtures" / "m3cot_sample.jsonl")
    cfg = CSTLConfig()

    run1 = DebateController(vlm=MockVLM(), config=cfg).run_sample(samples[0])
    run2 = DebateController(vlm=MockVLM(), config=cfg).run_sample(samples[0])

    assert run1.model_dump() == run2.model_dump()


def test_cli_end_to_end_smoke(tmp_path: Path):
    fixture_q = str(REPO_ROOT / "tests" / "fixtures" / "m3cot_sample.jsonl")
    fixture_g = str(REPO_ROOT / "tests" / "fixtures" / "correct_answers_sample.json")
    cfg_path = str(REPO_ROOT / "configs" / "cstl.yaml")
    out_dir = tmp_path / "run"

    assert (
        cli_main(
            [
                "debate",
                "--config",
                cfg_path,
                "--input",
                fixture_q,
                "--limit",
                "2",
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    debate_jsonl = out_dir / "debate_results.jsonl"
    meta_json = out_dir / "run_metadata.json"
    assert debate_jsonl.exists()
    assert meta_json.exists()

    assert (
        cli_main(
            [
                "build-dataset",
                "--config",
                cfg_path,
                "--debate-results",
                str(debate_jsonl),
                "--questions",
                fixture_q,
                "--gold-answers",
                fixture_g,
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    assert (out_dir / "training_set.json").exists()

    report_path = out_dir / "eval_report.json"
    assert (
        cli_main(
            [
                "evaluate",
                "--config",
                cfg_path,
                "--predictions",
                str(debate_jsonl),
                "--gold-answers",
                fixture_g,
                "--output",
                str(report_path),
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["accuracy"]["total_with_gold"] == 2
    assert report["cost"]["total_model_calls"] == 12

    # Also verify original_stl and multi_agent_no_debate modes execute cleanly
    for mode in ("original_stl", "multi_agent_no_debate"):
        mode_dir = tmp_path / mode
        assert (
            cli_main(
                [
                    "generate",
                    "--config",
                    cfg_path,
                    "--input",
                    fixture_q,
                    "--limit",
                    "1",
                    "--mode",
                    mode,
                    "--output-dir",
                    str(mode_dir),
                ]
            )
            == 0
        )
        assert (mode_dir / "debate_results.jsonl").exists()
