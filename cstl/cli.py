"""Command-line interface for Collaborative See-Think-Learn (C-STL)."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

from cstl.config import CSTLConfig, load_config
from cstl.data.dataset_adapter import load_gold_answers, load_m3cot_samples
from cstl.data.serializers import atomic_write_json, atomic_write_jsonl
from cstl.evaluation.accuracy import compute_accuracy
from cstl.evaluation.cost_metrics import compute_cost_metrics
from cstl.evaluation.debate_metrics import compute_debate_metrics
from cstl.evaluation.rationale_metrics import compute_rationale_metrics
from cstl.model.vlm_interface import create_vlm
from cstl.rationale.collaborative_generator import CollaborativeRationaleGenerator
from cstl.rationale.negative_builder import NegativeRationaleBuilder
from cstl.rationale.positive_builder import PositiveRationaleBuilder
from cstl.schemas import CollaborativeRationale, SampleInput


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _load_rationales_jsonl(path: str | Path) -> list[CollaborativeRationale]:
    records: list[CollaborativeRationale] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(CollaborativeRationale.model_validate_json(stripped))
    return records


def _cmd_run_inference(args: argparse.Namespace, force_mode: str | None = None) -> int:
    overrides: dict[str, Any] = {}
    if force_mode is not None:
        overrides["mode"] = force_mode
    elif getattr(args, "mode", None):
        overrides["mode"] = args.mode
    if getattr(args, "output_dir", None):
        overrides.setdefault("output", {})["output_dir"] = args.output_dir
    if getattr(args, "backend", None):
        overrides.setdefault("model", {})["backend"] = args.backend

    config = load_config(args.config, overrides=overrides)
    _setup_logging(config.output.logging_level)
    random.seed(config.output.seed)

    input_path = args.input or config.data.questions_file
    limit = args.limit if args.limit is not None else config.data.limit
    samples = load_m3cot_samples(
        questions_file=input_path,
        image_root=config.data.image_root,
        limit=limit,
    )

    out_dir = Path(config.output.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "debate_results.jsonl"
    meta_json = out_dir / "run_metadata.json"

    vlm = create_vlm(config.model)
    try:
        generator = CollaborativeRationaleGenerator(vlm=vlm, config=config)
        results = generator.generate(
            samples=samples,
            output_jsonl=out_jsonl,
            metadata_json=meta_json,
        )
    finally:
        vlm.close()

    logging.getLogger("cstl.cli").info(
        "Processed %d samples (mode=%s) -> %s",
        len(results),
        config.mode,
        out_jsonl,
    )
    return 0


def _cmd_build_dataset(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _setup_logging(config.output.logging_level)
    random.seed(config.output.seed)

    rationales = _load_rationales_jsonl(args.debate_results)
    questions_path = args.questions or config.data.questions_file
    gold_path = args.gold_answers or config.data.correct_answers_file

    all_samples = load_m3cot_samples(questions_path, image_root=config.data.image_root)
    sample_map: dict[str, SampleInput] = {s.question_id: s for s in all_samples}
    gold_answers = load_gold_answers(gold_path)

    paired: list[tuple[SampleInput, CollaborativeRationale]] = []
    for rat in rationales:
        sample = sample_map.get(rat.question_id)
        if sample is not None:
            paired.append((sample, rat))

    pos_builder = PositiveRationaleBuilder(config.acceptance)
    pos_sft, pos_ext, decisions = pos_builder.build(paired, gold_answers)

    vlm = create_vlm(config.model)
    try:
        neg_builder = NegativeRationaleBuilder(vlm=vlm, config=config)
        neg_items = [
            (sample, rat, dec)
            for (sample, rat), dec in zip(paired, decisions)
            if dec.eligible_positive
        ]
        neg_sft, neg_ext, neg_records = neg_builder.build_dataset(neg_items)
    finally:
        vlm.close()

    merged = list(pos_sft) + list(neg_sft)
    random.shuffle(merged)

    out_dir = Path(args.output_dir or config.output.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "pos_extractions.json", pos_ext)
    atomic_write_json(out_dir / "pos_samples_train.json", pos_sft)
    atomic_write_json(out_dir / "neg_extractions.json", neg_ext)
    atomic_write_json(out_dir / "neg_train_samples.json", neg_sft)
    atomic_write_json(out_dir / "training_set.json", merged)
    atomic_write_jsonl(out_dir / "filter_decisions.jsonl", decisions)
    atomic_write_jsonl(out_dir / "negative_records.jsonl", neg_records)

    logging.getLogger("cstl.cli").info(
        "Built dataset: %d positive, %d negative, %d merged -> %s",
        len(pos_sft),
        len(neg_sft),
        len(merged),
        out_dir / "training_set.json",
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _setup_logging(config.output.logging_level)

    rationales = _load_rationales_jsonl(args.predictions)
    gold_path = args.gold_answers or config.data.correct_answers_file
    gold_answers = load_gold_answers(gold_path)

    acc = compute_accuracy(rationales, gold_answers)
    debate = compute_debate_metrics(rationales, gold_answers)
    rat_metrics = compute_rationale_metrics(rationales)
    cost = compute_cost_metrics(rationales)

    run_modes = sorted({r.mode for r in rationales})
    report = {
        # Mode is taken from the prediction records themselves, not the config file.
        "mode": run_modes[0] if len(run_modes) == 1 else run_modes,
        "model": config.model.model_name_or_path,
        "accuracy": acc,
        "debate": debate,
        "rationale": rat_metrics,
        "cost": cost,
    }
    out_path = Path(args.output or (Path(config.output.output_dir) / "eval_report.json"))
    atomic_write_json(out_path, report)
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cstl.cli",
        description="Collaborative See-Think-Learn (C-STL) CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("debate", "generate"):
        p = sub.add_parser(cmd_name, help=f"Run {cmd_name} pipeline on a sample file")
        p.add_argument("--config", default="configs/cstl.yaml", help="Path to YAML config")
        p.add_argument("--input", default=None, help="Path to M3CoT questions JSONL")
        p.add_argument("--limit", type=int, default=None, help="Max samples to process")
        p.add_argument("--output-dir", default=None, help="Override output directory")
        p.add_argument("--backend", default=None, choices=["mock", "qwen25_vl"])
        if cmd_name == "generate":
            p.add_argument(
                "--mode",
                default=None,
                choices=[
                    "original_stl",
                    "multi_agent_no_debate",
                    "cstl_debate",
                    "cstl_no_adjudicator",
                    "cstl_majority_vote",
                    "stl_self_consistency",
                    "cstl_selective_debate",
                ],
            )

    p_build = sub.add_parser("build-dataset", help="Build STL positive/negative training JSON")
    p_build.add_argument("--config", default="configs/cstl.yaml", help="Path to YAML config")
    p_build.add_argument("--debate-results", required=True, help="Path to debate_results.jsonl")
    p_build.add_argument("--questions", default=None, help="Override questions JSONL")
    p_build.add_argument("--gold-answers", default=None, help="Override gold answers JSON")
    p_build.add_argument("--output-dir", default=None, help="Override output directory")

    p_eval = sub.add_parser("evaluate", help="Compute accuracy, debate, and cost metrics")
    p_eval.add_argument("--config", default="configs/cstl.yaml", help="Path to YAML config")
    p_eval.add_argument("--predictions", required=True, help="Path to debate_results.jsonl")
    p_eval.add_argument("--gold-answers", default=None, help="Override gold answers JSON")
    p_eval.add_argument("--output", default=None, help="Output JSON report path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "debate":
        return _cmd_run_inference(args, force_mode="cstl_debate")
    if args.command == "generate":
        return _cmd_run_inference(args, force_mode=None)
    if args.command == "build-dataset":
        return _cmd_build_dataset(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
