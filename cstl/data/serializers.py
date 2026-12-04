"""Atomic writers, run metadata, and STL-compatible training-set serializers."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

import cstl
from cstl.config import CSTLConfig
from cstl.prompts.registry import (
    PROMPT_VERSIONS,
    build_stl_negative_training_prompt,
    build_stl_positive_prompt,
)
from cstl.schemas import CollaborativeRationale, NegativeRationaleRecord, SampleInput


def atomic_write_text(path: str | Path, content: str) -> Path:
    """Write text atomically using a temporary file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON to disk."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)
    return atomic_write_text(path, serialized + "\n")


def atomic_write_jsonl(path: str | Path, records: Iterable[Any]) -> Path:
    """Atomically write JSONL records (supports Pydantic models or dicts)."""
    lines: list[str] = []
    for rec in records:
        if isinstance(rec, BaseModel):
            lines.append(rec.model_dump_json())
        else:
            lines.append(json.dumps(rec, ensure_ascii=False))
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def _get_git_commit(repo_dir: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def _get_gpu_info() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "gpu_name": torch.cuda.get_device_name(0),
                "peak_memory_mb": round(
                    torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
                ),
            }
    except Exception:
        pass
    return {"gpu_name": None, "peak_memory_mb": None}


def build_run_metadata(
    config: CSTLConfig,
    sample_ids: list[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create reproducibility metadata without secrets or credentials."""
    import pydantic
    import yaml

    gpu_info = _get_gpu_info()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "config_snapshot": config.model_dump(),
        "model_id": config.model.model_name_or_path,
        "model_revision": config.model.revision,
        "model_backend": config.model.backend,
        "role_diversity_note": config.model.role_diversity_note,
        "prompt_versions": PROMPT_VERSIONS,
        "dataset_file": config.data.questions_file,
        "sample_count": len(sample_ids),
        "sample_ids": sample_ids,
        "software_versions": {
            "python": platform.python_version(),
            "cstl": cstl.__version__,
            "pydantic": pydantic.__version__,
            "pyyaml": yaml.__version__,
        },
        "gpu": gpu_info,
        "extra": extra or {},
    }


def to_stl_positive_extraction(rationale: CollaborativeRationale) -> dict[str, Any]:
    """Convert CollaborativeRationale to stl/extraction.py & stl/pos_samples.py input schema."""
    return {
        "question_id": rationale.question_id,
        "caption": rationale.final_caption.strip(),
        "rationale": rationale.final_rationale.strip(),
        "generated_choice": rationale.final_answer,
    }


def to_stl_positive_sft_record(
    sample: SampleInput,
    rationale: CollaborativeRationale,
) -> dict[str, Any]:
    """Convert accepted sample to exact stl/pos_samples.py conversation JSON schema (type='1').

    Private debate metadata is deliberately excluded from the model training target.
    """
    question_and_choices = sample.format_question_and_choices()
    human_value = "<image>\n" + build_stl_positive_prompt(question_and_choices)
    gpt_value = (
        f"CAPTION: {rationale.final_caption.strip()}\n\n"
        f"REASONING: {rationale.final_rationale.strip()}\n\n"
        f"CONCLUSION: {rationale.final_answer}"
    )
    qid = sample.question_id
    return {
        "id": int(qid) if qid.isdigit() else qid,
        "image": sample.image_path,
        "conversations": [
            {"from": "human", "value": human_value},
            {"from": "gpt", "value": gpt_value},
        ],
        "type": "1",
    }


def to_stl_negative_extraction(neg: NegativeRationaleRecord) -> dict[str, Any]:
    """Convert NegativeRationaleRecord to stl/extraction_neg.py & stl/neg_samples.py schema."""
    return {
        "question_id": neg.question_id,
        "caption": neg.caption.strip(),
        "explanation": neg.explanation.strip(),
        "generated_choice": neg.correct_choice,
        "incorrect_choice": neg.incorrect_choice,
    }


def to_stl_negative_sft_record(
    sample: SampleInput,
    neg: NegativeRationaleRecord,
) -> dict[str, Any]:
    """Convert negative rationale to exact stl/neg_samples.py conversation JSON schema (type='2')."""
    human_value = build_stl_negative_training_prompt(
        question_text=sample.question_text,
        incorrect_choice=neg.incorrect_choice,
    )
    gpt_value = (
        f"CAPTION: {neg.caption.strip()}\n\n"
        f"EXPLANATION: {neg.explanation.strip()}"
    )
    return {
        "id": sample.question_id,
        "image": sample.image_path,
        "conversations": [
            {"from": "human", "value": human_value},
            {"from": "gpt", "value": gpt_value},
        ],
        "type": "2",
    }
