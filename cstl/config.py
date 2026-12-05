"""Configuration loading and validation for C-STL."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

RunMode = Literal[
    "original_stl",
    "multi_agent_no_debate",
    "cstl_debate",
    "cstl_no_adjudicator",
    "cstl_majority_vote",
    "stl_self_consistency",
    "cstl_selective_debate",
]


class ModelConfig(BaseModel):
    """VLM backend and memory-management configuration."""

    backend: Literal["mock", "qwen25_vl"] = "mock"
    model_name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision: str = "main"
    device: str = "auto"
    dtype: Literal["bfloat16", "float16", "float32", "auto"] = "bfloat16"
    max_image_size: int = Field(default=768, ge=112)
    min_pixels: int = Field(default=200704, ge=3136)
    max_pixels: int = Field(default=602112, ge=3136)
    load_in_4bit: bool = False
    role_diversity_note: str = (
        "Single checkpoint invoked sequentially across roles with isolated histories."
    )


class GenerationConfig(BaseModel):
    """Text generation settings shared across roles."""

    max_new_tokens: int = Field(default=512, ge=32, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    do_sample: bool = False
    repair_retries: int = Field(default=1, ge=0, le=2)
    # Upstream STL performs no retry; keep False for faithful paper-baseline comparisons.
    stl_retry: bool = False


class DebateConfig(BaseModel):
    """Debate controller and termination settings."""

    max_rounds: int = Field(default=1, ge=0, le=5)
    allow_early_stop: bool = False
    no_debate_selection: Literal[
        "adjudicator_or_confidence", "agent_a_first", "confidence"
    ] = "adjudicator_or_confidence"
    # stl_self_consistency baseline: N sampled STL answers + majority vote.
    # Default 6 roughly matches cstl_debate's ~6 model calls per sample (compute-matched).
    self_consistency_samples: int = Field(default=6, ge=1, le=32)
    self_consistency_temperature: float = Field(default=0.7, gt=0.0, le=2.0)


class AcceptanceConfig(BaseModel):
    """Dataset filtering rules.

    Note: Confidence thresholds are uncalibrated defaults and should be tuned
    on a validation set; confidence alone must never accept a sample.
    """

    require_non_uncertain: bool = True
    min_supporting_evidence: int = Field(default=1, ge=0)
    forbid_leaked_unsupported_claims: bool = True
    max_unsupported_claims: int | None = Field(default=None, ge=0)
    min_adjudicator_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    include_negative_debate_context: bool = True


class DataConfig(BaseModel):
    """Dataset paths and slice limits."""

    questions_file: str = "playground/data/folder/questions_train_commonsense.jsonl"
    correct_answers_file: str = "playground/data/folder/correct_answers_train.json"
    image_root: str = "."
    limit: int | None = Field(default=None, ge=1)


class OutputConfig(BaseModel):
    """Output, logging, and reproducibility configuration."""

    output_dir: str = "outputs/cstl_run"
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    seed: int = 42


class CSTLConfig(BaseModel):
    """Top-level configuration for C-STL runs."""

    mode: RunMode = "cstl_debate"
    model: ModelConfig = Field(default_factory=ModelConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    debate: DebateConfig = Field(default_factory=DebateConfig)
    acceptance: AcceptanceConfig = Field(default_factory=AcceptanceConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> CSTLConfig:
    """Load YAML configuration and apply optional nested overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping in config file {path}")
        raw = loaded

    if overrides:
        raw = _deep_merge(raw, overrides)

    return CSTLConfig.model_validate(raw)
