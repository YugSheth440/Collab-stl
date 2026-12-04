"""Dataset loading and atomic STL-compatible serialization."""

from cstl.data.dataset_adapter import load_gold_answers, load_m3cot_samples, parse_choices_from_text
from cstl.data.serializers import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    build_run_metadata,
    to_stl_negative_extraction,
    to_stl_negative_sft_record,
    to_stl_positive_extraction,
    to_stl_positive_sft_record,
)

__all__ = [
    "atomic_write_json",
    "atomic_write_jsonl",
    "atomic_write_text",
    "build_run_metadata",
    "load_gold_answers",
    "load_m3cot_samples",
    "parse_choices_from_text",
    "to_stl_negative_extraction",
    "to_stl_negative_sft_record",
    "to_stl_positive_extraction",
    "to_stl_positive_sft_record",
]
