"""Versioned prompt templates for STL baselines and C-STL debate roles."""

from cstl.prompts.registry import (
    PROMPT_VERSIONS,
    build_adjudicator_prompt,
    build_agent_a_prompt,
    build_agent_b_initial_prompt,
    build_challenger_prompt,
    build_json_repair_prompt,
    build_revision_prompt,
    build_stl_negative_prompt,
    build_stl_negative_training_prompt,
    build_stl_positive_prompt,
)

__all__ = [
    "PROMPT_VERSIONS",
    "build_adjudicator_prompt",
    "build_agent_a_prompt",
    "build_agent_b_initial_prompt",
    "build_challenger_prompt",
    "build_json_repair_prompt",
    "build_revision_prompt",
    "build_stl_negative_prompt",
    "build_stl_negative_training_prompt",
    "build_stl_positive_prompt",
]
