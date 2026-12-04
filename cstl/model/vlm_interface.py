"""Shared abstract VLM interface keeping model details out of agent logic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from cstl.config import GenerationConfig, ModelConfig
from cstl.schemas import GenerationMetadata


@dataclass
class ModelCallResult:
    """Normalized response and metadata from a single VLM invocation."""

    text: str
    metadata: GenerationMetadata
    raw: dict[str, Any] = field(default_factory=dict)


class VLMInterface(ABC):
    """Minimal interface every agent and rationale builder uses to call a VLM."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the loaded checkpoint or backend."""

    @abstractmethod
    def generate(
        self,
        image: Any,
        prompt: str,
        generation_config: GenerationConfig,
        conversation_context: Sequence[dict[str, str]] | None = None,
        prompt_version: str = "",
        role_tag: str = "",
    ) -> ModelCallResult:
        """Run single-turn or contextual multimodal generation."""

    def close(self) -> None:
        """Optional cleanup hook for releasing model resources."""


def create_vlm(model_config: ModelConfig, **kwargs: Any) -> VLMInterface:
    """Factory creating the configured VLM backend."""
    if model_config.backend == "mock":
        from cstl.model.mock_vlm import MockVLM

        return MockVLM(**kwargs)
    if model_config.backend == "qwen25_vl":
        from cstl.model.qwen25_vl_adapter import Qwen25VLAdapter

        return Qwen25VLAdapter(model_config=model_config)
    raise ValueError(f"Unsupported model backend: {model_config.backend}")
