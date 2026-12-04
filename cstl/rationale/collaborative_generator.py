"""Batch runner producing CollaborativeRationale records and run metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cstl.config import CSTLConfig
from cstl.data.serializers import atomic_write_json, atomic_write_jsonl, build_run_metadata
from cstl.debate.debate_controller import DebateController
from cstl.model.vlm_interface import VLMInterface
from cstl.schemas import CollaborativeRationale, SampleInput


class CollaborativeRationaleGenerator:
    """Runs configured inference/debate mode across samples and persists JSONL."""

    def __init__(self, vlm: VLMInterface, config: CSTLConfig) -> None:
        self.vlm = vlm
        self.config = config
        self.controller = DebateController(vlm=vlm, config=config)

    def generate(
        self,
        samples: list[SampleInput],
        output_jsonl: str | Path | None = None,
        metadata_json: str | Path | None = None,
    ) -> list[CollaborativeRationale]:
        """Run debate/inference for all samples (gold answers are never supplied)."""
        results: list[CollaborativeRationale] = []
        for sample in samples:
            rationale = self.controller.run_sample(sample)
            results.append(rationale)

        if output_jsonl is not None:
            atomic_write_jsonl(output_jsonl, results)

        if metadata_json is not None:
            meta: dict[str, Any] = build_run_metadata(
                config=self.config,
                sample_ids=[s.question_id for s in samples],
            )
            atomic_write_json(metadata_json, meta)

        return results
