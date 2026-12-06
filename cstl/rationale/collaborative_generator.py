"""Batch runner producing CollaborativeRationale records and run metadata."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from cstl.config import CSTLConfig
from cstl.data.serializers import atomic_write_json, atomic_write_jsonl, build_run_metadata
from cstl.debate.debate_controller import DebateController
from cstl.model.vlm_interface import VLMInterface
from cstl.schemas import CollaborativeRationale, SampleInput

logger = logging.getLogger(__name__)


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
        """Run debate/inference for all samples (gold answers are never supplied).

        Each finished sample is appended to ``<output>.partial.jsonl`` immediately, so an
        interrupted run resumes from the last finished question instead of starting over.
        """
        partial: Path | None = None
        done: dict[str, CollaborativeRationale] = {}
        if output_jsonl is not None:
            partial = Path(output_jsonl).with_suffix(".partial.jsonl")
            partial.parent.mkdir(parents=True, exist_ok=True)
            if partial.exists():
                wanted = {s.question_id for s in samples}
                for line in partial.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = CollaborativeRationale.model_validate_json(line)
                    except ValueError:
                        continue  # a line cut off by the interruption
                    if rec.question_id in wanted:
                        done[rec.question_id] = rec
                if done:
                    logger.info("Resuming: %d/%d samples already done", len(done), len(samples))

        results: list[CollaborativeRationale] = []
        total = len(samples)
        for i, sample in enumerate(samples, start=1):
            if sample.question_id in done:
                results.append(done[sample.question_id])
                continue
            start = time.perf_counter()
            rationale = self.controller.run_sample(sample)
            results.append(rationale)
            if partial is not None:
                with partial.open("a", encoding="utf-8") as handle:
                    handle.write(rationale.model_dump_json() + "\n")
                    handle.flush()
            logger.info(
                "[%d/%d] %s -> answer=%s (%.0f s)",
                i, total, sample.question_id, rationale.final_answer,
                time.perf_counter() - start,
            )

        if output_jsonl is not None:
            atomic_write_jsonl(output_jsonl, results)
            if partial is not None and partial.exists():
                partial.unlink()

        if metadata_json is not None:
            meta: dict[str, Any] = build_run_metadata(
                config=self.config,
                sample_ids=[s.question_id for s in samples],
            )
            atomic_write_json(metadata_json, meta)

        return results
