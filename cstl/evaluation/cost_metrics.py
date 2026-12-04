"""Latency, token throughput, and peak VRAM metrics."""

from __future__ import annotations

from typing import Any

from cstl.schemas import CollaborativeRationale


def compute_cost_metrics(rationales: list[CollaborativeRationale]) -> dict[str, Any]:
    """Aggregate inference latency, token counts, model calls, and peak VRAM."""
    total_calls = 0
    total_latency_ms = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    peak_vram_mb: float | None = None

    for rat in rationales:
        for meta in rat.call_metadata:
            total_calls += 1
            total_latency_ms += meta.latency_ms
            total_input_tokens += meta.input_tokens
            total_output_tokens += meta.output_tokens
            if meta.peak_vram_mb is not None:
                peak_vram_mb = (
                    meta.peak_vram_mb
                    if peak_vram_mb is None
                    else max(peak_vram_mb, meta.peak_vram_mb)
                )

    n = len(rationales)
    return {
        "total_samples": n,
        "total_model_calls": total_calls,
        "avg_calls_per_sample": round(total_calls / n, 2) if n else 0.0,
        "total_latency_ms": round(total_latency_ms, 2),
        "avg_latency_ms_per_sample": round(total_latency_ms / n, 2) if n else 0.0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "peak_vram_mb": round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
    }
