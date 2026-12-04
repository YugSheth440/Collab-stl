"""Rationale and evidence quality metrics (non-LLM-as-judge structural checks)."""

from __future__ import annotations

from typing import Any

from cstl.schemas import CollaborativeRationale


def compute_rationale_metrics(rationales: list[CollaborativeRationale]) -> dict[str, Any]:
    """Summarize rationale completeness, parse health, and unsupported-claim rates."""
    n = len(rationales)
    if n == 0:
        return {
            "total_samples": 0,
            "valid_caption_rate": 0.0,
            "valid_rationale_rate": 0.0,
            "unsupported_claim_sample_rate": 0.0,
            "avg_supporting_evidence": 0.0,
            "parse_failures": 0,
            "parse_repairs": 0,
        }

    valid_caption = 0
    valid_rationale = 0
    samples_with_unsupported = 0
    total_supporting = 0
    parse_failures = 0
    parse_repairs = 0

    for rat in rationales:
        if rat.final_caption.strip():
            valid_caption += 1
        if rat.final_rationale.strip():
            valid_rationale += 1

        if rat.adjudication is not None:
            total_supporting += len(rat.adjudication.supporting_evidence)
            if rat.adjudication.unsupported_claims:
                samples_with_unsupported += 1
        elif rat.ledger_snapshots:
            latest = rat.ledger_snapshots[-1]
            total_supporting += len(latest.visual_facts) + len(latest.supported_claims)
            if latest.unsupported_claims:
                samples_with_unsupported += 1

        statuses = []
        for resp in [rat.initial_agent_a, rat.initial_agent_b, rat.adjudication]:
            if resp is not None:
                statuses.append(resp.parse_status)
        for item in [*rat.challenges, *rat.revisions_a, *rat.revisions_b]:
            statuses.append(item.parse_status)

        parse_failures += sum(1 for s in statuses if s == "failed")
        parse_repairs += sum(1 for s in statuses if s == "repaired")

    return {
        "total_samples": n,
        "valid_caption_rate": round(valid_caption / n, 4),
        "valid_rationale_rate": round(valid_rationale / n, 4),
        "unsupported_claim_sample_rate": round(samples_with_unsupported / n, 4),
        "avg_supporting_evidence": round(total_supporting / n, 4),
        "parse_failures": parse_failures,
        "parse_repairs": parse_repairs,
    }
