"""Debate outcome metrics: correction rate, induced error rate, abstention, acceptance."""

from __future__ import annotations

from typing import Any

from cstl.schemas import CollaborativeRationale, FilterDecision, normalize_choice_label


def compute_debate_metrics(
    rationales: list[CollaborativeRationale],
    gold_answers: dict[str, str],
    filter_decisions: list[FilterDecision] | None = None,
) -> dict[str, Any]:
    """Compute debate correction/error transitions and adjudication outcome rates."""
    n = len(rationales)
    accepted = 0
    rejected = 0
    uncertain = 0

    init_incorrect_total = 0
    corrected_count = 0
    init_correct_total = 0
    induced_error_count = 0

    for rat in rationales:
        if rat.adjudication is not None:
            if rat.adjudication.status == "accepted":
                accepted += 1
            elif rat.adjudication.status == "rejected":
                rejected += 1
            else:
                uncertain += 1

        gold = normalize_choice_label(gold_answers.get(rat.question_id))
        if gold is None or rat.initial_agent_a is None:
            continue

        init_ans = normalize_choice_label(rat.initial_agent_a.answer)
        final_ans = normalize_choice_label(rat.final_answer)
        if init_ans == gold:
            init_correct_total += 1
            if final_ans != gold:
                induced_error_count += 1
        else:
            init_incorrect_total += 1
            if final_ans == gold:
                corrected_count += 1

    accepted_positive_count = (
        sum(1 for d in filter_decisions if d.eligible_positive)
        if filter_decisions is not None
        else accepted
    )

    return {
        "total_samples": n,
        "adjudicator_accepted_rate": round(accepted / n, 4) if n else 0.0,
        "adjudicator_rejected_rate": round(rejected / n, 4) if n else 0.0,
        "unresolved_abstention_rate": round(uncertain / n, 4) if n else 0.0,
        "accepted_sample_rate": round(accepted_positive_count / n, 4) if n else 0.0,
        "debate_correction_rate": (
            round(corrected_count / init_incorrect_total, 4) if init_incorrect_total else 0.0
        ),
        "debate_induced_error_rate": (
            round(induced_error_count / init_correct_total, 4) if init_correct_total else 0.0
        ),
        "corrected_count": corrected_count,
        "initial_incorrect_count": init_incorrect_total,
        "induced_error_count": induced_error_count,
        "initial_correct_count": init_correct_total,
    }
