"""Answer accuracy against dataset gold labels."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from cstl.schemas import CollaborativeRationale, normalize_choice_label


def compute_accuracy(
    rationales: list[CollaborativeRationale],
    gold_answers: dict[str, str],
) -> dict[str, Any]:
    """Compute overall and per-category accuracy against gold labels."""
    total = 0
    correct = 0
    missing_pred = 0
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    for rat in rationales:
        gold = normalize_choice_label(gold_answers.get(rat.question_id))
        if gold is None:
            continue
        total += 1
        pred = normalize_choice_label(rat.final_answer)
        cat = rat.category or "uncategorized"
        per_cat[cat]["total"] += 1
        if pred is None:
            missing_pred += 1
        elif pred == gold:
            correct += 1
            per_cat[cat]["correct"] += 1

    per_category_acc = {
        cat: {
            "total": counts["total"],
            "correct": counts["correct"],
            "accuracy": round(counts["correct"] / counts["total"], 4) if counts["total"] else 0.0,
        }
        for cat, counts in sorted(per_cat.items())
    }

    return {
        "total_with_gold": total,
        "correct": correct,
        "missing_prediction": missing_pred,
        "accuracy": round(correct / total, 4) if total else 0.0,
        # Accuracy over samples that produced a parseable answer (separates format failures
        # from reasoning errors; report alongside strict accuracy, never instead of it).
        "answered_accuracy": round(correct / (total - missing_pred), 4) if total - missing_pred else 0.0,
        "per_category": per_category_acc,
    }
