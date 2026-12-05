"""Quality and eligibility filtering separate from debate orchestration."""

from __future__ import annotations

from cstl.config import AcceptanceConfig
from cstl.schemas import CollaborativeRationale, FilterDecision, normalize_choice_label


def evaluate_rationale_quality(
    rationale: CollaborativeRationale,
    gold_answer: str | None,
    acceptance: AcceptanceConfig,
) -> FilterDecision:
    """Determine whether a collaborative rationale is eligible for positive STL training.

    Gold answer matching happens ONLY here (dataset side), never inside debate.
    """
    reasons: list[str] = []

    if rationale.error:
        reasons.append(f"debate_error:{rationale.error}")

    if not rationale.final_caption.strip():
        reasons.append("empty_caption")
    if not rationale.final_rationale.strip():
        reasons.append("empty_rationale")
    if rationale.final_rationale.count("0") > 50:
        reasons.append("degenerate_zeros")

    final_ans = normalize_choice_label(rationale.final_answer)
    if not final_ans:
        reasons.append("missing_final_answer")

    # Adjudication gating
    adj = rationale.adjudication
    if adj is not None:
        if adj.parse_status == "failed":
            reasons.append("adjudication_parse_failed")
        if acceptance.require_non_uncertain and adj.status != "accepted":
            reasons.append(f"adjudication_status:{adj.status}")
        if len(adj.supporting_evidence) < acceptance.min_supporting_evidence:
            reasons.append("insufficient_supporting_evidence")
        if acceptance.forbid_leaked_unsupported_claims:
            lowered_rationale = rationale.final_rationale.lower()
            leaked = [
                c
                for c in adj.unsupported_claims
                if c.strip() and c.strip().lower() in lowered_rationale
            ]
            if leaked:
                reasons.append("unsupported_claim_leaked_into_rationale")
        if (
            acceptance.max_unsupported_claims is not None
            and len(adj.unsupported_claims) > acceptance.max_unsupported_claims
        ):
            reasons.append("excess_unsupported_claims")
        if (
            acceptance.min_adjudicator_confidence > 0.0
            and adj.confidence is not None
            and adj.confidence < acceptance.min_adjudicator_confidence
        ):
            reasons.append("below_confidence_threshold")
    elif rationale.mode == "cstl_selective_debate":
        # Debate skipped because both independent agents agreed: require that agreement and
        # at least the configured amount of cited evidence from Agent A.
        init_a, init_b = rationale.initial_agent_a, rationale.initial_agent_b
        agreed = (
            init_a is not None
            and init_b is not None
            and normalize_choice_label(init_a.answer) == normalize_choice_label(init_b.answer)
            == final_ans
        )
        if not agreed:
            reasons.append("selective_debate_without_agreement")
        elif len(init_a.evidence) < acceptance.min_supporting_evidence:
            reasons.append("insufficient_supporting_evidence")
    elif rationale.mode == "cstl_no_adjudicator":
        # Without Agent C, require valid agreement already resolved into final_answer
        if not final_ans:
            reasons.append("no_agreement_without_adjudicator")

    norm_gold = normalize_choice_label(gold_answer)
    gold_match: bool | None = None
    if norm_gold is None:
        reasons.append("missing_gold_answer")
    else:
        gold_match = final_ans == norm_gold
        if not gold_match:
            reasons.append("gold_mismatch")

    return FilterDecision(
        eligible_positive=(len(reasons) == 0),
        reasons=reasons,
        gold_answer=norm_gold,
        gold_match=gold_match,
    )
