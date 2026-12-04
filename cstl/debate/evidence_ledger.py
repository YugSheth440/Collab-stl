"""Provenance-preserving EvidenceLedger state manager."""

from __future__ import annotations

import re

from cstl.schemas import (
    AdjudicationResult,
    AgentResponse,
    ChallengeResponse,
    EvidenceItem,
    EvidenceLedger,
    RevisionResponse,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class EvidenceLedgerManager:
    """Maintains structured evidence state across debate rounds without losing provenance."""

    def __init__(self) -> None:
        self._items: dict[str, EvidenceItem] = {}
        self._text_to_id: dict[str, str] = {}
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"ev_{self._counter}"

    def _add_or_merge(
        self,
        claim: str,
        kind: str,
        status: str,
        source_agent: str,
        round_index: int,
        support: list[str] | None = None,
        challenge_note: str | None = None,
    ) -> EvidenceItem:
        cleaned = claim.strip()
        if not cleaned:
            raise ValueError("Claim cannot be empty")
        key = _norm(cleaned)
        if key in self._text_to_id:
            item = self._items[self._text_to_id[key]]
            if source_agent and source_agent not in item.source_agents:
                item.source_agents.append(source_agent)
            for s in support or []:
                if s.strip() and s.strip() not in item.support:
                    item.support.append(s.strip())
            if challenge_note and challenge_note not in item.challenge_notes:
                item.challenge_notes.append(challenge_note)
            # Only promote an observation to visual_fact when corroborated by 2+ agents
            # and not disputed/unsupported.
            if (
                status == "supported"
                and item.kind == "observation"
                and item.status == "supported"
                and len(item.source_agents) >= 2
            ):
                item.status = "visual_fact"
            elif status in ("disputed", "unsupported"):
                item.status = status  # type: ignore[assignment]
            return item

        item_id = self._next_id()
        item = EvidenceItem(
            item_id=item_id,
            claim=cleaned,
            support=[s.strip() for s in (support or []) if s.strip()],
            kind=kind,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            source_agents=[source_agent] if source_agent else [],
            round_index=round_index,
            challenge_notes=[challenge_note] if challenge_note else [],
        )
        self._items[item_id] = item
        self._text_to_id[key] = item_id
        return item

    def record_initial(self, response: AgentResponse) -> None:
        """Ingest Round 0 observations, inferences, evidence, uncertainty, and alternatives.

        Single-agent claims are recorded as 'supported' (with support list) or
        'unsupported' (if an inference lacks any cited evidence), never automatically
        promoted to unchallenged 'visual_fact' until corroborated.
        """
        for obs in response.observations:
            if obs.strip():
                self._add_or_merge(
                    claim=obs,
                    kind="observation",
                    status="supported",
                    source_agent=response.agent_id,
                    round_index=0,
                    support=[obs],
                )
        for ev in response.evidence:
            if ev.strip():
                self._add_or_merge(
                    claim=ev,
                    kind="observation",
                    status="supported",
                    source_agent=response.agent_id,
                    round_index=0,
                    support=[ev],
                )
        for inf in response.inferences:
            if inf.strip():
                status = "supported" if response.evidence else "unsupported"
                self._add_or_merge(
                    claim=inf,
                    kind="inference",
                    status=status,
                    source_agent=response.agent_id,
                    round_index=0,
                    support=response.evidence,
                )
        for alt in response.alternative_interpretations:
            if alt.strip():
                self._add_or_merge(
                    claim=alt,
                    kind="hypothesis",
                    status="alternative",
                    source_agent=response.agent_id,
                    round_index=0,
                )
        for unc in response.uncertainty:
            if unc.strip():
                self._add_or_merge(
                    claim=unc,
                    kind="question",
                    status="unresolved",
                    source_agent=response.agent_id,
                    round_index=0,
                )

    def record_challenge(self, challenge: ChallengeResponse, round_index: int) -> None:
        """Mark challenged claims as disputed or unsupported while keeping provenance."""
        for item in challenge.challenges:
            if not item.target_claim.strip():
                continue
            new_status = (
                "unsupported"
                if item.challenge_type in ("missing_evidence", "unsupported_inference")
                and not item.grounding_evidence
                else "disputed"
            )
            self._add_or_merge(
                claim=item.target_claim,
                kind="inference",
                status=new_status,
                source_agent=challenge.agent_id,
                round_index=round_index,
                support=item.grounding_evidence,
                challenge_note=f"[{challenge.agent_id}:{item.challenge_type}] {item.explanation}",
            )
        for hyp in challenge.alternative_hypotheses:
            if hyp.strip():
                self._add_or_merge(
                    claim=hyp,
                    kind="hypothesis",
                    status="alternative",
                    source_agent=challenge.agent_id,
                    round_index=round_index,
                )
        for q in challenge.unresolved_questions:
            if q.strip():
                self._add_or_merge(
                    claim=q,
                    kind="question",
                    status="unresolved",
                    source_agent=challenge.agent_id,
                    round_index=round_index,
                )

    def record_revision(self, revision: RevisionResponse) -> None:
        """Record revised evidence and unresolved uncertainty."""
        for ev in revision.evidence:
            if ev.strip():
                self._add_or_merge(
                    claim=ev,
                    kind="observation",
                    status="supported",
                    source_agent=revision.agent_id,
                    round_index=revision.round_index,
                    support=[ev],
                )
        for unc in revision.unresolved_uncertainty:
            if unc.strip():
                self._add_or_merge(
                    claim=unc,
                    kind="question",
                    status="unresolved",
                    source_agent=revision.agent_id,
                    round_index=revision.round_index,
                )

    def record_adjudication(self, adjudication: AdjudicationResult, round_index: int) -> None:
        """Incorporate adjudicator verification without erasing earlier provenance."""
        for claim in adjudication.unsupported_claims:
            if claim.strip():
                self._add_or_merge(
                    claim=claim,
                    kind="inference",
                    status="unsupported",
                    source_agent=adjudication.agent_id,
                    round_index=round_index,
                )
        for amb in adjudication.unresolved_ambiguity:
            if amb.strip():
                self._add_or_merge(
                    claim=amb,
                    kind="question",
                    status="unresolved",
                    source_agent=adjudication.agent_id,
                    round_index=round_index,
                )
        if adjudication.status == "accepted":
            for ev in adjudication.supporting_evidence:
                if ev.strip():
                    self._add_or_merge(
                        claim=ev,
                        kind="observation",
                        status="supported",
                        source_agent=adjudication.agent_id,
                        round_index=round_index,
                        support=[ev],
                    )

    def snapshot(self) -> EvidenceLedger:
        """Build an immutable EvidenceLedger snapshot preserving provenance."""
        visual_facts: list[EvidenceItem] = []
        supported_claims: list[EvidenceItem] = []
        disputed_claims: list[EvidenceItem] = []
        unsupported_claims: list[EvidenceItem] = []
        alternative_hypotheses: list[EvidenceItem] = []
        unresolved_questions: list[EvidenceItem] = []
        evidence_sources: dict[str, list[str]] = {}

        for item in self._items.values():
            copied = item.model_copy(deep=True)
            evidence_sources[copied.item_id] = list(copied.source_agents)
            if copied.status == "visual_fact":
                visual_facts.append(copied)
            elif copied.status == "supported":
                supported_claims.append(copied)
            elif copied.status == "disputed":
                disputed_claims.append(copied)
            elif copied.status == "unsupported":
                unsupported_claims.append(copied)
            elif copied.status == "alternative":
                alternative_hypotheses.append(copied)
            elif copied.status == "unresolved":
                unresolved_questions.append(copied)

        return EvidenceLedger(
            visual_facts=visual_facts,
            supported_claims=supported_claims,
            disputed_claims=disputed_claims,
            unsupported_claims=unsupported_claims,
            alternative_hypotheses=alternative_hypotheses,
            unresolved_questions=unresolved_questions,
            evidence_sources=evidence_sources,
        )
