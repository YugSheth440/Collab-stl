"""Debate controller supporting original STL, ablations, and full C-STL debate."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from cstl.agents.adjudicator_agent import AdjudicatorAgent
from cstl.agents.challenger_agent import ChallengerAgent
from cstl.agents.reasoning_agent import ReasoningAgent
from cstl.config import CSTLConfig
from cstl.debate.evidence_ledger import EvidenceLedgerManager
from cstl.debate.termination import should_terminate
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import PROMPT_VERSIONS, build_stl_positive_prompt
from cstl.schemas import (
    AdjudicationResult,
    AgentResponse,
    ChallengeResponse,
    CollaborativeRationale,
    GenerationMetadata,
    RevisionResponse,
    SampleInput,
    normalize_choice_label,
)


def parse_original_stl_response(raw_text: str, prompt_text: str) -> tuple[str, str, str | None]:
    """Parse CAPTION / REASONING / CONCLUSION matching stl/extraction.py semantics."""
    caption_m = re.search(r"CAPTION:\s*(.*?)\s*(?:REASONING:|$)", raw_text, re.DOTALL | re.IGNORECASE)
    reasoning_m = re.search(
        r"REASONING:\s*(.*?)\s*(?:CONCLUSION:|$)", raw_text, re.DOTALL | re.IGNORECASE
    )
    conclusion_m = re.search(r"CONCLUSION:\s*(.*)", raw_text, re.DOTALL | re.IGNORECASE)

    caption = caption_m.group(1).strip() if caption_m else ""
    rationale = reasoning_m.group(1).strip() if reasoning_m else ""
    conclusion_text = conclusion_m.group(1).strip() if conclusion_m else ""

    choice: str | None = None
    if conclusion_text:
        m = re.search(r"\(([a-zA-Z])\)", conclusion_text)
        if m:
            choice = f"({m.group(1).lower()})"

    if not choice and conclusion_text:
        matches = re.findall(r"\(([a-zA-Z])\)", conclusion_text)
        unique = {c.lower() for c in matches}
        if len(unique) == 1:
            choice = f"({next(iter(unique))})"

    if not choice and conclusion_text:
        prompt_block = prompt_text.split("Question:")[-1]
        choices_mapping: dict[str, str] = {}
        for line in prompt_block.splitlines():
            m = re.match(r"\(([a-zA-Z])\)\s*(.+)", line.strip())
            if m:
                choices_mapping[m.group(1).lower()] = m.group(2).strip()
        found = [
            letter
            for letter, text in choices_mapping.items()
            if re.search(re.escape(text), conclusion_text, re.IGNORECASE)
        ]
        if len(found) == 1:
            choice = f"({found[0]})"

    if rationale.count("0") > 50:
        return "", "", None

    return caption, rationale, choice


class DebateController:
    """Orchestrates single-model STL, multi-agent baselines, and bounded C-STL debate."""

    def __init__(self, vlm: VLMInterface, config: CSTLConfig) -> None:
        self.vlm = vlm
        self.config = config
        self.agent_a = ReasoningAgent(vlm=vlm, generation_config=config.generation)
        self.agent_b = ChallengerAgent(vlm=vlm, generation_config=config.generation)
        self.agent_c = AdjudicatorAgent(vlm=vlm, generation_config=config.generation)

    def run_sample(self, sample: SampleInput, image: Any = None) -> CollaborativeRationale:
        """Execute the configured inference/debate mode on a single sanitized SampleInput.

        Gold answers must never be passed into this method.
        """
        img = image if image is not None else sample.image_path
        mode = self.config.mode

        if mode == "original_stl":
            return self._run_original_stl(sample, img)
        if mode == "multi_agent_no_debate":
            return self._run_multi_agent_no_debate(sample, img)
        if mode == "cstl_debate":
            return self._run_cstl_debate(sample, img, use_adjudicator=True, majority_vote=False)
        if mode == "cstl_selective_debate":
            return self._run_cstl_debate(
                sample, img, use_adjudicator=True, majority_vote=False, skip_if_agree=True
            )
        if mode == "cstl_no_adjudicator":
            return self._run_cstl_debate(sample, img, use_adjudicator=False, majority_vote=False)
        if mode == "cstl_majority_vote":
            return self._run_cstl_debate(sample, img, use_adjudicator=False, majority_vote=True)
        if mode == "stl_self_consistency":
            return self._run_stl_self_consistency(sample, img)

        raise ValueError(f"Unsupported mode: {mode}")

    
    def _run_original_stl(
        self, sample: SampleInput, image: Any
    ) -> CollaborativeRationale:
        prompt = build_stl_positive_prompt(sample.format_question_and_choices())
        version = PROMPT_VERSIONS["stl_positive"]

        # First generation: original STL prompt
        result = self.vlm.generate(
            image=image,
            prompt=prompt,
            generation_config=self.config.generation,
            conversation_context=None,
            prompt_version=version,
            role_tag="stl_positive",
        )

        raw_text = result.text
        caption, rationale, choice = parse_original_stl_response(
            raw_text, prompt
        )

        metadata = [result.metadata]
        raw_outputs = [raw_text]

        # Optional (non-upstream) retry only when one or more required sections are missing.
        if self.config.generation.stl_retry and not (caption and rationale and choice):
            repair_prompt = (
                prompt
                + "\n\n"
                + "IMPORTANT: Your previous response was incomplete. "
                + "Return a complete response containing all three sections: "
                + "###CAPTION:, ###REASONING:, and ###CONCLUSION:. "
                + "Preserve the original question and choices. "
                + "Provide a concise image-grounded caption, "
                + "a concise evidence-based rationale, and exactly one "
                + "final choice label in the conclusion, such as (a), (b), "
                + "(c), or (d). Do not omit any section."
            )

            retry_result = self.vlm.generate(
                image=image,
                prompt=repair_prompt,
                generation_config=self.config.generation,
                conversation_context=None,
                prompt_version=f"{version}_retry",
                role_tag="stl_positive_retry",
            )

            retry_caption, retry_rationale, retry_choice = (
                parse_original_stl_response(
                    retry_result.text, repair_prompt
                )
            )

            metadata.append(retry_result.metadata)
            raw_outputs.append(retry_result.text)

            # Use the retry only if it provides a complete valid response.
            if retry_caption and retry_rationale and retry_choice:
                caption = retry_caption
                rationale = retry_rationale
                choice = retry_choice

        return CollaborativeRationale(
            question_id=sample.question_id,
            image_path=sample.image_path,
            category=sample.category,
            mode="original_stl",
            model_name=self.vlm.model_name,
            role_diversity_note=self.config.model.role_diversity_note,
            prompt_versions={"stl_positive": version},
            final_caption=caption,
            final_rationale=rationale,
            final_answer=choice,
            rounds_executed=0,
            call_metadata=metadata,
            raw_outputs=raw_outputs,
            error=None if (caption and rationale and choice)
            else "Failed to parse STL sections",
        )


    def _run_stl_self_consistency(
        self, sample: SampleInput, image: Any
    ) -> CollaborativeRationale:
        """Compute-matched baseline: N sampled STL responses, majority vote over parsed answers.

        Ties are broken by the answer that appeared first. The returned caption/rationale come
        from the first sample whose answer equals the majority answer.
        """
        prompt = build_stl_positive_prompt(sample.format_question_and_choices())
        version = PROMPT_VERSIONS["stl_positive"]
        n = self.config.debate.self_consistency_samples
        sampling_config = self.config.generation.model_copy(
            update={
                "do_sample": True,
                "temperature": self.config.debate.self_consistency_temperature,
            }
        )

        metadata: list[GenerationMetadata] = []
        raw_outputs: list[str] = []
        parsed: list[tuple[str, str, str]] = []  # (choice, caption, rationale)
        for i in range(n):
            result = self.vlm.generate(
                image=image,
                prompt=prompt,
                generation_config=sampling_config,
                conversation_context=None,
                prompt_version=version,
                role_tag=f"stl_sc_{i}",
            )
            metadata.append(result.metadata)
            raw_outputs.append(result.text)
            caption, rationale, choice = parse_original_stl_response(result.text, prompt)
            if choice:
                parsed.append((choice, caption, rationale))

        final_answer: str | None = None
        final_caption = ""
        final_rationale = ""
        if parsed:
            counts = Counter(choice for choice, _, _ in parsed)
            final_answer = counts.most_common(1)[0][0]
            for choice, caption, rationale in parsed:
                if choice == final_answer and caption and rationale:
                    final_caption, final_rationale = caption, rationale
                    break

        complete = bool(final_answer and final_caption and final_rationale)
        return CollaborativeRationale(
            question_id=sample.question_id,
            image_path=sample.image_path,
            category=sample.category,
            mode="stl_self_consistency",
            model_name=self.vlm.model_name,
            role_diversity_note=self.config.model.role_diversity_note,
            prompt_versions={"stl_positive": version},
            final_caption=final_caption,
            final_rationale=final_rationale,
            final_answer=final_answer,
            rounds_executed=0,
            call_metadata=metadata,
            raw_outputs=raw_outputs,
            error=None if complete else (
                f"Only {len(parsed)}/{n} samples parsed; no complete majority rationale"
            ),
        )

    def _run_multi_agent_no_debate(self, sample: SampleInput, image: Any) -> CollaborativeRationale:
        all_meta: list[GenerationMetadata] = []
        init_a, meta_a = self.agent_a.run_initial(sample, image)
        all_meta.extend(meta_a)
        init_b, meta_b = self.agent_b.run_initial(sample, image)
        all_meta.extend(meta_b)

        ledger_mgr = EvidenceLedgerManager()
        ledger_mgr.record_initial(init_a)
        ledger_mgr.record_initial(init_b)
        snapshot = ledger_mgr.snapshot()

        selection = self.config.debate.no_debate_selection
        adjudication: AdjudicationResult | None = None
        prompt_versions = {
            "agent_a_initial": init_a.prompt_version,
            "agent_b_initial": init_b.prompt_version,
        }

        if selection == "adjudicator_or_confidence":
            adjudication, meta_c = self.agent_c.adjudicate(
                sample=sample,
                image=image,
                initial_a=init_a,
                initial_b=init_b,
                challenges=[],
                revisions_a=[],
                revisions_b=[],
                ledger=snapshot,
            )
            all_meta.extend(meta_c)
            prompt_versions["adjudicator"] = adjudication.prompt_version
            final_answer = adjudication.final_answer
            final_caption = adjudication.final_caption
            final_rationale = adjudication.final_rationale
        elif selection == "agent_a_first":
            chosen = init_a if init_a.answer else init_b
            final_answer = chosen.answer
            final_caption = chosen.caption
            final_rationale = chosen.reasoning
        else:  # confidence tie-breaker baseline
            conf_a = init_a.confidence if init_a.confidence is not None else -1.0
            conf_b = init_b.confidence if init_b.confidence is not None else -1.0
            chosen = init_a if conf_a >= conf_b else init_b
            final_answer = chosen.answer
            final_caption = chosen.caption
            final_rationale = chosen.reasoning

        return CollaborativeRationale(
            question_id=sample.question_id,
            image_path=sample.image_path,
            category=sample.category,
            mode="multi_agent_no_debate",
            model_name=self.vlm.model_name,
            role_diversity_note=self.config.model.role_diversity_note,
            prompt_versions=prompt_versions,
            initial_agent_a=init_a,
            initial_agent_b=init_b,
            ledger_snapshots=[snapshot],
            adjudication=adjudication,
            final_caption=final_caption,
            final_rationale=final_rationale,
            final_answer=final_answer,
            rounds_executed=0,
            call_metadata=all_meta,
        )

    def _run_cstl_debate(
        self,
        sample: SampleInput,
        image: Any,
        use_adjudicator: bool,
        majority_vote: bool,
        skip_if_agree: bool = False,
    ) -> CollaborativeRationale:
        all_meta: list[GenerationMetadata] = []
        ledger_mgr = EvidenceLedgerManager()

        # Round 0: Strictly independent initial inference for Agent A and Agent B.
        init_a, meta_a = self.agent_a.run_initial(sample, image)
        all_meta.extend(meta_a)
        init_b, meta_b = self.agent_b.run_initial(sample, image)
        all_meta.extend(meta_b)

        ledger_mgr.record_initial(init_a)
        ledger_mgr.record_initial(init_b)
        snapshots = [ledger_mgr.snapshot()]

        # Selective debate: when both independent Round 0 answers agree, accept them without
        # debate or adjudication (debating agreed answers mostly pressures agents into flipping).
        ans_a0 = normalize_choice_label(init_a.answer)
        if skip_if_agree and ans_a0 is not None and ans_a0 == normalize_choice_label(init_b.answer):
            return CollaborativeRationale(
                question_id=sample.question_id,
                image_path=sample.image_path,
                category=sample.category,
                mode=self.config.mode,
                model_name=self.vlm.model_name,
                role_diversity_note=self.config.model.role_diversity_note,
                prompt_versions={
                    "agent_a_initial": init_a.prompt_version,
                    "agent_b_initial": init_b.prompt_version,
                },
                initial_agent_a=init_a,
                initial_agent_b=init_b,
                ledger_snapshots=snapshots,
                final_caption=init_a.caption,
                final_rationale=init_a.reasoning,
                final_answer=ans_a0,
                rounds_executed=0,
                call_metadata=all_meta,
            )

        challenges: list[ChallengeResponse] = []
        revisions_a: list[RevisionResponse] = []
        revisions_b: list[RevisionResponse] = []
        prev_a: AgentResponse | RevisionResponse = init_a
        prev_b: AgentResponse | RevisionResponse = init_b

        rounds_executed = 0
        while not should_terminate(
            completed_rounds=rounds_executed,
            config=self.config.debate,
            last_challenge=challenges[-1] if challenges else None,
        ):
            round_idx = rounds_executed + 1

            # Challenge step: Agent B receives Agent A's latest response (initial in round 1,
            # previous revision in later rounds) together with its own latest position.
            challenge, meta_chal = self.agent_b.run_challenge(
                sample=sample,
                image=image,
                target_response=prev_a,
                own_initial=prev_b,
                round_index=round_idx,
            )
            all_meta.extend(meta_chal)
            challenges.append(challenge)
            ledger_mgr.record_challenge(challenge, round_index=round_idx)
            snapshots.append(ledger_mgr.snapshot())

            # Round 2: Agent A and Agent B each revise using the challenge & ledger.
            rev_a, meta_ra = self.agent_a.run_revision(
                sample=sample,
                image=image,
                previous_response=prev_a,
                challenge=challenge,
                ledger=snapshots[-1],
                round_index=round_idx,
            )
            all_meta.extend(meta_ra)
            revisions_a.append(rev_a)
            ledger_mgr.record_revision(rev_a)
            prev_a = rev_a

            rev_b, meta_rb = self.agent_b.run_revision(
                sample=sample,
                image=image,
                previous_response=prev_b,
                challenge=challenge,
                ledger=snapshots[-1],
                round_index=round_idx,
            )
            all_meta.extend(meta_rb)
            revisions_b.append(rev_b)
            ledger_mgr.record_revision(rev_b)
            prev_b = rev_b

            snapshots.append(ledger_mgr.snapshot())
            rounds_executed += 1

        prompt_versions = {
            "agent_a_initial": init_a.prompt_version,
            "agent_b_initial": init_b.prompt_version,
        }
        if challenges:
            prompt_versions["agent_b_challenge"] = challenges[-1].prompt_version
        if revisions_a:
            prompt_versions["revision"] = revisions_a[-1].prompt_version

        adjudication: AdjudicationResult | None = None
        if use_adjudicator:
            adjudication, meta_c = self.agent_c.adjudicate(
                sample=sample,
                image=image,
                initial_a=init_a,
                initial_b=init_b,
                challenges=challenges,
                revisions_a=revisions_a,
                revisions_b=revisions_b,
                ledger=snapshots[-1],
            )
            all_meta.extend(meta_c)
            prompt_versions["adjudicator"] = adjudication.prompt_version
            ledger_mgr.record_adjudication(adjudication, round_index=rounds_executed + 1)
            snapshots.append(ledger_mgr.snapshot())

            final_answer = adjudication.final_answer
            final_caption = adjudication.final_caption
            final_rationale = adjudication.final_rationale
        elif majority_vote:
            votes = [
                v
                for v in [
                    init_a.answer,
                    init_b.answer,
                    revisions_a[-1].revised_answer if revisions_a else None,
                    revisions_b[-1].revised_answer if revisions_b else None,
                ]
                if v is not None
            ]
            counts = Counter(votes)
            final_answer = counts.most_common(1)[0][0] if counts else None
            chosen_rev = revisions_a[-1] if revisions_a else None
            final_caption = chosen_rev.caption if chosen_rev else init_a.caption
            final_rationale = chosen_rev.reasoning if chosen_rev else init_a.reasoning
        else:
            # cstl_no_adjudicator: only accept when final revised answers agree (or latest A if max_rounds=0)
            ans_a = normalize_choice_label(
                revisions_a[-1].revised_answer if revisions_a else init_a.answer
            )
            ans_b = normalize_choice_label(
                revisions_b[-1].revised_answer if revisions_b else init_b.answer
            )
            final_answer = ans_a if (ans_a and ans_a == ans_b) else None
            chosen_rev = revisions_a[-1] if revisions_a else None
            final_caption = chosen_rev.caption if chosen_rev else init_a.caption
            final_rationale = chosen_rev.reasoning if chosen_rev else init_a.reasoning

        return CollaborativeRationale(
            question_id=sample.question_id,
            image_path=sample.image_path,
            category=sample.category,
            mode=self.config.mode,
            model_name=self.vlm.model_name,
            role_diversity_note=self.config.model.role_diversity_note,
            prompt_versions=prompt_versions,
            initial_agent_a=init_a,
            initial_agent_b=init_b,
            challenges=challenges,
            revisions_a=revisions_a,
            revisions_b=revisions_b,
            ledger_snapshots=snapshots,
            adjudication=adjudication,
            final_caption=final_caption,
            final_rationale=final_rationale,
            final_answer=final_answer,
            rounds_executed=rounds_executed,
            call_metadata=all_meta,
        )
