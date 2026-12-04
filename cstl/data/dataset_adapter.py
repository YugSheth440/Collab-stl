"""Dataset adapter for M3CoT JSONL files with strict gold-label isolation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cstl.schemas import ChoiceOption, SampleInput, normalize_choice_label

_CHOICE_LINE_RE = re.compile(r"^\(([a-zA-Z])\)\s*(.+)$")


def parse_choices_from_text(text: str) -> list[ChoiceOption]:
    """Extract multiple-choice options embedded in M3CoT question text."""
    options: list[ChoiceOption] = []
    for line in text.splitlines():
        match = _CHOICE_LINE_RE.match(line.strip())
        if match:
            options.append(
                ChoiceOption(
                    letter=f"({match.group(1).lower()})",
                    text=match.group(2).strip(),
                )
            )
    return options


def load_m3cot_samples(
    questions_file: str | Path,
    image_root: str | Path = ".",
    limit: int | None = None,
) -> list[SampleInput]:
    """Load M3CoT question JSONL into sanitized SampleInput objects (no gold labels)."""
    path = Path(questions_file)
    root = Path(image_root)
    samples: list[SampleInput] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            qid = str(record.get("question_id") or record.get("id") or "")
            if not qid:
                continue

            raw_text = str(record.get("text", "")).strip()
            raw_choices = record.get("choices")
            if isinstance(raw_choices, list) and raw_choices:
                choices = [
                    ChoiceOption(letter=str(letter), text=str(txt))
                    for letter, txt in raw_choices
                ]
            else:
                choices = parse_choices_from_text(raw_text)

            raw_img = str(record.get("image", "")).strip()
            img_path = (
                str((root / raw_img).as_posix())
                if raw_img and str(root) != "."
                else raw_img
            )

            samples.append(
                SampleInput(
                    question_id=qid,
                    image_path=img_path,
                    question_text=raw_text,
                    choices=choices,
                    category=record.get("category"),
                )
            )
            if limit is not None and len(samples) >= limit:
                break

    return samples


def load_gold_answers(correct_answers_file: str | Path) -> dict[str, str]:
    """Load gold answer map for dataset-side eligibility and evaluation ONLY."""
    path = Path(correct_answers_file)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    normalized: dict[str, str] = {}
    for qid, label in raw.items():
        norm = normalize_choice_label(str(label))
        if norm is not None:
            normalized[str(qid)] = norm
    return normalized
