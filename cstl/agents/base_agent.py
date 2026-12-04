"""Base agent utilities including structured JSON parsing and safe repair."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from cstl.config import GenerationConfig
from cstl.model.vlm_interface import VLMInterface
from cstl.prompts.registry import PROMPT_VERSIONS, build_json_repair_prompt
from cstl.schemas import GenerationMetadata, ParseStatus

TModel = TypeVar("TModel", bound=BaseModel)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a single JSON object from raw model text (supports fenced blocks)."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty model output")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in model output")


class BaseAgent:
    """Shared base class for C-STL agent roles."""

    def __init__(
        self,
        agent_id: str,
        vlm: VLMInterface,
        generation_config: GenerationConfig,
    ) -> None:
        self.agent_id = agent_id
        self.vlm = vlm
        self.generation_config = generation_config

    def _invoke_structured(
        self,
        image: Any,
        prompt: str,
        schema_cls: type[TModel],
        expected_keys: list[str],
        prompt_version: str,
        role_tag: str,
        fixed_fields: dict[str, Any],
    ) -> tuple[TModel, list[GenerationMetadata]]:
        """Invoke VLM, validate structured JSON, and attempt at most one repair."""
        metadata_list: list[GenerationMetadata] = []
        first_call = self.vlm.generate(
            image=image,
            prompt=prompt,
            generation_config=self.generation_config,
            conversation_context=None,
            prompt_version=prompt_version,
            role_tag=role_tag,
        )
        metadata_list.append(first_call.metadata)

        raw_output = first_call.text
        parsed_model, error_msg = self._try_parse(
            raw_output=raw_output,
            schema_cls=schema_cls,
            fixed_fields=fixed_fields,
            parse_status="ok",
        )
        if parsed_model is not None:
            return parsed_model, metadata_list

        # Attempt one controlled repair re-prompt if configured.
        if self.generation_config.repair_retries > 0:
            repair_prompt = build_json_repair_prompt(raw_output, expected_keys)
            repair_call = self.vlm.generate(
                image=image,
                prompt=repair_prompt,
                generation_config=self.generation_config,
                conversation_context=None,
                prompt_version=PROMPT_VERSIONS["json_repair"],
                role_tag=f"{role_tag}_repair",
            )
            metadata_list.append(repair_call.metadata)
            repaired_model, repair_err = self._try_parse(
                raw_output=repair_call.text,
                schema_cls=schema_cls,
                fixed_fields=fixed_fields,
                parse_status="repaired",
            )
            if repaired_model is not None:
                return repaired_model, metadata_list
            error_msg = f"Initial parse error: {error_msg}; Repair error: {repair_err}"
            raw_output = f"INITIAL:\n{first_call.text}\n\nREPAIR:\n{repair_call.text}"

        # Fail safely without fabricating missing fields.
        fallback = schema_cls.model_validate(
            {
                **fixed_fields,
                "parse_status": "failed",
                "raw_output": raw_output,
                "error": error_msg,
            }
        )
        return fallback, metadata_list

    @staticmethod
    def _try_parse(
        raw_output: str,
        schema_cls: type[TModel],
        fixed_fields: dict[str, Any],
        parse_status: ParseStatus,
    ) -> tuple[TModel | None, str | None]:
        try:
            payload = extract_json_object(raw_output)
            merged = {
                **payload,
                **fixed_fields,
                "parse_status": parse_status,
                "raw_output": raw_output,
                "error": None,
            }
            return schema_cls.model_validate(merged), None
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            return None, str(exc)
