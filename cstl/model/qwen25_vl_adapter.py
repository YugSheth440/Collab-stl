"""16GB-conscious Qwen2.5-VL-3B-Instruct adapter (Phase C execution backend).

Uses lazy imports for torch/transformers/PIL so Phase B tests run on CPU-only
machines without GPU packages installed.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

from cstl.config import GenerationConfig, ModelConfig
from cstl.model.vlm_interface import ModelCallResult, VLMInterface
from cstl.schemas import GenerationMetadata


class CUDAOutOfMemoryActionableError(RuntimeError):
    """Raised when GPU VRAM is exhausted, with concrete 16GB mitigation steps."""


class Qwen25VLAdapter(VLMInterface):
    """Single-checkpoint sequential VLM adapter for Qwen2.5-VL-3B-Instruct."""

    def __init__(self, model_config: ModelConfig) -> None:
        self._config = model_config
        self._model = None
        self._processor = None
        self._torch = None

    @property
    def model_name(self) -> str:
        return self._config.model_name_or_path

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Qwen25VLAdapter requires GPU dependencies (`torch`, `transformers`, "
                "`accelerate`, `qwen-vl-utils`). Install extras via `pip install -e .[gpu]`."
            ) from exc

        self._torch = torch
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "auto": "auto",
        }
        torch_dtype = dtype_map[self._config.dtype]

        load_kwargs: dict[str, Any] = {
            "device_map": self._config.device,
            "revision": self._config.revision,
        }
        if self._config.load_in_4bit:
            from transformers import BitsAndBytesConfig

            compute_dtype = torch_dtype if torch_dtype != "auto" else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
            )
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        self._processor = AutoProcessor.from_pretrained(
            self._config.model_name_or_path,
            min_pixels=self._config.min_pixels,
            max_pixels=self._config.max_pixels,
            revision=self._config.revision,
        )
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self._config.model_name_or_path,
            **load_kwargs,
        )
        self._model.eval()

    def _load_image(self, image: Any) -> Any:
        from PIL import Image

        if isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            img_path = Path(str(image))
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found: {img_path}")
            with Image.open(img_path) as opened:
                img = opened.convert("RGB")

        max_dim = self._config.max_image_size
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))
        return img

    def generate(
        self,
        image: Any,
        prompt: str,
        generation_config: GenerationConfig,
        conversation_context: Sequence[dict[str, str]] | None = None,
        prompt_version: str = "",
        role_tag: str = "",
    ) -> ModelCallResult:
        self._ensure_loaded()
        assert self._torch is not None
        assert self._model is not None
        assert self._processor is not None

        torch = self._torch
        pil_image = self._load_image(image)
        messages: list[dict[str, Any]] = []
        for turn in conversation_context or []:
            messages.append({"role": turn["role"], "content": [{"type": "text", "text": turn["content"]}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        inputs = None
        generated_ids = None
        try:
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                images=[pil_image],
                padding=True,
                return_tensors="pt",
            )
            target_device = next(self._model.parameters()).device
            inputs = inputs.to(target_device)
            input_len = int(inputs["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": generation_config.max_new_tokens,
                "do_sample": generation_config.do_sample,
            }
            if generation_config.do_sample:
                gen_kwargs["temperature"] = generation_config.temperature
                gen_kwargs["top_p"] = generation_config.top_p

            with torch.inference_mode():
                generated_ids = self._model.generate(**inputs, **gen_kwargs)
                trimmed = generated_ids[:, input_len:]
                output_len = int(trimmed.shape[1])
                decoded = self._processor.batch_decode(
                    trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0].strip()

            peak_vram_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if torch.cuda.is_available()
                else None
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            return ModelCallResult(
                text=decoded,
                metadata=GenerationMetadata(
                    backend="qwen25_vl",
                    model_name=self.model_name,
                    prompt_version=prompt_version,
                    latency_ms=elapsed_ms,
                    input_tokens=input_len,
                    output_tokens=output_len,
                    peak_vram_mb=peak_vram_mb,
                ),
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise CUDAOutOfMemoryActionableError(
                "CUDA out of memory during Qwen2.5-VL inference. Try lowering "
                "`model.max_pixels` / `model.max_image_size`, reducing "
                "`generation.max_new_tokens`, or setting `model.load_in_4bit: true`."
            ) from exc
        finally:
            del inputs, generated_ids, pil_image
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
