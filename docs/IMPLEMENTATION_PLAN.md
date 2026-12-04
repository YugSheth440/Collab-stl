# C-STL Implementation Plan (`docs/IMPLEMENTATION_PLAN.md`)

**Status:** Phase A (Repository Reconnaissance & Planning)  
**Base Repository:** [`srbhcs/see-think-learn`](https://github.com/srbhcs/see-think-learn) (commit `ebd8dd9`)  
**Target Benchmark:** M3CoT (bundled question splits in `playground/data/folder/`)  
**Target Primary VLM (16 GB VRAM):** `Qwen2.5-VL-3B-Instruct` (sequential single-checkpoint role execution; model-agnostic interface so other lightweight VLMs can also plug in)  
**Execution Split:** Phases A–B locally (Windows, mocked VLM); Phases C–F on remote/cloud 16 GB GPU

---
ou
## 1. Repository & Original STL Inspection

### 1.1 Repository Nature
`srbhcs/see-think-learn` is **not a standalone VLM codebase**—it is an overlay designed to be copied into a cloned [`haotian-liu/LLaVA`](https://github.com/haotian-liu/LLaVA) repository (`README.md` lines 8–26). Specifically:
- **Present in this repo:**
  - `stl/*.py` — prompt builders, regex extractors, gold-label splitter, LLaVA SFT sample builders, merger, accuracy calculator.
  - `scripts/*.sh` — iterative bash orchestration (`start.sh`, `ours.sh`, `ours-part1.sh`, `ours-neg.sh`, `ours-part2.sh`).
  - `playground/data/folder/` — M3CoT question JSONLs and gold answer maps across four domains: `commonsense` (1,485 train / 455 test), `science_natural` (2,786 / 783), `science_social` (2,110 / 628), and `science_language` (670 / 211).
- **External (not bundled in this repo):**
  - LLaVA inference & training scripts (`llava/eval/model_vqa.py`, `llava/train/train_xformers.py`, `scripts/zero3.json`, `scripts/merge_lora_weights.py`).
  - Model weights (`models/llava-v1.5-7b`) and M3CoT images (`playground/data/m3cot/images/`).

### 1.2 Exact Original STL Pipeline & File Mapping
`scripts/ours.sh <domain> <max_iteration>` initializes `models/<domain>/ours/llava-v1.5-7b-lora-oursit0` and runs iterations `1..max_iter`:

1. **Positive Rationalization (`scripts/ours-part1.sh`):**
   - `stl/pos_prompts.py`: Formats each training question with the 3-section see-before-think prompt (`###CAPTION`, `###REASONING`, `###CONCLUSION`).
   - `llava/eval/model_vqa.py`: Runs the previous iteration's model on `pos_prompts_it{num}.jsonl`.
   - `stl/extraction.py`: Extracts `caption`, `rationale`, and `generated_choice` via regexes (`CAPTION:`, `REASONING:`, `CONCLUSION:`) with three choice-extraction methods (direct `([a-z])`, unique letter in conclusion, choice-text match in conclusion) and filters degenerate outputs (`rationale.count('0') > 50`).
   - `stl/correct_incorrect.py`: Compares `generated_choice` against `playground/data/folder/correct_answers_train.json` and splits into `correct_train_it{num}.json` and `incorrect_train_it{num}.json`.
   - `stl/pos_samples.py`: Serializes `correct_train_it{num}.json` into LLaVA SFT conversation records (`"type": "1"`).

2. **Negative Rationalization (`scripts/ours-neg.sh`):**
   - `stl/neg_prompts.py`: For each sample in `correct_train_it{num}.json`, generates one prompt per incorrect choice (`letter != correct_choice`). **Critically, it supplies `The correct choice is {correct_choice}.` in the prompt** alongside `Explain why this answer is wrong: {incorrect_choice}` and requests `###CAPTION` and `###EXPLANATION`.
   - `llava/eval/model_vqa.py`: Runs the previous iteration's model on `neg_from_correct_prompts_it{num}.jsonl`.
   - `stl/extraction_neg.py`: Extracts `caption`, `explanation`, `generated_choice` (parsed from `"The correct choice is ..."` in the prompt), and `incorrect_choice`.
   - `stl/neg_samples.py`: Converts negative extractions into LLaVA SFT conversation records (`"type": "2"`). Note that **the training prompt omits `"The correct choice is ..."`** so the fine-tuned model learns to explain why a distractor is wrong without seeing the answer hint.
   - `stl/final_training_set.py`: Concatenates and shuffles `pos_samples_train_it{num}.json` and `neg_train_samples_it{num}.json` into `training_set_it{num}.json`.

3. **Iterative Fine-Tuning & Evaluation (`scripts/ours-part2.sh`):**
   - `deepspeed llava/train/train_xformers.py`: Runs LoRA (`r=128, alpha=256`, `model_max_length=1024`, DeepSpeed ZeRO-3, `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`) on `training_set_it{num}.json`.
   - `scripts/merge_lora_weights.py`: Merges LoRA adapters into `llava-v1.5-7b` to produce `llava-v1.5-7b-lora-oursit{num}`.
   - `llava/eval/model_vqa.py` + `stl/extraction.py` + `stl/accuracy.py`: Evaluates on `formatted_questions_test_{domain}.jsonl` against `correct_answers_test.json`.

### 1.3 Observed Input/Output Schemas & Upstream Quirks
- **Question JSONL (`questions_train_{domain}.jsonl`, `questions_test_{domain}.jsonl`):**
  ```json
  {
    "question_id": "physical-commonsense-1426",
    "image": "playground/data/m3cot/images/physical-commonsense-1426.png",
    "text": "From the above clues...\nSelect the correct answer from the following choices:\n(a) ...\n(b) ...",
    "category": "Status"
  }
  ```
  - Note: Choices are embedded inside `"text"` as `(a) ...` lines rather than a separate `"choices"` list. (`stl/pos_samples.py` safely falls back to `[]` when `"choices"` is absent.)
- **Gold Answers (`correct_answers_train.json`, `correct_answers_test.json`):**
  - JSON dict mapping string `question_id` -> lowercase parenthesized letter, e.g. `"physical-commonsense-1426": "(c)"`.
- **VQA Raw Output JSONL (`model_vqa.py`):**
  - JSONL lines with at least `question_id`, `prompt`, `text`.
- **Extracted Positive JSON (`extracted_*.json`, `correct_*.json`):**
  - JSON array of `{"question_id", "caption", "rationale", "generated_choice"}`.
- **Extracted Negative JSON (`extracted_train_neg_it*.jsonl`):**
  - JSON array of `{"question_id", "caption", "explanation", "generated_choice", "incorrect_choice"}`.
  - **Upstream quirk:** `scripts/ours-neg.sh` passes `-e ...jsonl`, but `stl/extraction_neg.py` writes a JSON array via `json.dump()` and `stl/neg_samples.py` reads it via `json.load()`. C-STL's STL compatibility serializer must match this exact JSON array format when interoperability with `stl/neg_samples.py` is tested.
- **LLaVA Training Set JSON (`training_set_it{num}.json`):**
  - JSON array of `{"id": str|int, "image": str, "conversations": [{"from": "human", "value": "<image>\n..."}, {"from": "gpt", "value": "..."}], "type": "1" | "2"}`.

---

## 2. Design Principles for C-STL

1. **Preserve Original STL Untouched:** Do not alter existing behavior in `stl/` or `scripts/`. Keep `original_stl` runnable as a baseline mode.
2. **Strict Gold-Label Isolation:**
   - Agent A, Agent B, EvidenceLedger, DebateController, and Agent C (Adjudicator) receive **only** `question_id`, `image` (or image handle/path), `question_text`, parsed `choices`, and `category`.
   - `correct_answers_*.json` is accessed **only** inside `rationale/positive_builder.py` (eligibility check), `rationale/negative_builder.py` (negative rationalization target selection), and `evaluation/`.
3. **Role Diversity vs. Model Independence:**
   - On a 16 GB GPU, one loaded checkpoint (`Qwen2.5-VL-3B-Instruct` by default) is invoked sequentially across Agent A, Agent B, and Agent C with distinct prompts and isolated message histories.
   - All docs and run logs will explicitly mark this as **role diversity (same base checkpoint)** rather than independent model weights, while the `VLMInterface` abstraction allows plugging in distinct checkpoints later.
4. **Apples-to-Apples Baselines:**
   - Support running `original_stl`, `multi_agent_no_debate`, `cstl_debate` (plus optional `cstl_no_adjudicator` and `cstl_majority_vote`) on the same model (`Qwen2.5-VL-3B-Instruct`) and identical M3CoT splits.
5. **Dual Training-Format Output:**
   - Emit STL-canonical LLaVA conversation JSON (`training_set_it{num}.json`, verified compatible with `stl/final_training_set.py` and `stl/pos_samples.py`/`stl/neg_samples.py` schemas) **and** support a lightweight Qwen2.5-VL SFT/QLoRA adapter for Phase F on 16 GB VRAM.

---

## 3. Target Architecture & File Plan

All new code lives under `cstl/`, `configs/`, `tests/`, and `docs/` without modifying `stl/` or `scripts/`:

```text
see-think-learn/
  stl/                         # Preserved untouched
  scripts/                     # Preserved untouched
  playground/data/folder/      # Preserved untouched
  configs/
    cstl.yaml                  # Default C-STL config (model, generation, debate, thresholds)
  cstl/
    __init__.py
    config.py                  # YAML + CLI override config loader (Pydantic)
    schemas.py                 # Pydantic schemas for samples, agent turns, ledger, adjudication, rationales
    prompts/
      __init__.py
      registry.py              # Versioned prompt templates (STL pos/neg, Agent A, Agent B challenge, revision, Agent C)
    model/
      __init__.py
      vlm_interface.py         # Abstract VLMInterface + GenerationConfig + ModelOutput metadata
      mock_vlm.py              # Deterministic mock VLM for Phase B & unit tests
      qwen25_vl_adapter.py     # Qwen2.5-VL-3B-Instruct sequential 16GB-safe adapter (Phase C)
    agents/
      __init__.py
      base_agent.py            # Role wrapper + JSON parsing + single controlled repair re-prompt
      reasoning_agent.py       # Agent A (independent observation/inference + initial & revised)
      challenger_agent.py      # Agent B (independent first pass, then evidence-based challenge & revision)
      adjudicator_agent.py     # Agent C (evidence evaluation: accepted / rejected / uncertain)
    debate/
      __init__.py
      evidence_ledger.py       # Provenance-preserving ledger (visual_facts, disputed, unsupported, alternatives, unresolved)
      debate_controller.py     # Bounded Round 0 -> Round 1 -> Round 2 -> Adjudication + baseline modes
      termination.py           # Max-round and early-stop rules
    rationale/
      __init__.py
      collaborative_generator.py  # Orchestrates debate mode -> CollaborativeRationale records
      quality_filter.py           # Configurable acceptance/evidence rules (non-uncertain, non-empty, min evidence)
      positive_builder.py         # Gold-match gating + STL-compatible positive rationale records
      negative_builder.py         # STL-preserving negative rationalization (with optional debate evidence grounding)
    data/
      __init__.py
      dataset_adapter.py       # Loads M3CoT JSONL + choice parsing + gold-answer separation
      serializers.py           # Atomic JSONL writers, run metadata, STL-format JSON exporters
    evaluation/
      __init__.py
      accuracy.py              # Overall & per-domain/category accuracy
      debate_metrics.py        # Correction rate, debate-induced error rate, abstention/accepted rate
      rationale_metrics.py     # Groundedness / unsupported-claim & schema compliance metrics
      cost_metrics.py          # Latency, token counts, peak VRAM logging
    training/                  # Phase F: Qwen2.5-VL 16GB QLoRA/LoRA trainer + STL dataset loader
    cli.py                     # Subcommands: debate, generate, build-dataset, evaluate
  tests/
    fixtures/
      m3cot_sample.jsonl       # Small fixture matching playground/data/folder schema
      correct_answers_sample.json
    test_schemas_and_parsing.py
    test_gold_isolation.py
    test_debate_protocol.py
    test_stl_compatibility.py
    test_end_to_end_mock.py
  docs/
    IMPLEMENTATION_PLAN.md     # This plan
  pyproject.toml               # Package metadata & minimal dependencies (pydantic, pyyaml, pytest)
```

---

## 4. 16 GB VRAM Risks & Mitigations

The original STL codebase ran on an NVIDIA A6000 (48 GB VRAM) using `llava-v1.5-7b`, LoRA `r=128, alpha=256`, DeepSpeed ZeRO-3, and `bf16=False`. Moving to a **single 16 GB GPU** with `Qwen2.5-VL-3B-Instruct` introduces five specific memory risks:

1. **Dynamic Vision Token Explosion (`Qwen2.5-VL`):** High-resolution M3CoT images can generate thousands of visual tokens, spiking attention & KV-cache memory.
   - *Mitigation:* Enforce explicit `min_pixels` / `max_pixels` (and optional max edge resize) in config and processor initialization.
2. **Multi-Turn Context Accumulation Across Debate Rounds:** Keeping full image + multi-agent transcript in one session can exceed 16 GB.
   - *Mitigation:* Run each role turn with a fresh, minimal context containing only the image and the structured text needed for that step; pass compact JSON summaries rather than raw transcripts where possible; bound `max_new_tokens`.
3. **Loading Multiple Models or Retained Tensors:** Loading 3 VLMs or retaining `logits`/image tensors across calls will OOM.
   - *Mitigation:* Load `Qwen2.5-VL-3B-Instruct` and its processor **once** per run, wrap all generation in `torch.inference_mode()`, explicitly move/release per-sample tensors, and catch `torch.cuda.OutOfMemoryError` with actionable diagnostics (image size, `max_new_tokens`, current VRAM).
4. **Fine-Tuning (`Phase F`) on 16 GB:** `llava/train/train_xformers.py` + `r=128` + `model_max_length=1024` + `bf16=False` (fp32) is unsafe for 16 GB.
   - *Mitigation:* For Qwen2.5-VL-3B-Instruct in Phase F, use `bf16` or 4-bit QLoRA (`bitsandbytes` NF4), `gradient_checkpointing=True`, `per_device_train_batch_size=1` with gradient accumulation, conservative LoRA rank (e.g., `r=16` or `r=32`), and measure peak VRAM empirically on a 5–20 sample smoke run before scaling.
5. **Structured JSON Parsing Overhead / Re-Prompting:** Long verbose outputs risk truncation (`max_new_tokens`), breaking JSON.
   - *Mitigation:* Keep prompt schemas concise, allow **at most one** controlled repair re-prompt on JSON parse failure, and log failures rather than hanging or fabricating fields.

---

## 5. Phased Execution Plan

### Phase A — Repository Reconnaissance (Current Phase)
- [x] Clone `srbhcs/see-think-learn` and inspect all scripts, prompts, and M3CoT schemas.
- [x] Write `docs/IMPLEMENTATION_PLAN.md` and report findings + VRAM risks for review.

### Phase B — Mocked End-to-End Prototype (Local)
- Implement `pyproject.toml`, `configs/cstl.yaml`, `cstl/config.py`, `cstl/schemas.py`, `cstl/prompts/registry.py`.
- Implement `VLMInterface`, `MockVLM`, `AgentA`, `AgentB`, `AgentC`, `EvidenceLedger`, `DebateController` (with `original_stl`, `multi_agent_no_debate`, `cstl_debate`, `cstl_no_adjudicator`, `cstl_majority_vote`), and `cli.py`.
- Implement `tests/` covering all 14 unit/integration requirements (isolation, independence, challenge specificity, bounded rounds, retention, `uncertain`, non-majority adjudication, malformed JSON recovery, determinism, STL schema compatibility).
- Run a 1-example + multi-example mocked smoke test writing atomic JSONL + run metadata.

### Phase C — Real VLM Inference (16 GB GPU)
- Implement `cstl/model/qwen25_vl_adapter.py` with `torch.inference_mode()`, single-load reuse, pixel caps, VRAM logging, and CUDA OOM handling.
- Download/mount a small M3CoT image subset (5–20 examples), verify peak VRAM on 16 GB GPU, and manually inspect raw agent JSON, challenges, revisions, and adjudications.

### Phase D — STL Dataset Integration
- Implement `cstl/rationale/` (`positive_builder.py`, `negative_builder.py`, `quality_filter.py`) and `cstl/data/serializers.py`.
- Verify generated `pos_samples_*.json`, `neg_train_samples_*.json`, and `training_set_*.json` pass existing `stl/final_training_set.py` and match `stl/pos_samples.py` / `stl/neg_samples.py` expectations.

### Phase E — Baseline Evaluation
- Run `original_stl`, `multi_agent_no_debate`, and `cstl_debate` on the exact same M3CoT validation subset using `Qwen2.5-VL-3B-Instruct`.
- Export metrics (`accuracy`, `correction_rate`, `debate_induced_error_rate`, `abstention_rate`, `accepted_rate`, latency, tokens, peak VRAM) and inspect error/correction cases.

### Phase F — Controlled Fine-Tuning Integration
- Implement lightweight 16 GB LoRA/QLoRA fine-tuning wrapper for `Qwen2.5-VL-3B-Instruct` (using STL-compatible positive/negative rationale datasets without requiring LLaVA or DeepSpeed ZeRO-3).
- Run a small matched-budget comparison (Iteration 1: `original_stl` vs. `cstl_debate`) before any larger experiments.

---

## 6. Open Compatibility Notes & Risks to Confirm Before Phase B
1. **Local Environment Setup:** Create a repo-local `.venv` (e.g., `pydantic`, `pyyaml`, `pytest`, `pillow`) for Phase B tests; keep heavy GPU packages (`torch`, `transformers`, `peft`, `accelerate`, `qwen-vl-utils`, `bitsandbytes`) optional extras for the 16 GB GPU environment.
2. **Baseline STL Prompt on Qwen2.5-VL:** `original_stl` mode will use the verbatim prompt templates from `stl/pos_prompts.py` and `stl/neg_prompts.py` and the extraction logic from `stl/extraction.py` / `stl/extraction_neg.py`, while routing inference through `VLMInterface` so `Qwen2.5-VL-3B-Instruct` can execute both `original_stl` and `cstl_debate` under identical conditions.
3. **Negative Rationale Enhancement:** In `cstl_debate`, negative rationalization will preserve STL's prompt/output format (`CAPTION` + `EXPLANATION`, `"type": "2"`), optionally grounding the prompt with verified `visual_facts` / `alternative_hypotheses` from the debate ledger without leaking debate metadata into training targets.
