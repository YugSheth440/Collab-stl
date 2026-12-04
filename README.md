# STL-Implementation
Implementation of See-Think-Learn (STL) Self-Training Framework for Multimodal Large Language Models

## 🛠️ Setup Instructions

To setup the environment, follow these steps:

### 1. Clone the LLaVA Repository

This STL framework builds on top of the [LLaVA](https://github.com/haotian-liu/LLaVA) codebase. First, clone the official LLaVA repo:

```sh
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA
```

### 2. Add STL Components

Place the following folders into the cloned LLaVA directory:

- `stl/` — contains the STL training logic and scripts.
- `playground/data/folder/` — contains the data files (`questions`, `answers`, etc.).
- `scripts/` — contains bash scripts for training and inference

Make sure to add the images from the [M3CoT](https://github.com/LightChen233/M3CoT) to the `playground/data/m3cot/images/` folder inside your cloned LLaVA directory.

### 3. Setup Environment

To run this project, begin by following the environment setup instructions provided in the official LLaVA repository. This includes installing required dependencies and setting up the training environment.

We provide a helper script to set up your Conda environment, project path, and CUDA paths.

Open [`scripts/start.sh`](scripts/start.sh) and configure the following:

```sh
# Activate Conda environment
source /your/conda/path/bin/activate
conda activate lava

# Navigate to the LLaVA project directory
cd /your/path/to/LLaVA

# CUDA path configuration (modify as per your installation)
export PATH=/your/cuda/path/bin:$PATH
export LD_LIBRARY_PATH=/your/cuda/path/lib64:$LD_LIBRARY_PATH

# (Optional) Weights & Biases API Key
# export WANDB_API_KEY=your_wandb_api_key_here
```
Run the script 

```sh
bash scripts/start.sh
```

All experiments were conducted on a single NVIDIA A6000 GPU (48GB VRAM) using CUDA 12.4. Further, xformers implementation is used for Lora finetuning instead of flash-attention.


### 4. Download the LLaVA-v1.5-7B Model

Download the LLaVA-v1.5-7B .zip file from the provided Google Drive link.
👉 [Download from Google Drive](https://drive.google.com/drive/folders/1hS2nfKXMhsBy8DmrMP7IytcmT-g6bI1K?usp=sharing)

Once downloaded, extract the content and place it inside the models/ folder within the LLaVA directory:

```sh
LLaVA/
├── models/
│   └── llava-v1.5-7b
```

## 🚀 Training through STL framework

This guide describes how to run the **See-Think-Learn (STL)** self-training pipeline on various domains of the **M3CoT** dataset using the `ours.sh` script.

### Domains Covered

We have conducted experiments on the following four domains from the M3CoT dataset:

- `commonsense`
- `science_natural`
- `science_social`
- `science_language`

---

### Running the STL Training Pipeline

To perform training and evaluation with the STL framework, execute the script `scripts/ours.sh` with the desired domain and maximum number of iterations.

### Script Overview

The `ours.sh` script automates the full STL process for each iteration. Internally, it sequentially runs:

1. `ours-part1.sh`: Positive sample generation  
2. `ours-neg.sh`: Negative sample generation  
3. `ours-part2.sh`: Model training and evaluation

### Usage

```bash
bash scripts/ours.sh <domain> <max_iteration>
```

- `<domain>`: One of the supported domains (`commonsense`, `science_natural`, `science_social`, `science_language`)
- `<max_iteration>`: Total number of STL iterations to perform (e.g., `5`)

### Example

To train on the `commonsense` domain for 5 STL iterations:

```bash
bash scripts/ours.sh commonsense 5
```

This will run all STL phases for 5 iterations on the specified domain.

---

## 🤝 Collaborative See-Think-Learn (C-STL) Extension

C-STL extends STL with a bounded multi-agent, evidence-based debate protocol (`Agent A` primary reasoner, `Agent B` independent reasoner & challenger, `Agent C` evidence adjudicator, and a provenance-preserving `EvidenceLedger`) before constructing STL-compatible positive and negative training sets. Original `stl/` and `scripts/` files remain untouched.

### Setup (Local / Mocked Testing)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -v
```

For real `Qwen2.5-VL-3B-Instruct` inference on a 16 GB GPU (Phase C+), install optional GPU dependencies (`pip install -e ".[gpu]"`).

### Smoke Test (Mock Backend)

Run a single mocked M3CoT example through the full debate, dataset-build, and evaluation pipeline:

```bash
python -m cstl.cli debate --config configs/cstl.yaml --input tests/fixtures/m3cot_sample.jsonl --limit 1 --output-dir outputs/smoke_mock
python -m cstl.cli build-dataset --config configs/cstl.yaml --debate-results outputs/smoke_mock/debate_results.jsonl --questions tests/fixtures/m3cot_sample.jsonl --gold-answers tests/fixtures/correct_answers_sample.json --output-dir outputs/smoke_mock
python -m cstl.cli evaluate --config configs/cstl.yaml --predictions outputs/smoke_mock/debate_results.jsonl --gold-answers tests/fixtures/correct_answers_sample.json --output outputs/smoke_mock/eval_report.json
```

### Configuration, Limitations, and Reproducibility

- **Config:** See `configs/cstl.yaml` (`mode`, `model`, `generation`, `debate`, `acceptance`, `data`, `output`).
- **Role diversity vs. model independence:** Sequential execution of one loaded checkpoint (`Qwen/Qwen2.5-VL-3B-Instruct`) with isolated role prompts provides role diversity, not independent model weights. This is recorded in `run_metadata.json` and every `CollaborativeRationale` record.
- **Uncalibrated confidence:** Model-reported confidence is an uncalibrated self-report and is disabled (`min_adjudicator_confidence: 0.0`) by default; tune acceptance thresholds on a validation split before scaling.
- **Gold-label isolation:** Gold answers are never passed to agents, the debate controller, or the adjudicator; they enter only dataset-side filtering (`PositiveRationaleBuilder`, `NegativeRationaleBuilder`) and evaluation (`cstl/evaluation/`).


