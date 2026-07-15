<div align="center">

# 🤖 PRODIGY\_GA\_01 — GPT-2 Text Generation

**Prodigy Info Tech · Generative AI Internship · Task 01**

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-5.x-FFD21E)](https://huggingface.co/docs/transformers)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-F97316?logo=gradio&logoColor=white)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-quality AI text generation application built with **GPT-2** and fine-tuned on a curated technology corpus. Features a complete training pipeline, modular inference engine, and a polished **Gradio** web interface — all following PEP 8 and modern Hugging Face best practices.

![App Screenshot](assets/README.md)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Training the Model](#-training-the-model)
- [Running the App](#-running-the-app)
- [CLI Usage](#-cli-usage)
- [Sample Prompts](#-sample-prompts)
- [Configuration](#-configuration)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🎯 Overview

This project demonstrates the complete lifecycle of a **Generative AI application**:

1. **Custom dataset creation** — a curated corpus of 35 technology-focused paragraphs covering AI, ML, NLP, software engineering, data structures, and more
2. **GPT-2 fine-tuning** — using Hugging Face's `Trainer` API with Causal Language Modelling (CLM)
3. **Modular inference** — a `GenerationPipeline` class with automatic device detection (CUDA / MPS / CPU)
4. **Interactive UI** — a Gradio web interface with real-time parameter controls

The model was fine-tuned for **5 epochs** achieving a final training loss of **2.716** (vs. 4.029 before hyperparameter correction), producing coherent, on-topic text generation from technology-related prompts.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🧠 **Model** | GPT-2 (124M parameters) via Hugging Face |
| 🔧 **Training** | CLM fine-tuning with `Trainer` + `DataCollatorForLanguageModeling` |
| 🎛️ **Gradio UI** | Prompt · Max Tokens · Temperature · Top-p · Top-k · Repetition Penalty |
| 📋 **Copy & Clear** | One-click copy to clipboard + clear button |
| ⚡ **Inference** | `GenerationPipeline` class — auto-detects CUDA / MPS / CPU |
| 🖥️ **CLI Generation** | `generate.py` for terminal-based text generation |
| 🔁 **Fallback** | Gracefully uses base GPT-2 if no fine-tuned checkpoint exists |
| 🛡️ **Error Handling** | Friendly messages for empty prompts, runtime errors, and edge cases |
| 📦 **Modular Design** | Clean separation of config, training, inference, and UI layers |
| ✅ **PEP 8** | All files pass syntax checks and follow Python style guidelines |

---

## 🛠️ Technology Stack

| Library | Version | Purpose |
|---|---|---|
| **Python** | 3.12+ | Core language |
| **PyTorch** | ≥ 2.2.0 | Deep learning framework |
| **Transformers** | ≥ 4.41.0 | GPT-2 model + tokeniser |
| **Datasets** | ≥ 2.19.0 | Dataset loading utilities |
| **Accelerate** | ≥ 0.30.0 | Training acceleration |
| **Tokenizers** | ≥ 0.19.0 | Fast BPE tokenisation |
| **Gradio** | ≥ 4.31.0 | Interactive web UI |
| **NumPy** | ≥ 1.26.0 | Numerical utilities |
| **tqdm** | ≥ 4.66.0 | Progress bars |

---

## 📁 Project Structure

```
PRODIGY_GA_01/
│
├── app.py              ← Gradio web interface (violet gradient UI)
├── train.py            ← Fine-tuning pipeline (Hugging Face Trainer)
├── generate.py         ← CLI text generation tool
├── inference.py        ← GenerationPipeline class
├── config.py           ← Centralised configuration (all hyperparameters)
│
├── dataset/
│   └── train.txt       ← 35-paragraph technology corpus (3,117 tokens)
│
├── model/
│   └── gpt2-finetuned/ ← Saved checkpoint after training (git-ignored)
│       ├── config.json
│       ├── model.safetensors
│       └── tokenizer.json
│
├── utils/
│   ├── __init__.py
│   └── preprocessing.py  ← Tokenisation, CLM block chunking, clean_text
│
├── assets/             ← Screenshots and media (add after running the app)
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## 🚀 Installation

### Prerequisites

- Python **3.12+**
- pip
- (Optional) CUDA-capable GPU for faster training · Apple Silicon MPS supported

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/PRODIGY_GA_01.git
cd PRODIGY_GA_01

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

Fine-tune GPT-2 on the included technology corpus:

```bash
# Default training (5 epochs, batch=2, lr=3e-5)
python train.py

# Custom hyperparameters
python train.py --epochs 10 --batch_size 4 --lr 2e-5

# Validate environment without training
python train.py --dry_run
```

The fine-tuned model is saved to `model/gpt2-finetuned/`.

### Training Details

| Hyperparameter | Value | Notes |
|---|---|---|
| Base model | `gpt2` | 124M parameters |
| Epochs | 5 | Optimal for this corpus size |
| Batch size | 2 (effective: 8) | Gradient accumulation × 4 |
| Learning rate | 3e-5 | AdamW with cosine decay |
| Warmup steps | 2 | ~10% of total optimizer steps |
| Block size | 128 | CLM token chunk size |
| Final loss | **2.716** | Monotonic decrease across all epochs |

> **Tip:** Training takes ~3 minutes on Apple Silicon (MPS). On a CUDA GPU, expect under 60 seconds.

---

## 🌐 Running the App

```bash
python app.py
```

Open your browser at **[http://localhost:7860](http://localhost:7860)**

```bash
# Create a public share link (via Gradio Tunneling)
python app.py --share

# Custom host and port
python app.py --host 0.0.0.0 --port 8080
```

### UI Controls

| Control | Range | Description |
|---|---|---|
| **Prompt** | — | Seed text for generation |
| **Max New Tokens** | 20 – 500 | Length of generated output |
| **Temperature** | 0.1 – 2.0 | Creativity (↓ focused · ↑ creative) |
| **Top-p** | 0.1 – 1.0 | Nucleus sampling probability mass |
| **Top-k** | 1 – 200 | Candidate tokens per generation step |
| **Repetition Penalty** | 1.0 – 2.0 | Penalises repeating phrases |
| **🚀 Generate** | — | Run inference |
| **📋 Copy Output** | — | Copy to clipboard |
| **🗑 Clear** | — | Reset all fields |

---

## 💻 CLI Usage

```bash
# Basic generation
python generate.py --prompt "Artificial intelligence is"

# Full parameter control
python generate.py \
  --prompt "The future of software engineering will" \
  --max_new_tokens 300 \
  --temperature 0.85 \
  --top_p 0.92 \
  --repetition_penalty 1.15

# Generate multiple sequences
python generate.py --prompt "Machine learning" --num_sequences 3

# List default config
python generate.py --list_configs
```

---

## 💬 Sample Prompts

Try these prompts in the app or CLI:

```
Artificial Intelligence is

Machine learning is transforming healthcare because

The future of software engineering will

StackVerse is an interactive learning platform for Data
Structures and Algorithms. It helps students

The Transformer architecture revolutionised NLP by

Python has become the language of machine learning because

Deep learning models learn representations by

Gradient descent optimises neural networks through
```

### Example Output

**Prompt:** `"Machine learning is transforming healthcare because"`

> *it enables algorithms to identify patterns in enormous quantities of clinical data that no human could analyse alone. Models trained on electronic health records can predict readmission risk, flag potential drug interactions, and surface relevant research to clinicians at the point of care, directly improving patient outcomes and reducing unnecessary interventions across healthcare systems worldwide.*

---

## ⚙️ Configuration

All settings live in [`config.py`](config.py) — the single source of truth:

```python
# Switch to a larger GPT-2 variant
BASE_MODEL_NAME = "gpt2-medium"   # or "gpt2-large"

# Adjust training
TRAIN_CONFIG = {
    "num_train_epochs": 10,
    "learning_rate": 2e-5,
    "warmup_steps": 5,
    ...
}

# Adjust generation defaults
GENERATION_CONFIG = {
    "max_new_tokens": 250,
    "temperature": 0.9,
    "repetition_penalty": 1.2,
    ...
}
```

---

## 🔮 Future Improvements

- [ ] **Streaming output** — token-by-token streaming in the Gradio UI
- [ ] **Evaluation metrics** — perplexity, BLEU, and ROUGE scores
- [ ] **Larger model** — fine-tune GPT-2 Medium (345M) or Large (774M)
- [ ] **Multi-GPU training** — `accelerate launch train.py` for distributed fine-tuning
- [ ] **LoRA / QLoRA** — parameter-efficient fine-tuning for larger base models
- [ ] **Docker support** — containerise the app for reproducible deployment
- [ ] **Hugging Face Spaces** — deploy directly to HF Spaces for public access
- [ ] **GGUF export** — quantised model for edge/on-device inference

---

## 👤 Author

**Generative AI Internship Project**  
Prodigy Info Tech · Task 01 — Text Generation with GPT-2

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<div align="center">
  <sub>Built with ❤️ using Hugging Face Transformers, PyTorch, and Gradio</sub>
</div>
