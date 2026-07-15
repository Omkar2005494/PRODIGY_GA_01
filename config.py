"""
config.py
---------
Central configuration for PRODIGY_GA_01 – GPT-2 Text Generation.

All hyperparameters, file paths, and model settings are defined here so that
every other module can import from a single source of truth.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (resolved relative to this file so imports work from anywhere)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_DIR  = ROOT_DIR / "dataset"
TRAIN_FILE   = DATASET_DIR / "train.txt"
MODEL_DIR    = ROOT_DIR / "model"
ASSETS_DIR   = ROOT_DIR / "assets"

# The fine-tuned model is saved here after training
OUTPUT_MODEL_DIR = MODEL_DIR / "gpt2-finetuned"

# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------
BASE_MODEL_NAME = "gpt2"          # Options: "gpt2", "gpt2-medium", "gpt2-large"

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
# NOTE: These values are calibrated for the expanded dataset (35 paragraphs,
# ~3,100 tokens → 24 training blocks of 128 tokens).
#
# Key corrections vs. original config:
#  - warmup_steps: 50 → 2   (50 exceeded total optimizer steps; LR never left warmup)
#  - num_train_epochs: 3 → 5 (more passes over the small corpus for better convergence)
#  - learning_rate: 5e-5 → 3e-5 (slightly lower for smoother convergence with warmup=2)
#  - logging_steps: 10 → 3  (fires within every epoch; 10 > steps_per_epoch of 6)
#  - save_steps: 100 → 50   (ensures at least one mid-run checkpoint is saved)
TRAIN_CONFIG = {
    "num_train_epochs":            5,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,      # Effective batch = 2 × 4 = 8
    "learning_rate":               3e-5,
    "weight_decay":                0.01,
    "warmup_steps":                2,      # ~10% of 15 total optimizer steps
    "save_steps":                  50,
    "logging_steps":               3,
    "fp16":                        False,  # Set True if CUDA GPU with fp16 support
    "dataloader_num_workers":      0,
    "block_size":                  128,    # Token block size for CLM
    "seed":                        42,
}

# ---------------------------------------------------------------------------
# Generation defaults (used by inference.py and app.py)
# ---------------------------------------------------------------------------
GENERATION_CONFIG = {
    "max_new_tokens":       200,
    "temperature":          0.85,   # Slightly higher for more creative outputs
    "top_p":                0.92,
    "top_k":                50,
    "repetition_penalty":   1.15,   # Slightly stronger penalty reduces loops
    "do_sample":            True,
    "num_return_sequences": 1,
}

# ---------------------------------------------------------------------------
# Gradio UI settings
# ---------------------------------------------------------------------------
GRADIO_CONFIG = {
    "server_name": "0.0.0.0",
    "server_port": 7860,
    "share":       False,
    "theme":       "soft",
}
