"""
train.py
--------
Fine-tuning pipeline for PRODIGY_GA_01 – GPT-2 Text Generation.

This module implements a full Causal Language Modelling (CLM) fine-tuning
loop using Hugging Face's Trainer API with DataCollatorForLanguageModeling.

Workflow:
  1. Load configuration from config.py
  2. Initialise the GPT-2 tokeniser and base model
  3. Load and preprocess the training corpus via utils/preprocessing.py
  4. Wrap training with Hugging Face Trainer + TrainingArguments
  5. Save the fine-tuned model and tokeniser to OUTPUT_MODEL_DIR

Compatibility:
  - Transformers ≥ 5.0 renamed ``Trainer(tokenizer=…)`` to
    ``Trainer(processing_class=…)``.
    This module detects the installed version at runtime and uses the
    correct keyword argument automatically.

Usage:
    python train.py
    python train.py --epochs 5 --batch_size 4 --lr 3e-5
    python train.py --dry_run   # Validate environment without training
"""

import argparse
import inspect
import logging
import sys
from pathlib import Path

import transformers  # noqa: F401  – kept for __version__ logging if needed
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ---------------------------------------------------------------------------
# Transformers 5.x compat: Trainer renamed `tokenizer` → `processing_class`
# ---------------------------------------------------------------------------
_TRAINER_USES_PROCESSING_CLASS = (
    "processing_class" in inspect.signature(Trainer.__init__).parameters
)

from config import (
    BASE_MODEL_NAME,
    OUTPUT_MODEL_DIR,
    TRAIN_CONFIG,
    TRAIN_FILE,
)
from utils.preprocessing import clean_text, load_and_tokenize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Suppress noisy third-party HTTP logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build and return the training argument parser."""
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Fine-tune GPT-2 on a custom text corpus.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=TRAIN_CONFIG["num_train_epochs"],
        help=f"Number of training epochs (default: {TRAIN_CONFIG['num_train_epochs']}).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=TRAIN_CONFIG["per_device_train_batch_size"],
        help=f"Per-device batch size (default: {TRAIN_CONFIG['per_device_train_batch_size']}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=TRAIN_CONFIG["learning_rate"],
        help=f"Learning rate (default: {TRAIN_CONFIG['learning_rate']}).",
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=TRAIN_CONFIG["block_size"],
        help=f"Token block size for CLM (default: {TRAIN_CONFIG['block_size']}).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUT_MODEL_DIR),
        help=f"Directory to save the fine-tuned model (default: {OUTPUT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate environment and dataset without running training.",
    )
    return parser


# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    block_size: int,
    output_dir: Path,
    dry_run: bool = False,
) -> None:
    """
    Execute the full fine-tuning pipeline.

    Args:
        epochs:        Number of training epochs.
        batch_size:    Per-device training batch size.
        learning_rate: AdamW learning rate.
        block_size:    Token block size for CLM chunking.
        output_dir:    Directory to save the final checkpoint.
        dry_run:       If True, skip actual training (useful for CI/CD).
    """
    set_seed(TRAIN_CONFIG["seed"])

    # ------------------------------------------------------------------
    # 1. Tokeniser
    # ------------------------------------------------------------------
    logger.info("Loading tokeniser: %s", BASE_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no native pad token

    # ------------------------------------------------------------------
    # 2. Dataset
    # ------------------------------------------------------------------
    logger.info("Loading and tokenising dataset from: %s", TRAIN_FILE)
    # Apply lightweight text cleaning before tokenisation
    cleaned_text = clean_text(TRAIN_FILE.read_text(encoding="utf-8"))

    train_dataset = load_and_tokenize(
        train_file=TRAIN_FILE,
        tokenizer=tokenizer,
        block_size=block_size,
    )
    logger.info("Dataset size: %d examples", len(train_dataset))

    if dry_run:
        logger.info("--dry_run flag set. Skipping training.")
        _print_sample(tokenizer, train_dataset)
        return

    # ------------------------------------------------------------------
    # 3. Model
    # ------------------------------------------------------------------
    logger.info("Loading base model: %s", BASE_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME)

    # Resize token embeddings if the tokeniser was extended
    model.resize_token_embeddings(len(tokenizer))

    # Explicitly align pad_token_id so Transformers 5.x doesn't emit a
    # 'tokens differ from model config' warning at the start of training.
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable parameters: %s", f"{num_params:,}")

    # ------------------------------------------------------------------
    # 4. Data collator (dynamically masks labels for CLM)
    # ------------------------------------------------------------------
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM — no masked language modelling
    )

    # ------------------------------------------------------------------
    # 5. TrainingArguments
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)

    # Disable pin_memory on MPS (Apple Silicon) — unsupported by PyTorch.
    import torch as _torch
    _use_pin_memory = not _torch.backends.mps.is_available()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=TRAIN_CONFIG["gradient_accumulation_steps"],
        learning_rate=learning_rate,
        weight_decay=TRAIN_CONFIG["weight_decay"],
        warmup_steps=TRAIN_CONFIG["warmup_steps"],
        save_steps=TRAIN_CONFIG["save_steps"],
        logging_steps=TRAIN_CONFIG["logging_steps"],
        fp16=TRAIN_CONFIG["fp16"],
        dataloader_num_workers=TRAIN_CONFIG["dataloader_num_workers"],
        dataloader_pin_memory=_use_pin_memory,
        save_total_limit=2,
        load_best_model_at_end=False,
        report_to="none",
        seed=TRAIN_CONFIG["seed"],
    )

    # ------------------------------------------------------------------
    # 6. Trainer
    # ------------------------------------------------------------------
    # Build kwargs dict — use the correct parameter name for the installed
    # Transformers version (5.x → processing_class, <5.x → tokenizer).
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    if _TRAINER_USES_PROCESSING_CLASS:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    logger.info("Starting training …")
    trainer.train()

    # ------------------------------------------------------------------
    # 7. Save final checkpoint
    # ------------------------------------------------------------------
    logger.info("Saving fine-tuned model to: %s", output_dir)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Training complete. Model saved successfully.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_sample(tokenizer, dataset, n: int = 3) -> None:
    """Decode and print the first ``n`` training examples."""
    print("\n=== Sample Training Examples ===")
    for i in range(min(n, len(dataset))):
        decoded = tokenizer.decode(dataset[i]["input_ids"])
        print(f"\n[Example {i + 1}]\n{decoded[:200]} …\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        block_size=args.block_size,
        output_dir=Path(args.output_dir),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
