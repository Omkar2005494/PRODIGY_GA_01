"""
utils/preprocessing.py
-----------------------
Text preprocessing utilities for GPT-2 fine-tuning.

Responsibilities:
  - Load raw text from train.txt
  - Tokenise text using the GPT-2 tokeniser
  - Chunk tokenised sequences into fixed-size blocks for Causal Language
    Modelling (CLM) training
  - Return a HuggingFace Dataset ready for the Trainer API
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List

from datasets import Dataset
from transformers import PreTrainedTokenizerFast
from transformers import logging as hf_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_tokenize(
    train_file: Path,
    tokenizer: PreTrainedTokenizerFast,
    block_size: int = 128,
) -> Dataset:
    """
    Load a plain-text file, tokenise it, and return a chunked HuggingFace
    Dataset suitable for CLM training.

    Args:
        train_file:  Path to the raw text file (one document per line or
                     free-form paragraphs).
        tokenizer:   A fully initialised GPT-2 tokeniser with `pad_token`
                     already set.
        block_size:  Number of tokens per training example.

    Returns:
        A ``datasets.Dataset`` with a single ``"input_ids"`` column, where
        every row has exactly ``block_size`` tokens.

    Raises:
        FileNotFoundError: If ``train_file`` does not exist.
        ValueError:        If the file is empty after stripping whitespace.
    """
    if not train_file.exists():
        raise FileNotFoundError(f"Training file not found: {train_file}")

    raw_text = train_file.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Training file is empty: {train_file}")

    logger.info("Tokenising %s …", train_file)

    # Tokenise the entire corpus in one pass.
    # We temporarily silence the "sequence length > model_max_length" warning
    # because we are about to chunk the tokens ourselves — each resulting
    # block of `block_size` tokens is well within GPT-2's 1024-token limit.
    _prev_level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    token_ids: List[int] = tokenizer.encode(
        raw_text,
        add_special_tokens=False,   # No EOS mid-corpus
    )
    hf_logging.set_verbosity(_prev_level)
    logger.info("Total tokens in corpus: %d", len(token_ids))

    # Split into non-overlapping blocks of exactly `block_size` tokens
    chunks = _chunk_token_ids(token_ids, block_size)
    logger.info(
        "Created %d training blocks of size %d tokens.", len(chunks), block_size
    )

    dataset = Dataset.from_dict({"input_ids": chunks})
    return dataset


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _chunk_token_ids(
    token_ids: List[int], block_size: int
) -> List[List[int]]:
    """
    Split a flat list of token IDs into non-overlapping blocks.

    Any trailing tokens that don't fill a complete block are discarded to
    ensure every training example has the same length.

    Args:
        token_ids:  Flat list of integer token IDs.
        block_size: Number of tokens per block.

    Returns:
        List of fixed-length token-ID lists.
    """
    total_tokens = len(token_ids)
    # Compute the number of complete blocks
    num_blocks = total_tokens // block_size
    chunks: List[List[int]] = [
        token_ids[i * block_size : (i + 1) * block_size]
        for i in range(num_blocks)
    ]
    discarded = total_tokens - num_blocks * block_size
    if discarded:
        logger.debug(
            "Discarded %d trailing tokens that did not fill a complete block.",
            discarded,
        )
    return chunks


def clean_text(text: str) -> str:
    """
    Lightweight text cleaning applied before tokenisation.

    Currently:
      - Collapses multiple consecutive blank lines into a single blank line
      - Strips leading/trailing whitespace from each line

    Args:
        text: Raw input string.

    Returns:
        Cleaned string.
    """
    lines = text.splitlines()
    cleaned_lines: List[str] = []
    prev_blank = False
    for line in lines:
        stripped = line.strip()
        is_blank = stripped == ""
        if is_blank and prev_blank:
            continue  # skip consecutive blank lines
        cleaned_lines.append(stripped)
        prev_blank = is_blank
    return "\n".join(cleaned_lines)
