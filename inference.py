"""
inference.py
------------
Inference pipeline for PRODIGY_GA_01 – GPT-2 Text Generation.

Provides the ``GenerationPipeline`` class which:
  - Loads a fine-tuned (or base) GPT-2 model and its tokeniser
  - Runs text generation with configurable sampling parameters
  - Returns decoded output strings stripped of the original prompt
  - Falls back gracefully to the base GPT-2 model when no fine-tuned
    checkpoint is found
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from config import BASE_MODEL_NAME, GENERATION_CONFIG, OUTPUT_MODEL_DIR

logger = logging.getLogger(__name__)


class GenerationPipeline:
    """
    High-level text generation pipeline wrapping a GPT-2 model.

    Args:
        model_dir: Directory that contains a fine-tuned model checkpoint.
                   If the directory doesn't exist or is empty, the pipeline
                   falls back to the base ``BASE_MODEL_NAME`` model.
        device:    PyTorch device string (e.g. "cpu", "cuda", "mps").
                   Detected automatically when set to ``None`` (default).
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else OUTPUT_MODEL_DIR
        self.device = device or self._detect_device()
        self.model_name = self._resolve_model_name()

        logger.info("Initialising GenerationPipeline (device=%s)", self.device)
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = GENERATION_CONFIG["max_new_tokens"],
        temperature: float = GENERATION_CONFIG["temperature"],
        top_p: float = GENERATION_CONFIG["top_p"],
        top_k: int = GENERATION_CONFIG["top_k"],
        repetition_penalty: float = GENERATION_CONFIG["repetition_penalty"],
        num_return_sequences: int = GENERATION_CONFIG["num_return_sequences"],
    ) -> List[str]:
        """
        Generate text continuations from the given prompt.

        Args:
            prompt:               Seed text for generation.
            max_new_tokens:       Number of new tokens to generate.
            temperature:          Sampling temperature (higher → more random).
            top_p:                Nucleus sampling probability mass.
            top_k:                Top-K sampling cutoff.
            repetition_penalty:   Penalty for repeating tokens (>1 discourages).
            num_return_sequences: Number of independent completions to return.

        Returns:
            A list of generated text strings (prompt stripped).

        Raises:
            ValueError: If ``prompt`` is empty.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        # Encode the prompt
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        prompt_length = inputs["input_ids"].shape[1]

        # Build generation config at call time so sliders in the UI
        # always take effect immediately without re-instantiating the class.
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            num_return_sequences=num_return_sequences,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        logger.debug(
            "Generating %d sequence(s), max_new_tokens=%d, T=%.2f",
            num_return_sequences,
            max_new_tokens,
            temperature,
        )

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                generation_config=gen_config,
            )

        # Decode and strip the prompt prefix from each sequence
        results: List[str] = []
        for seq in output_ids:
            new_tokens = seq[prompt_length:]
            decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            results.append(decoded.strip())

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_device() -> str:
        """Return the best available PyTorch device."""
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_model_name(self) -> str:
        """
        Return the fine-tuned model path if it exists, otherwise the base
        Hugging Face model identifier.
        """
        config_file = self.model_dir / "config.json"
        if config_file.exists():
            logger.info("Fine-tuned checkpoint found: %s", self.model_dir)
            return str(self.model_dir)
        logger.warning(
            "Fine-tuned model not found at '%s'. "
            "Falling back to base model '%s'.",
            self.model_dir,
            BASE_MODEL_NAME,
        )
        return BASE_MODEL_NAME

    def _load_tokenizer(self) -> AutoTokenizer:
        """Load and configure the GPT-2 tokeniser."""
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # GPT-2 has no native pad token — use EOS token instead
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _load_model(self) -> AutoModelForCausalLM:
        """Load the causal language model and move it to the target device."""
        model = AutoModelForCausalLM.from_pretrained(self.model_name)
        model.to(self.device)
        model.eval()
        return model
