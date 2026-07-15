"""
generate.py
-----------
Command-line text generation script for PRODIGY_GA_01.

Usage:
    python generate.py --prompt "The future of AI" --max_new_tokens 200
    python generate.py --prompt "Transformers in NLP" --temperature 0.9 --top_p 0.95
    python generate.py --list_configs   # Print default generation config and exit
"""

import argparse
import logging
import sys

from inference import GenerationPipeline
from config import GENERATION_CONFIG, OUTPUT_MODEL_DIR, BASE_MODEL_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for the generate CLI."""
    parser = argparse.ArgumentParser(
        prog="generate.py",
        description="Generate text from a GPT-2 model using a text prompt.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py --prompt "Artificial intelligence will"
  python generate.py --prompt "The Transformer architecture" --max_new_tokens 300 --temperature 0.7
  python generate.py --model_dir model/gpt2-finetuned --prompt "Deep learning is"
        """,
    )

    # Model source
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help=(
            "Path to the fine-tuned model directory. "
            "Defaults to OUTPUT_MODEL_DIR from config.py, falling back to the "
            f"base '{BASE_MODEL_NAME}' model if not found."
        ),
    )

    # Generation parameters (mirroring GENERATION_CONFIG defaults)
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="The seed text prompt for generation.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=GENERATION_CONFIG["max_new_tokens"],
        help=f"Maximum new tokens to generate (default: {GENERATION_CONFIG['max_new_tokens']}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=GENERATION_CONFIG["temperature"],
        help=f"Sampling temperature (default: {GENERATION_CONFIG['temperature']}).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=GENERATION_CONFIG["top_p"],
        help=f"Nucleus sampling probability (default: {GENERATION_CONFIG['top_p']}).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=GENERATION_CONFIG["top_k"],
        help=f"Top-K sampling (default: {GENERATION_CONFIG['top_k']}).",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=GENERATION_CONFIG["repetition_penalty"],
        help=f"Repetition penalty (default: {GENERATION_CONFIG['repetition_penalty']}).",
    )
    parser.add_argument(
        "--num_sequences",
        type=int,
        default=1,
        help="Number of independent sequences to generate (default: 1).",
    )

    # Misc
    parser.add_argument(
        "--list_configs",
        action="store_true",
        help="Print the default generation configuration and exit.",
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # --list_configs: just print defaults and exit
    if args.list_configs:
        print("\n=== Default Generation Configuration ===")
        for key, value in GENERATION_CONFIG.items():
            print(f"  {key:<25} {value}")
        print()
        sys.exit(0)

    # Resolve model directory
    model_dir = args.model_dir or str(OUTPUT_MODEL_DIR)

    # Initialise pipeline (falls back to base model if fine-tuned not found)
    logger.info("Loading model from: %s", model_dir)
    pipeline = GenerationPipeline(model_dir=model_dir)

    # Build generation kwargs from CLI arguments
    gen_kwargs = {
        "max_new_tokens":     args.max_new_tokens,
        "temperature":        args.temperature,
        "top_p":              args.top_p,
        "top_k":              args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "num_return_sequences": args.num_sequences,
    }

    logger.info("Generating text for prompt: %r", args.prompt)
    outputs = pipeline.generate(prompt=args.prompt, **gen_kwargs)

    # Print results
    print("\n" + "=" * 70)
    for idx, text in enumerate(outputs, start=1):
        if args.num_sequences > 1:
            print(f"\n[Sequence {idx}]")
        print(text)
        if args.num_sequences > 1:
            print("-" * 70)
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
