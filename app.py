"""
app.py
------
Gradio web interface for PRODIGY_GA_01 – GPT-2 Text Generation.

Features:
  - Prompt text area with character counter
  - Max New Tokens slider
  - Temperature slider
  - Top-p (nucleus) slider
  - Top-k slider
  - Repetition Penalty slider
  - Generate button with loading spinner
  - Copy Output and Clear buttons
  - Model status badge (fine-tuned vs. base)
  - Full error handling with user-friendly messages

Run:
    python app.py
    python app.py --share          # Create a public Gradio link
    python app.py --port 8080      # Custom port
"""

import argparse
import logging
from pathlib import Path

import gradio as gr

from config import GENERATION_CONFIG, GRADIO_CONFIG, OUTPUT_MODEL_DIR
from inference import GenerationPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Initialise the pipeline once at startup (heavy operation)
# ---------------------------------------------------------------------------
logger.info("Loading model pipeline …")
_pipeline = GenerationPipeline()
_model_label = (
    "✅ Fine-tuned GPT-2"
    if (OUTPUT_MODEL_DIR / "config.json").exists()
    else "⚠️ Base GPT-2 (not yet fine-tuned)"
)
logger.info("Pipeline ready. Model: %s", _model_label)


# ---------------------------------------------------------------------------
# Generation callback
# ---------------------------------------------------------------------------

def generate_text(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> str:
    """
    Gradio event handler – called when the user clicks Generate.

    Args:
        prompt:            User-provided seed text.
        max_new_tokens:    Maximum tokens to generate.
        temperature:       Sampling temperature.
        top_p:             Nucleus sampling probability.
        top_k:             Top-K sampling cutoff.
        repetition_penalty Penalty for repeating ngrams.

    Returns:
        Generated text string, or a formatted error message.
    """
    if not prompt or not prompt.strip():
        return "⚠️  Please enter a prompt before generating."

    try:
        outputs = _pipeline.generate(
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            num_return_sequences=1,
        )
        return outputs[0] if outputs else "No output generated. Try a different prompt."

    except ValueError as exc:
        logger.warning("ValueError during generation: %s", exc)
        return f"⚠️  Input Error: {exc}"
    except RuntimeError as exc:
        logger.error("RuntimeError during generation: %s", exc)
        return f"❌  Runtime Error: {exc}\n\nTry reducing Max New Tokens or restarting the app."
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Unexpected error during generation.")
        return f"❌  Unexpected Error: {exc}"


# ---------------------------------------------------------------------------
# Gradio UI definition
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
/* ── Global ── */
body {font-family: 'Inter', sans-serif;}

/* ── Header ── */
#app-header {
    text-align: center;
    padding: 1.5rem 0 0.5rem;
}
#app-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}
#app-header p {
    color: #9ca3af;
    font-size: 1rem;
    margin-top: 0;
}

/* ── Model badge ── */
#model-status {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.12);
    color: #818cf8;
    border: 1px solid rgba(99, 102, 241, 0.3);
    margin-bottom: 1.5rem;
}

/* ── Buttons ── */
#btn-generate {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.04em !important;
    transition: opacity 0.2s ease, transform 0.1s ease !important;
}
#btn-generate:hover {opacity: 0.88 !important; transform: translateY(-1px);}
#btn-generate:active {transform: translateY(0);}

#btn-clear {
    font-weight: 600 !important;
}

/* ── Sliders ── */
.gradio-slider input[type=range]::-webkit-slider-thumb {
    background: #6366f1;
}

/* ── Footer ── */
#app-footer {
    text-align: center;
    color: #6b7280;
    font-size: 0.8rem;
    padding: 1.5rem 0 0.5rem;
    border-top: 1px solid rgba(255,255,255,0.06);
    margin-top: 2rem;
}
"""

# Store theme and CSS at module level so build_ui() and main() can both access them.
_THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="purple",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)


def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks UI."""
    # Gradio 6.x: theme and css are passed to launch(), not Blocks().
    with gr.Blocks(
        title="PRODIGY_GA_01 – GPT-2 Text Generation",
    ) as demo:

        # ── Header ──────────────────────────────────────────────────────
        with gr.Column(elem_id="app-header"):
            gr.HTML("""
                <h1>🤖 GPT-2 Text Generation</h1>
                <p>Fine-tuned language model · PRODIGY INFO TECH · Generative AI Internship · Task 01</p>
            """)
            gr.HTML(f'<div id="model-status">{_model_label}</div>')

        # ── Main layout (two columns) ────────────────────────────────────
        with gr.Row(equal_height=False):

            # Left column – inputs
            with gr.Column(scale=1):
                gr.Markdown("### ✏️ Prompt")
                prompt_box = gr.Textbox(
                    label="Enter your seed text",
                    placeholder="e.g. Artificial intelligence is transforming …",
                    lines=6,
                    max_lines=12,
                    elem_id="prompt-box",
                )

                gr.Markdown("### ⚙️ Generation Parameters")

                max_tokens = gr.Slider(
                    label="Max New Tokens",
                    minimum=20,
                    maximum=500,
                    step=10,
                    value=GENERATION_CONFIG["max_new_tokens"],
                    info="Maximum number of tokens to generate.",
                )
                temperature = gr.Slider(
                    label="Temperature",
                    minimum=0.1,
                    maximum=2.0,
                    step=0.05,
                    value=GENERATION_CONFIG["temperature"],
                    info="Higher = more creative, lower = more focused.",
                )
                top_p = gr.Slider(
                    label="Top-p (Nucleus Sampling)",
                    minimum=0.1,
                    maximum=1.0,
                    step=0.05,
                    value=GENERATION_CONFIG["top_p"],
                    info="Probability mass to consider at each step.",
                )
                top_k = gr.Slider(
                    label="Top-k",
                    minimum=1,
                    maximum=200,
                    step=1,
                    value=GENERATION_CONFIG["top_k"],
                    info="Number of highest-probability tokens to keep.",
                )
                rep_penalty = gr.Slider(
                    label="Repetition Penalty",
                    minimum=1.0,
                    maximum=2.0,
                    step=0.05,
                    value=GENERATION_CONFIG["repetition_penalty"],
                    info="Values >1 discourage token repetition.",
                )

                with gr.Row():
                    btn_generate = gr.Button(
                        "🚀 Generate",
                        variant="primary",
                        elem_id="btn-generate",
                        scale=3,
                    )
                    btn_clear = gr.Button(
                        "🗑 Clear",
                        variant="secondary",
                        elem_id="btn-clear",
                        scale=1,
                    )

            # Right column – output
            with gr.Column(scale=1):
                gr.Markdown("### 📄 Generated Text")
                output_box = gr.Textbox(
                    label="Model output",
                    lines=18,
                    max_lines=30,
                    interactive=False,
                    placeholder="Generated text will appear here …",
                    elem_id="output-box",
                )
                # Gradio 6.x: copy functionality via dedicated CopyButton
                copy_btn = gr.Button(
                    "📋 Copy Output",
                    variant="secondary",
                    size="sm",
                    elem_id="btn-copy",
                )

                with gr.Accordion("ℹ️ How to use", open=False):
                    gr.Markdown(
                        """
                        1. **Enter a prompt** in the text box on the left.
                        2. **Adjust sliders** to control the generation style.
                        3. Click **Generate** to produce a text continuation.
                        4. Use the **copy icon** to copy the output to clipboard.
                        5. Click **Clear** to reset both fields.

                        **Tips:**
                        - Lower *Temperature* (≈0.5) → more deterministic and focused text.
                        - Higher *Temperature* (≈1.2) → more diverse and creative output.
                        - Increase *Max New Tokens* for longer passages.
                        - *Repetition Penalty* > 1.2 reduces repetitive loops.
                        """
                    )

        # ── Footer ──────────────────────────────────────────────────────
        gr.HTML("""
            <div id="app-footer">
                PRODIGY_GA_01 · Built with Hugging Face Transformers &amp; Gradio ·
                Prodigy Info Tech Generative AI Internship
            </div>
        """)

        # ── Event wiring ─────────────────────────────────────────────────
        inputs  = [prompt_box, max_tokens, temperature, top_p, top_k, rep_penalty]
        outputs = [output_box]

        btn_generate.click(
            fn=generate_text,
            inputs=inputs,
            outputs=outputs,
            api_name="generate",
        )

        # Allow Shift+Enter to trigger generation from the prompt box
        prompt_box.submit(
            fn=generate_text,
            inputs=inputs,
            outputs=outputs,
        )

        btn_clear.click(
            fn=lambda: ("", ""),
            inputs=[],
            outputs=[prompt_box, output_box],
        )

        # Copy button: reads output_box and writes it back (triggers browser copy
        # via a hidden input trick). In Gradio 6.x we use JS copy via a Button.
        copy_btn.click(
            fn=lambda text: text,
            inputs=[output_box],
            outputs=[output_box],
            js="(text) => { navigator.clipboard.writeText(text); return text; }",
        )

    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.py",
        description="Launch the PRODIGY_GA_01 Gradio web interface.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=GRADIO_CONFIG["server_port"],
        help=f"Server port (default: {GRADIO_CONFIG['server_port']}).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=GRADIO_CONFIG["server_name"],
        help=f"Server host (default: {GRADIO_CONFIG['server_name']}).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    demo = build_ui()
    # Gradio 6.x: pass theme and css to launch(), not to Blocks()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=_THEME,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
