# =============================================================================
# app/gradio_app.py
# AutoLyrics — Gradio Demo UI
# Compares Baseline Whisper, LoRA fine-tuned Whisper, and LoRA + Post-Processing
# Run standalone: python app/gradio_app.py
# =============================================================================

# ---------------------------------------------------------------------------
# Standard library imports
# ---------------------------------------------------------------------------
import sys
import os
import json
import warnings
import time
import difflib
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root & src/ path injection (must happen before any local imports)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Local post-processing helper
from postprocess import clean_lyric_output  # noqa: E402  (after sys.path insert)

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import numpy as np
import torch
import torchaudio
import gradio as gr
import pandas as pd

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available():
    warnings.warn(
        "CUDA not available, running on CPU — inference will be slow.",
        RuntimeWarning,
    )

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_ID = "openai/whisper-base"
LORA_ADAPTER_CANDIDATES = [
    PROJECT_ROOT / "models" / "lora_adapter",
    PROJECT_ROOT / "models" / "lora_aug_adapter",
]
LORA_ADAPTER_DIR = next(
    (path for path in LORA_ADAPTER_CANDIDATES if path.exists()),
    LORA_ADAPTER_CANDIDATES[0],
)
MAX_NEW_TOKENS = 64

# These globals are set during startup; kept as None on failure so the UI
# can still launch and show a helpful warning message.
processor = None
forced_decoder_ids = None
model_baseline = None
model_lora = None
_models_loaded = False  # True only if both models loaded successfully
_load_error: str = ""   # Human-readable reason if loading failed

# ---------------------------------------------------------------------------
# Startup: load processor + both models once
# ---------------------------------------------------------------------------
try:
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from peft import PeftModel

    print("[startup] Loading processor...")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")

    print("[startup] Loading baseline model...")
    model_baseline = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    model_baseline.to(DEVICE)
    model_baseline.eval()

    print("[startup] Loading LoRA model...")
    _base = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    _peft = PeftModel.from_pretrained(_base, str(LORA_ADAPTER_DIR))
    model_lora = _peft.merge_and_unload()   # merge adapters for faster inference
    model_lora.to(DEVICE)
    model_lora.eval()

    _models_loaded = True
    print("[startup] Models ready.")

except Exception as _exc:
    _load_error = str(_exc)
    warnings.warn(
        f"[startup] Model loading failed — UI will still launch but inference "
        f"will return placeholder text.\nReason: {_load_error}",
        RuntimeWarning,
    )

# ---------------------------------------------------------------------------
# Load pre-computed evaluation metrics from final_comparison.json (optional)
# ---------------------------------------------------------------------------
COMPARISON_JSON = PROJECT_ROOT / "results" / "metrics" / "final_comparison.json"
if COMPARISON_JSON.exists():
    with open(COMPARISON_JSON) as _f:
        comparison_data = json.load(_f).get("systems", {})
else:
    comparison_data = {}


# =============================================================================
# Helper: word-level diff HTML
# =============================================================================

def build_diff_html(text_a: str, text_b: str) -> str:
    """
    Produces a coloured word-level diff between *text_a* (baseline) and
    *text_b* (final system).

    Colour legend
    -------------
    Green  (bold) – word appears in text_b but not text_a  →  improvement
    Red    (strike-through) – word appears in text_a but not text_b  →  regression
    Grey   – unchanged word
    """
    words_a = text_a.lower().split()
    words_b = text_b.lower().split()
    diff = list(difflib.ndiff(words_a, words_b))

    spans = []
    for token in diff:
        code = token[:2]
        word = token[2:].strip()
        if not word:
            continue  # skip empty tokens
        if code == "  ":   # unchanged
            spans.append(f'<span style="color:#aaa">{word}</span>')
        elif code == "+ ":  # in b not a → improvement in final output
            spans.append(
                f'<span style="color:#4CAF50;font-weight:bold">{word}</span>'
            )
        elif code == "- ":  # in a not b → regression
            spans.append(
                f'<span style="color:#FF5252;text-decoration:line-through">{word}</span>'
            )
        # "? " lines are ndiff internal detail lines — skip them

    body = " ".join(spans) if spans else "<em>(no tokens to compare)</em>"
    return (
        "<div style='font-family:monospace;font-size:14px;"
        "line-height:2;padding:12px;'>"
        + body
        + "</div>"
    )


# =============================================================================
# Helper: build stats DataFrame from loaded comparison data
# =============================================================================

def build_stats_df() -> pd.DataFrame:
    """
    Converts *comparison_data* (loaded from final_comparison.json) into a
    pandas DataFrame suitable for the gr.Dataframe stats footer.

    Columns: System | WER | CER | Rel. WER Reduction | Avg Latency (ms)
    """
    labels = {
        "baseline": "Baseline Whisper",
        "lora": "LoRA Whisper",
        "lora_aug": "LoRA + Augmentation",
        "lora_aug_postprocessed": "LoRA + Aug + Post-Processing",
    }
    rows = []
    for key, label in labels.items():
        entry = comparison_data.get(key, {})
        rows.append(
            {
                "System": label,
                "WER": f"{entry.get('wer', 0) * 100:.1f}%",
                "CER": f"{entry.get('cer', 0) * 100:.1f}%",
                "Rel. WER Reduction": f"{entry.get('rel_wer_reduction_pct', 0):.1f}%",
                "Avg Latency (ms)": f"{entry.get('avg_latency_ms', 0):.1f}",
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Core inference function
# =============================================================================

def transcribe(audio_path, ground_truth, progress=gr.Progress()):
    """
    Run all three transcription systems on *audio_path* and return their
    outputs together with optional WER/CER metrics and a word-level diff.

    Returns
    -------
    tuple of 7:
        baseline_text, lora_text, lora_pp_text,
        wer_baseline, wer_lora, wer_pp,
        diff_html
    """
    # ------------------------------------------------------------------
    # Guard: no audio supplied
    # ------------------------------------------------------------------
    if audio_path is None:
        gr.Warning("Please upload an audio clip.")
        return "", "", "", "—", "—", "—", "<p>No audio provided.</p>"

    # ------------------------------------------------------------------
    # Guard: models not loaded (e.g. first run before training)
    # ------------------------------------------------------------------
    if not _models_loaded:
        error_msg = f"[Model not loaded] {_load_error}" if _load_error else "[Model not loaded]"
        gr.Warning(
            "Models could not be loaded — make sure the LoRA adapter exists at "
            f"'{LORA_ADAPTER_DIR}'. Check the console for details."
        )
        return (
            error_msg,
            error_msg,
            error_msg,
            "—",
            "—",
            "—",
            "<p style='color:#FF5252'>Models not loaded — cannot run inference.</p>",
        )

    # ------------------------------------------------------------------
    # 1. Load & pre-process audio
    # ------------------------------------------------------------------
    progress(0.1, desc="Loading audio...")
    waveform, sr = torchaudio.load(audio_path)

    # Resample to 16 kHz if needed (Whisper requirement)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    # Mix to mono if stereo / multi-channel
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    audio_array = waveform.squeeze().numpy()   # shape: (T,)

    # ------------------------------------------------------------------
    # 2. Baseline inference
    # ------------------------------------------------------------------
    progress(0.3, desc="Running baseline inference...")
    with torch.no_grad():
        feats = (
            processor(audio_array, sampling_rate=16000, return_tensors="pt")
            .input_features
            .to(DEVICE)
        )
        ids = model_baseline.generate(
            feats,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        baseline_text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    # ------------------------------------------------------------------
    # 3. LoRA fine-tuned inference
    # ------------------------------------------------------------------
    progress(0.6, desc="Running LoRA inference...")
    with torch.no_grad():
        feats = (
            processor(audio_array, sampling_rate=16000, return_tensors="pt")
            .input_features
            .to(DEVICE)
        )
        ids = model_lora.generate(
            feats,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        lora_text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    # ------------------------------------------------------------------
    # 4. Post-process LoRA output
    # ------------------------------------------------------------------
    progress(0.85, desc="Post-processing...")
    lora_pp_text = clean_lyric_output(lora_text)

    # ------------------------------------------------------------------
    # 5. Compute WER / CER when ground truth is provided
    # ------------------------------------------------------------------
    wer_baseline = wer_lora = wer_pp = "—"

    if ground_truth and ground_truth.strip():
        import jiwer  # lazy import — optional dependency

        # Normalisation pipelines applied to both reference and hypothesis
        word_transform = jiwer.Compose(
            [
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.Strip(),
                jiwer.RemoveMultipleSpaces(),
                jiwer.ReduceToListOfListOfWords(),
            ]
        )
        char_transform = jiwer.Compose(
            [
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.Strip(),
                jiwer.RemoveMultipleSpaces(),
                jiwer.ReduceToListOfListOfChars(),
            ]
        )
        ref = ground_truth.strip()

        def fmt(w: float, c: float) -> str:
            return f"WER: {w * 100:.1f}%  |  CER: {c * 100:.1f}%"

        # Baseline metrics
        w = jiwer.wer(ref, baseline_text, reference_transform=word_transform, hypothesis_transform=word_transform)
        c = jiwer.cer(ref, baseline_text, reference_transform=char_transform, hypothesis_transform=char_transform)
        wer_baseline = fmt(w, c)

        # LoRA metrics
        w = jiwer.wer(ref, lora_text, reference_transform=word_transform, hypothesis_transform=word_transform)
        c = jiwer.cer(ref, lora_text, reference_transform=char_transform, hypothesis_transform=char_transform)
        wer_lora = fmt(w, c)

        # LoRA + Post-Processing metrics
        w = jiwer.wer(ref, lora_pp_text, reference_transform=word_transform, hypothesis_transform=word_transform)
        c = jiwer.cer(ref, lora_pp_text, reference_transform=char_transform, hypothesis_transform=char_transform)
        wer_pp = fmt(w, c)

    # ------------------------------------------------------------------
    # 6. Build word-level diff HTML
    # ------------------------------------------------------------------
    if ground_truth and ground_truth.strip():
        diff_html = build_diff_html(baseline_text, lora_pp_text)
    else:
        diff_html = "<p style='color:grey'>Provide ground truth to see diff.</p>"

    progress(1.0, desc="Done!")
    return baseline_text, lora_text, lora_pp_text, wer_baseline, wer_lora, wer_pp, diff_html


# =============================================================================
# Gradio UI
# =============================================================================

# Custom CSS for dark polish
CUSTOM_CSS = """
.gradio-container { font-family: 'Inter', sans-serif; }
.output-col { border: 1px solid #333; border-radius: 8px; padding: 8px; }
.diff-box { background: #1a1a1a; border-radius: 8px; padding: 12px; margin-top: 8px; }
.stats-title { font-size: 1.1em; font-weight: bold; margin-top: 16px; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=CUSTOM_CSS) as demo:

    # -----------------------------------------------------------------------
    # Header
    # -----------------------------------------------------------------------
    gr.Markdown("# 🎵 AutoLyrics — Singing Lyric Transcription Demo")
    gr.Markdown(
        "Compare **Baseline Whisper**, **LoRA fine-tuned**, and "
        "**LoRA + Post-Processing** on your audio clip."
    )

    # Show a warning banner if models failed to load at startup
    if not _models_loaded:
        gr.Markdown(
            f"> ⚠️ **Models not loaded.** Inference will return placeholder text. "
            f"Ensure the LoRA adapter exists at `{LORA_ADAPTER_DIR}`."
        )

    # -----------------------------------------------------------------------
    # Main row: input panel (left) + output panel (right)
    # -----------------------------------------------------------------------
    with gr.Row():

        # --- LEFT: inputs ---------------------------------------------------
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload audio clip",
                type="filepath",
                sources=["upload", "microphone"],
            )
            gt_input = gr.Textbox(
                label="Ground truth lyrics (optional — paste for WER/CER)",
                lines=4,
                placeholder="i found a love for me...",
            )
            run_btn = gr.Button("▶ Transcribe All", variant="primary")

        # --- RIGHT: three output columns side-by-side -----------------------
        with gr.Column(scale=2):
            with gr.Row():

                # Baseline Whisper
                with gr.Column(elem_classes="output-col"):
                    gr.Markdown("**Baseline Whisper**")
                    out_baseline = gr.Textbox(label="Transcription", lines=6)
                    out_wer_baseline = gr.Textbox(label="WER / CER", lines=1)

                # LoRA fine-tuned
                with gr.Column(elem_classes="output-col"):
                    gr.Markdown("**LoRA Whisper**")
                    out_lora = gr.Textbox(label="Transcription", lines=6)
                    out_wer_lora = gr.Textbox(label="WER / CER", lines=1)

                # LoRA + Post-Processing
                with gr.Column(elem_classes="output-col"):
                    gr.Markdown("**LoRA + Post-Processing ✨**")
                    out_pp = gr.Textbox(label="Transcription", lines=6)
                    out_wer_pp = gr.Textbox(label="WER / CER", lines=1)

    # -----------------------------------------------------------------------
    # Word-level diff section
    # -----------------------------------------------------------------------
    gr.Markdown(
        "### Word-level Diff: Baseline vs Final System",
        elem_classes="stats-title",
    )
    diff_output = gr.HTML(
        value="<p style='color:grey'>Upload audio and provide ground truth to see diff.</p>",
        elem_classes="diff-box",
    )

    # -----------------------------------------------------------------------
    # System comparison stats footer (pre-computed metrics)
    # -----------------------------------------------------------------------
    gr.Markdown("### 📊 System Comparison", elem_classes="stats-title")
    stats_df = build_stats_df()
    stats_table = gr.Dataframe(value=stats_df, interactive=False, wrap=True)

    # -----------------------------------------------------------------------
    # Wire up button → inference function
    # -----------------------------------------------------------------------
    run_btn.click(
        fn=transcribe,
        inputs=[audio_input, gt_input],
        outputs=[
            out_baseline,
            out_lora,
            out_pp,
            out_wer_baseline,
            out_wer_lora,
            out_wer_pp,
            diff_output,
        ],
    )

# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    demo.launch(share=False)
