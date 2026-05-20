"""
error_analysis.py
=================
Perform detailed error analysis comparing baseline vs lora_aug_postprocessed.
Generates:
  - results/error_examples/error_examples.csv   (per-error examples)
  - results/plots/wer_comparison.png             (grouped bar: WER & CER across 4 systems)
  - results/plots/error_breakdown.png            (stacked bar: error-type counts for 2 systems)
  - Rich terminal summary table of final metrics
"""

import os
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import jiwer
from rich.console import Console
from rich.table import Table

# ---------------------------------------------------------------------------
# Project root is two levels up from this script (src/ -> Autolyrics/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------------
BASELINE_PRED_PATH = PROJECT_ROOT / "results" / "predictions" / "baseline_predictions.csv"
LORA_AUG_PP_PRED_PATH = PROJECT_ROOT / "results" / "predictions" / "lora_aug_postprocessed_predictions.csv"
FINAL_COMPARISON_PATH = PROJECT_ROOT / "results" / "metrics" / "final_comparison.json"

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
ERROR_EXAMPLES_DIR = PROJECT_ROOT / "results" / "error_examples"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
ERROR_EXAMPLES_CSV = ERROR_EXAMPLES_DIR / "error_examples.csv"
WER_COMPARISON_PNG = PLOTS_DIR / "wer_comparison.png"
ERROR_BREAKDOWN_PNG = PLOTS_DIR / "error_breakdown.png"

# ---------------------------------------------------------------------------
# jiwer text transforms (lowercase, strip punctuation/whitespace)
# ---------------------------------------------------------------------------
TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    jiwer.RemoveMultipleSpaces(),
])

# Maximum error examples to keep per (system, error_type)
MAX_EXAMPLES_PER_GROUP = 50


# ===================================================================
# Part 1 — Error Categorization
# ===================================================================

def _context_window(words: list, start: int, end: int, window: int = 3) -> str:
    """Return a snippet of *words* centred around [start, end) with ±window context."""
    lo = max(0, start - window)
    hi = min(len(words), end + window)
    return " ".join(words[lo:hi])


def _detect_repetitions(hyp_words: list, ref_words: list) -> int:
    """
    Count groups where a word appears 3+ times consecutively in the hypothesis
    but does NOT appear consecutively at the same position in the reference.
    Each such group counts as 1 repetition error.
    """
    count = 0
    i = 0
    while i < len(hyp_words):
        # Find a run of identical consecutive words
        j = i + 1
        while j < len(hyp_words) and hyp_words[j] == hyp_words[i]:
            j += 1
        run_len = j - i
        if run_len >= 3:
            # Check whether the reference has the same consecutive run at position i
            ref_run = 0
            if i < len(ref_words):
                k = i
                while k < len(ref_words) and ref_words[k] == hyp_words[i]:
                    k += 1
                ref_run = k - i
            # Only count if the reference does NOT have a consecutive run there
            if ref_run < 3:
                count += 1
        i = j
    return count


def _detect_vowel_elongations(hyp_words: list) -> int:
    """
    Count hypothesis words that contain any character repeated 3+ times in a row.
    Each such word counts as 1 vowel elongation error.
    """
    pattern = re.compile(r"(.)\1{2,}")
    return sum(1 for w in hyp_words if pattern.search(w))


def _collect_repetition_examples(
    hyp_words: list, ref_words: list, song_id, system: str
) -> list:
    """Return example dicts for each repetition group detected."""
    examples = []
    pattern_run = re.compile(r"(.)\1{2,}")  # not used here, just for clarity
    i = 0
    while i < len(hyp_words):
        j = i + 1
        while j < len(hyp_words) and hyp_words[j] == hyp_words[i]:
            j += 1
        run_len = j - i
        if run_len >= 3:
            ref_run = 0
            if i < len(ref_words):
                k = i
                while k < len(ref_words) and ref_words[k] == hyp_words[i]:
                    k += 1
                ref_run = k - i
            if ref_run < 3:
                examples.append({
                    "song_id": song_id,
                    "system": system,
                    "error_type": "repetition",
                    "reference_snippet": _context_window(ref_words, i, j),
                    "hypothesis_snippet": _context_window(hyp_words, i, j),
                })
        i = j
    return examples


def _collect_vowel_elongation_examples(
    hyp_words: list, ref_words: list, song_id, system: str
) -> list:
    """Return example dicts for each vowel-elongation word detected."""
    pattern = re.compile(r"(.)\1{2,}")
    examples = []
    for idx, w in enumerate(hyp_words):
        if pattern.search(w):
            examples.append({
                "song_id": song_id,
                "system": system,
                "error_type": "vowel_elongation",
                "reference_snippet": _context_window(ref_words, idx, idx + 1),
                "hypothesis_snippet": _context_window(hyp_words, idx, idx + 1),
            })
    return examples


def analyse_errors(
    pred_df: pd.DataFrame,
    system_name: str,
    hyp_column: str = "hypothesis",
) -> tuple:
    """
    For every sample in *pred_df*, run jiwer.process_words and categorise errors.

    Returns
    -------
    error_counts : dict   {error_type: int}
    error_examples : list of dicts
    """
    error_counts = {
        "substitution": 0,
        "deletion": 0,
        "insertion": 0,
        "repetition": 0,
        "vowel_elongation": 0,
    }
    all_examples: list = []
    # Track how many examples we've collected per error_type
    example_budget: dict = {k: MAX_EXAMPLES_PER_GROUP for k in error_counts}

    for _, row in pred_df.iterrows():
        ref_text = str(row.get("reference", ""))
        hyp_text = str(row.get(hyp_column, ""))
        song_id = row.get("song_id", row.name)

        # Skip empty rows
        if not ref_text.strip() or not hyp_text.strip():
            continue

        # Run jiwer alignment
        word_output = jiwer.process_words(
            ref_text,
            hyp_text,
            reference_transform=TRANSFORM,
            hypothesis_transform=TRANSFORM,
        )

        # Transformed word lists for snippet extraction
        ref_words = TRANSFORM(ref_text).split()
        hyp_words = TRANSFORM(hyp_text).split()

        # --- jiwer alignment-based errors (substitution / deletion / insertion) ---
        for alignment_list in word_output.alignments:
            for chunk in alignment_list:
                if chunk.type == "equal":
                    continue

                # Map chunk type to our error_type name
                if chunk.type == "substitute":
                    etype = "substitution"
                elif chunk.type == "delete":
                    etype = "deletion"
                elif chunk.type == "insert":
                    etype = "insertion"
                else:
                    continue

                error_counts[etype] += 1

                # Collect example if budget allows
                if example_budget[etype] > 0:
                    all_examples.append({
                        "song_id": song_id,
                        "system": system_name,
                        "error_type": etype,
                        "reference_snippet": _context_window(
                            ref_words, chunk.ref_start_idx, chunk.ref_end_idx
                        ),
                        "hypothesis_snippet": _context_window(
                            hyp_words, chunk.hyp_start_idx, chunk.hyp_end_idx
                        ),
                    })
                    example_budget[etype] -= 1

        # --- Custom error: repetition ---
        rep_count = _detect_repetitions(hyp_words, ref_words)
        error_counts["repetition"] += rep_count
        if example_budget["repetition"] > 0:
            rep_exs = _collect_repetition_examples(hyp_words, ref_words, song_id, system_name)
            for ex in rep_exs:
                if example_budget["repetition"] > 0:
                    all_examples.append(ex)
                    example_budget["repetition"] -= 1

        # --- Custom error: vowel elongation ---
        ve_count = _detect_vowel_elongations(hyp_words)
        error_counts["vowel_elongation"] += ve_count
        if example_budget["vowel_elongation"] > 0:
            ve_exs = _collect_vowel_elongation_examples(hyp_words, ref_words, song_id, system_name)
            for ex in ve_exs:
                if example_budget["vowel_elongation"] > 0:
                    all_examples.append(ex)
                    example_budget["vowel_elongation"] -= 1

    return error_counts, all_examples


# ===================================================================
# Part 2 — Plots
# ===================================================================

def plot_wer_comparison(comparison: dict) -> None:
    """
    Grouped bar chart: WER & CER for 4 systems.
    Saves to results/plots/wer_comparison.png
    """
    plt.style.use("dark_background")

    # Ordered system keys and display labels
    system_keys = ["baseline", "lora", "lora_aug", "lora_aug_postprocessed"]
    display_labels = ["Baseline", "LoRA", "LoRA+Aug", "LoRA+Aug+PP"]

    wer_vals, cer_vals = [], []
    for key in system_keys:
        entry = comparison.get(key, {})
        wer_vals.append(entry.get("wer", 0.0))
        cer_vals.append(entry.get("cer", 0.0))

    x = np.arange(len(display_labels))
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    bars_wer = ax.bar(x - bar_width / 2, wer_vals, bar_width,
                      label="WER", color="#FF6B6B")
    bars_cer = ax.bar(x + bar_width / 2, cer_vals, bar_width,
                      label="CER", color="#4ECDC4")

    # Value labels on top of each bar (multiply by 100 since jiwer returns 0–1)
    for bar in bars_wer:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height,
                f"{height * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    for bar in bars_cer:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height,
                f"{height * 100:.1f}%", ha="center", va="bottom", fontsize=9)

    # Baseline WER dashed line
    baseline_wer = wer_vals[0]
    ax.axhline(y=baseline_wer, color="white", linestyle="--", linewidth=0.8,
               alpha=0.6)
    ax.text(len(display_labels) - 0.5, baseline_wer + 0.5,
            "Baseline WER", color="white", fontsize=8, alpha=0.7)

    # Annotate best (lowest WER) system with relative reduction %
    best_idx = int(np.argmin(wer_vals))
    if best_idx != 0 and baseline_wer > 0:
        reduction_pct = (baseline_wer - wer_vals[best_idx]) / baseline_wer * 100
        ax.annotate(
            f"−{reduction_pct:.1f}% rel.",
            xy=(best_idx - bar_width / 2, wer_vals[best_idx]),
            xytext=(best_idx - bar_width / 2, wer_vals[best_idx] - 3),
            fontsize=10, color="#96CEB4", fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#96CEB4"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_ylabel("Error Rate")
    ax.set_title("WER & CER Comparison Across Systems")
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(WER_COMPARISON_PNG), bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved WER comparison plot → {WER_COMPARISON_PNG}")


def plot_error_breakdown(error_counts: dict) -> None:
    """
    Stacked bar chart: error-type breakdown for Baseline vs LoRA+Aug+PP.
    Saves to results/plots/error_breakdown.png
    """
    plt.style.use("dark_background")

    systems = ["Baseline", "LoRA+Aug+PP"]
    keys = ["baseline", "lora_aug_postprocessed"]
    error_types = ["substitution", "deletion", "insertion", "repetition", "vowel_elongation"]
    colors = {
        "substitution": "#FF6B6B",
        "deletion": "#4ECDC4",
        "insertion": "#45B7D1",
        "repetition": "#96CEB4",
        "vowel_elongation": "#FFEAA7",
    }

    # Build data matrix: rows = error types, cols = systems
    data = {et: [] for et in error_types}
    for key in keys:
        counts = error_counts.get(key, {})
        for et in error_types:
            data[et].append(counts.get(et, 0))

    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    bottom = np.zeros(len(systems))
    for et in error_types:
        vals = np.array(data[et], dtype=float)
        bars = ax.bar(x, vals, bottom=bottom, label=et, color=colors[et])
        # Add count labels on each segment if count > 0
        for idx, (bar, val) in enumerate(zip(bars, vals)):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[idx] + val / 2,
                    str(int(val)),
                    ha="center", va="center", fontsize=9, fontweight="bold",
                )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.set_ylabel("Error Count")
    ax.set_title("Error Type Breakdown: Baseline vs Final System")
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(ERROR_BREAKDOWN_PNG), bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved error breakdown plot → {ERROR_BREAKDOWN_PNG}")


# ===================================================================
# Part 3 — Rich Terminal Summary
# ===================================================================

def print_rich_summary(comparison: dict) -> None:
    """Print a nicely formatted table of final metrics using the rich library."""
    console = Console()
    table = Table(title="AutoLyrics — Final Results")

    table.add_column("System", style="cyan", no_wrap=True)
    table.add_column("WER", style="red")
    table.add_column("CER", style="yellow")
    table.add_column("WER Δ%", style="green")       # relative reduction vs baseline
    table.add_column("Latency (ms)", style="blue")
    table.add_column("Trainable Params", style="magenta")

    # Ordered system keys
    system_keys = ["baseline", "lora", "lora_aug", "lora_aug_postprocessed"]
    display_labels = {
        "baseline": "Baseline",
        "lora": "LoRA",
        "lora_aug": "LoRA+Aug",
        "lora_aug_postprocessed": "LoRA+Aug+PP",
    }

    baseline_wer = comparison.get("baseline", {}).get("wer", 0.0)

    for key in system_keys:
        entry = comparison.get(key, {})
        wer = entry.get("wer", 0.0)
        cer = entry.get("cer", 0.0)
        latency = entry.get("avg_latency_ms", entry.get("latency_ms", 0.0))
        params = entry.get("trainable_params", 0)

        # Relative WER reduction vs baseline
        if baseline_wer > 0 and key != "baseline":
            delta = (baseline_wer - wer) / baseline_wer * 100
            delta_str = f"-{delta:.1f}%" if delta >= 0 else f"+{abs(delta):.1f}%"
        else:
            delta_str = "—"

        # WER/CER are 0–1 floats from jiwer; display as percentages
        table.add_row(
            display_labels.get(key, key),
            f"{wer * 100:.1f}%",
            f"{cer * 100:.1f}%",
            delta_str,
            f"{latency:,.1f}",
            f"{params:,}" if isinstance(params, int) else str(params),
        )

    console.print(table)


# ===================================================================
# Main entry point
# ===================================================================

def main() -> None:
    # ------------------------------------------------------------------
    # 0. Verify input files exist
    # ------------------------------------------------------------------
    for path, desc in [
        (BASELINE_PRED_PATH, "Baseline predictions CSV"),
        (LORA_AUG_PP_PRED_PATH, "LoRA+Aug postprocessed predictions CSV"),
        (FINAL_COMPARISON_PATH, "Final comparison JSON"),
    ]:
        if not path.exists():
            print(f"[ERROR] {desc} not found at: {path}")
            return

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    baseline_df = pd.read_csv(BASELINE_PRED_PATH)
    lora_aug_pp_df = pd.read_csv(LORA_AUG_PP_PRED_PATH)

    with open(FINAL_COMPARISON_PATH, "r", encoding="utf-8") as f:
        comparison = json.load(f)

    print(f"Loaded {len(baseline_df)} baseline samples, "
          f"{len(lora_aug_pp_df)} lora_aug_postprocessed samples.")

    # ------------------------------------------------------------------
    # 2. Error analysis for both systems
    # ------------------------------------------------------------------
    print("\n--- Analysing baseline errors ---")
    baseline_counts, baseline_examples = analyse_errors(
        baseline_df, system_name="baseline", hyp_column="hypothesis"
    )

    print("--- Analysing lora_aug_postprocessed errors ---")
    lora_counts, lora_examples = analyse_errors(
        lora_aug_pp_df, system_name="lora_aug_postprocessed",
        hyp_column="hypothesis_cleaned",  # use post-processed hypothesis
    )

    # Aggregate error_counts dict for both systems
    error_counts = {
        "baseline": baseline_counts,
        "lora_aug_postprocessed": lora_counts,
    }

    print("\nError counts:")
    for sys_name, counts in error_counts.items():
        print(f"  {sys_name}: {counts}")

    # ------------------------------------------------------------------
    # 3. Save error examples CSV
    # ------------------------------------------------------------------
    os.makedirs(ERROR_EXAMPLES_DIR, exist_ok=True)

    all_examples = baseline_examples + lora_examples
    examples_df = pd.DataFrame(all_examples, columns=[
        "song_id", "system", "error_type", "reference_snippet", "hypothesis_snippet"
    ])
    examples_df.to_csv(ERROR_EXAMPLES_CSV, index=False)
    print(f"\n[✓] Saved {len(examples_df)} error examples → {ERROR_EXAMPLES_CSV}")

    # ------------------------------------------------------------------
    # 4. Generate plots
    # ------------------------------------------------------------------
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # comparison JSON has a "systems" wrapper — unwrap for plot/summary functions
    systems_data = comparison.get("systems", comparison)

    plot_wer_comparison(systems_data)
    plot_error_breakdown(error_counts)

    # ------------------------------------------------------------------
    # 5. Rich terminal summary
    # ------------------------------------------------------------------
    print()
    print_rich_summary(systems_data)


if __name__ == "__main__":
    main()
