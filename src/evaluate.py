"""
evaluate.py
===========
Load all 4 prediction files (baseline, lora, lora_aug, lora_aug_postprocessed),
compute WER / CER / average latency / trainable-parameter counts, and persist:

Outputs
-------
- results/metrics/final_comparison.json
    Aggregate metrics for every system variant.
- results/metrics/per_sample_metrics.csv
    Per-sample WER for each system, along with reference text and metadata.

Dependencies: jiwer, pandas, numpy, transformers, peft, pathlib, json, time, os
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import jiwer

# ---------------------------------------------------------------------------
# Project root is one level above src/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Make sure we can import sibling modules (e.g. postprocess)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ---------------------------------------------------------------------------
# Input prediction CSVs
# ---------------------------------------------------------------------------
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
BASELINE_CSV    = PREDICTIONS_DIR / "baseline_predictions.csv"
LORA_CSV        = PREDICTIONS_DIR / "lora_predictions.csv"
LORA_AUG_CSV    = PREDICTIONS_DIR / "lora_aug_predictions.csv"
LORA_AUG_PP_CSV = PREDICTIONS_DIR / "lora_aug_postprocessed_predictions.csv"

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
METRICS_DIR     = PROJECT_ROOT / "results" / "metrics"
COMPARISON_JSON = METRICS_DIR / "final_comparison.json"
PER_SAMPLE_CSV  = METRICS_DIR / "per_sample_metrics.csv"

# ---------------------------------------------------------------------------
# Model / adapter identifiers
# ---------------------------------------------------------------------------
MODEL_ID          = "openai/whisper-base"
LORA_ADAPTER_DIR  = PROJECT_ROOT / "models" / "lora_adapter"
LORA_AUG_ADAPTER_DIR = PROJECT_ROOT / "models" / "lora_aug_adapter"

# ---------------------------------------------------------------------------
# jiwer transform pipeline
# ---------------------------------------------------------------------------
# Shared normalisation applied to both references and hypotheses before
# computing WER and CER.  We purposely keep this consistent across all
# systems so that the comparison is fair.
word_transform = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.ReduceToListOfListOfWords(),
])

char_transform = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.ReduceToListOfListOfChars(),
])


# ============================= helpers =====================================

def _safe_wer(reference: str, hypothesis: str) -> float:
    """Compute WER for a single (reference, hypothesis) pair.

    Handles edge-cases:
    - Both empty  -> 0.0  (perfect match)
    - Reference empty but hypothesis not -> NaN (undefined)
    - Normal case -> jiwer.wer with shared transforms
    """
    ref = reference.strip() if isinstance(reference, str) else ""
    hyp = hypothesis.strip() if isinstance(hypothesis, str) else ""

    if ref == "" and hyp == "":
        return 0.0
    if ref == "":
        return float("nan")

    return jiwer.wer(
        ref, hyp,
        reference_transform=word_transform,
        hypothesis_transform=word_transform,
    )


def compute_aggregate_metrics(refs: list[str], hyps: list[str]) -> dict:
    """Return aggregate WER and CER over full reference/hypothesis lists."""
    wer_val = jiwer.wer(
        refs, hyps,
        reference_transform=word_transform,
        hypothesis_transform=word_transform,
    )
    cer_val = jiwer.cer(
        refs, hyps,
        reference_transform=char_transform,
        hypothesis_transform=char_transform,
    )
    return {"wer": wer_val, "cer": cer_val}


def count_trainable_params_baseline() -> int | None:
    """Return total parameter count for the vanilla Whisper-base model.

    Returns None if the model cannot be loaded (e.g. offline / missing
    cache).
    """
    try:
        from transformers import WhisperForConditionalGeneration
        model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
        total = sum(p.numel() for p in model.parameters())
        del model  # free memory
        return total
    except Exception as exc:
        print(f"[WARNING] Could not load baseline model to count params: {exc}")
        return None


def count_trainable_params_lora(adapter_dir: Path) -> int | None:
    """Load base model + LoRA adapter, return the adapter parameter count.

    Returns None if the adapter directory does not exist or loading fails.
    """
    if not adapter_dir.exists():
        print(f"[WARNING] Adapter directory not found: {adapter_dir}")
        return None
    try:
        from transformers import WhisperForConditionalGeneration
        from peft import PeftModel

        base = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        trainable = sum(
            p.numel()
            for name, p in peft_model.named_parameters()
            if "lora_" in name
        )
        del peft_model, base  # free memory
        return trainable
    except Exception as exc:
        print(f"[WARNING] Could not load adapter {adapter_dir} to count params: {exc}")
        return None


def measure_postprocess_overhead(lora_aug_df: pd.DataFrame) -> float:
    """Time the postprocessing step on every hypothesis in *lora_aug_df*.

    Returns the average overhead per sample in milliseconds.  Imports
    `clean_lyric_output` from the sibling `postprocess` module.
    """
    from postprocess import clean_lyric_output  # sibling module in src/

    hypotheses = lora_aug_df["hypothesis"].tolist()
    n = len(hypotheses)
    if n == 0:
        return 0.0

    start = time.perf_counter()
    for hyp in hypotheses:
        clean_lyric_output(hyp)
    end = time.perf_counter()

    avg_ms = ((end - start) / n) * 1000.0
    return avg_ms


def load_available_systems() -> list[tuple[str, pd.DataFrame, str]]:
    """Load prediction CSVs that exist and skip experiment variants not run yet."""
    specs = [
        ("baseline", BASELINE_CSV, "hypothesis"),
        ("lora", LORA_CSV, "hypothesis"),
        ("lora_aug", LORA_AUG_CSV, "hypothesis"),
        ("lora_aug_postprocessed", LORA_AUG_PP_CSV, "hypothesis_cleaned"),
    ]

    systems: list[tuple[str, pd.DataFrame, str]] = []

    for name, path, preferred_hyp_col in specs:
        if not path.exists():
            print(f"[WARNING] Skipping {name}: missing {path}")
            continue

        df = pd.read_csv(path)
        hyp_col = preferred_hyp_col
        if hyp_col not in df.columns:
            if name == "lora_aug_postprocessed" and "hypothesis" in df.columns:
                print("[WARNING] 'hypothesis_cleaned' not found for "
                      "postprocessed CSV; using 'hypothesis'.")
                hyp_col = "hypothesis"
            else:
                print(f"[WARNING] Skipping {name}: missing column '{hyp_col}'")
                continue

        required_cols = {"song_id", "source", "reference", hyp_col}
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            print(f"[WARNING] Skipping {name}: missing columns {missing_cols}")
            continue

        systems.append((name, df, hyp_col))

    if not systems:
        raise FileNotFoundError(
            f"No usable prediction CSVs found in {PREDICTIONS_DIR}"
        )

    return systems


# ============================= main ========================================

def main() -> None:
    # ── 0. Create output directories ──────────────────────────────────────
    os.makedirs(METRICS_DIR, exist_ok=True)

    # ── 1. Load prediction CSVs ───────────────────────────────────────────
    print("[INFO] Loading prediction CSVs…")
    systems = load_available_systems()
    system_names = {name for name, _, _ in systems}

    # ── 2. Aggregate WER / CER for each system ───────────────────────────
    print("[INFO] Computing aggregate WER and CER…")
    system_metrics: dict[str, dict] = {}

    for name, df, hyp_col in systems:
        refs = df["reference"].fillna("").astype(str).tolist()
        hyps = df[hyp_col].fillna("").astype(str).tolist()
        metrics = compute_aggregate_metrics(refs, hyps)
        system_metrics[name] = metrics
        print(f"  {name:30s}  WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}")

    # ── 3. Relative WER reduction vs. baseline ────────────────────────────
    baseline_wer = system_metrics.get("baseline", {}).get("wer")
    for name in system_metrics:
        if baseline_wer and baseline_wer > 0:
            rel = (baseline_wer - system_metrics[name]["wer"]) / baseline_wer * 100
        else:
            rel = 0.0
        system_metrics[name]["rel_wer_reduction_pct"] = rel

    # ── 4. Average latency (ms) ───────────────────────────────────────────
    print("[INFO] Computing average latency…")
    for name, df, _ in systems:
        if "latency_ms" in df.columns:
            system_metrics[name]["avg_latency_ms"] = float(df["latency_ms"].mean())
        else:
            system_metrics[name]["avg_latency_ms"] = 0.0

    # ── 5. Trainable parameter counts ─────────────────────────────────────
    print("[INFO] Counting trainable parameters…")

    baseline_params = (
        count_trainable_params_baseline() if "baseline" in system_names else None
    )
    lora_params = (
        count_trainable_params_lora(LORA_ADAPTER_DIR) if "lora" in system_names else None
    )
    lora_aug_params = (
        count_trainable_params_lora(LORA_AUG_ADAPTER_DIR)
        if {"lora_aug", "lora_aug_postprocessed"} & system_names
        else None
    )

    if "baseline" in system_metrics:
        system_metrics["baseline"]["trainable_params"] = baseline_params
    if "lora" in system_metrics:
        system_metrics["lora"]["trainable_params"] = lora_params
    if "lora_aug" in system_metrics:
        system_metrics["lora_aug"]["trainable_params"] = lora_aug_params
    if "lora_aug_postprocessed" in system_metrics:
        system_metrics["lora_aug_postprocessed"]["trainable_params"] = lora_aug_params

    if baseline_params is not None:
        print(f"  baseline total params:          {baseline_params:,}")
    if lora_params is not None:
        print(f"  lora trainable params:          {lora_params:,}")
    if lora_aug_params is not None:
        print(f"  lora_aug trainable params:      {lora_aug_params:,}")

    # ── 6. Save final_comparison.json ─────────────────────────────────────
    # Apply rounding rules specified in the requirements
    comparison: dict = {"systems": {}}
    for name, m in system_metrics.items():
        comparison["systems"][name] = {
            "wer":                   round(m["wer"], 4),
            "cer":                   round(m["cer"], 4),
            "rel_wer_reduction_pct": round(m["rel_wer_reduction_pct"], 2),
            "avg_latency_ms":        round(m["avg_latency_ms"], 2),
            "trainable_params":      m["trainable_params"],  # int or None
        }

    with open(COMPARISON_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"[INFO] Saved aggregate comparison -> {COMPARISON_JSON}")

    # ── 7. Per-sample WER table ───────────────────────────────────────────
    print("[INFO] Computing per-sample WER…")

    # Use the first available system for the shared song_id/source/reference columns.
    per_sample = systems[0][1][["song_id", "source", "reference"]].copy()

    for name, df, hyp_col in systems:
        wer_col = f"wer_{name}"
        per_sample_wers = []
        for _, row in df.iterrows():
            ref_text = str(row["reference"]) if pd.notna(row["reference"]) else ""
            hyp_text = str(row[hyp_col])     if pd.notna(row[hyp_col])     else ""
            per_sample_wers.append(_safe_wer(ref_text, hyp_text))
        per_sample[wer_col] = per_sample_wers

    per_sample.to_csv(PER_SAMPLE_CSV, index=False)
    print(f"[INFO] Saved per-sample metrics -> {PER_SAMPLE_CSV}")

    # ── Done ──────────────────────────────────────────────────────────────
    print("[INFO] Evaluation complete.")


if __name__ == "__main__":
    main()
