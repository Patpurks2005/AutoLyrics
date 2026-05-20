"""
infer_baseline.py
─────────────────
Run zero-shot Whisper-base inference on the test split of a singing lyric
dataset and persist predictions + metadata for downstream evaluation.

Outputs
-------
results/predictions/baseline_predictions.csv
    Per-sample results with columns:
    song_id, source, reference, hypothesis, duration_sec, latency_ms

results/predictions/baseline_meta.json
    Aggregate run metadata:
    total_samples, avg_latency_ms, vram_bytes
"""

import json
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# ---------------------------------------------------------------------------
# Paths — everything is relative to the project root
# (one level above src/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "singing_dataset"
OUTPUT_DIR = PROJECT_ROOT / "results" / "predictions"
PREDICTIONS_CSV = OUTPUT_DIR / "baseline_predictions.csv"
META_JSON = OUTPUT_DIR / "baseline_meta.json"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_ID = "openai/whisper-base"
PROGRESS_INTERVAL = 20  # print progress every N samples
MAX_NEW_TOKENS = 64


def main() -> None:
    # ── Device selection ──────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        warnings.warn(
            "CUDA is not available — falling back to CPU. "
            "Inference will be significantly slower.",
            stacklevel=2,
        )
    print(f"[INFO] Device: {device}")

    # ── Load model & processor ────────────────────────────────────────────
    print(f"[INFO] Loading model and processor: {MODEL_ID}")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()  # switch to evaluation mode (disables dropout, etc.)

    # Forced decoder IDs for English transcription
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="en", task="transcribe"
    )

    # ── Load dataset (test split only) ────────────────────────────────────
    print(f"[INFO] Loading dataset from {DATASET_DIR}")
    dataset_dict = load_from_disk(str(DATASET_DIR))
    test_dataset = dataset_dict["test"]
    total_samples = len(test_dataset)
    print(f"[INFO] Test split contains {total_samples} samples")

    # ── Prepare output directory ──────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Reset VRAM tracking (CUDA only) ───────────────────────────────────
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ── Inference loop ────────────────────────────────────────────────────
    records: list[dict] = []

    with torch.no_grad():
        for idx, sample in enumerate(test_dataset):
            # --- Extract audio information --------------------------------
            audio_dict = sample["audio"]
            audio_array = audio_dict["array"]          # float32 numpy array
            sampling_rate = audio_dict["sampling_rate"]  # expected 16 000

            # Duration of the audio clip in seconds
            duration_sec = len(audio_array) / sampling_rate

            # --- Prepare input features -----------------------------------
            input_features = processor(
                audio_array,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            ).input_features.to(device)

            # --- Generate transcription & measure latency -----------------
            start = time.perf_counter()
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            end = time.perf_counter()

            latency_ms = (end - start) * 1000.0

            # --- Decode predicted token IDs to text -----------------------
            hypothesis = processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )[0].strip()

            # --- Collect record -------------------------------------------
            records.append(
                {
                    "song_id": sample["song_id"],
                    "source": sample["source"],
                    "reference": sample["text"],
                    "hypothesis": hypothesis,
                    "duration_sec": round(duration_sec, 4),
                    "latency_ms": round(latency_ms, 2),
                }
            )

            # --- Progress logging -----------------------------------------
            if (idx + 1) % PROGRESS_INTERVAL == 0 or (idx + 1) == total_samples:
                print(
                    f"[PROGRESS] {idx + 1}/{total_samples} samples processed "
                    f"(latency {latency_ms:.1f} ms)"
                )

    # ── Save predictions CSV ──────────────────────────────────────────────
    df = pd.DataFrame(records)
    df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"[INFO] Predictions saved to {PREDICTIONS_CSV}")

    # ── Save metadata JSON ────────────────────────────────────────────────
    avg_latency_ms = df["latency_ms"].mean()
    vram_bytes = (
        torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    )

    meta = {
        "total_samples": total_samples,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "vram_bytes": vram_bytes,
        "max_new_tokens": MAX_NEW_TOKENS,
    }

    with open(META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[INFO] Metadata saved to {META_JSON}")
    print(f"[INFO] Done — avg latency {avg_latency_ms:.2f} ms, VRAM {vram_bytes} bytes")


if __name__ == "__main__":
    main()
