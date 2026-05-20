#!/usr/bin/env python
"""
infer_lora.py
=============
Run inference on the test split of the singing dataset using a fine-tuned
Whisper-base model with a LoRA adapter merged in.

Outputs
-------
- Predictions CSV  (--output)  with columns:
    song_id, source, reference, hypothesis, duration_sec, latency_ms
- Meta JSON (same directory, *_meta.json) with:
    total_samples, avg_latency_ms, vram_bytes, adapter_path
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# ---------------------------------------------------------------------------
# Project root is one level above src/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAX_NEW_TOKENS = 64


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Infer on the test split with a Whisper-base + LoRA adapter."
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path for the output predictions CSV file.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum tokens to generate per clip. Keeps CPU inference practical.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_path: str = args.adapter_path
    output_csv: str = args.output
    max_new_tokens: int = args.max_new_tokens

    # ----- Device selection -------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[WARNING] CUDA not available — falling back to CPU. "
              "Inference will be significantly slower.")

    # ----- Load base model & processor --------------------------------------
    model_name = "openai/whisper-base"
    print(f"[INFO] Loading base model and processor: {model_name}")
    processor = WhisperProcessor.from_pretrained(model_name)
    base_model = WhisperForConditionalGeneration.from_pretrained(model_name)

    # ----- Load & merge LoRA adapter ----------------------------------------
    print(f"[INFO] Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    # Merge LoRA weights into the base model for faster inference
    print("[INFO] Merging LoRA weights into base model (merge_and_unload)…")
    model = model.merge_and_unload()

    # Move model to device and set to eval mode
    model.to(device)
    model.eval()
    print(f"[INFO] Model moved to {device} and set to eval mode.")

    # ----- Forced decoder IDs for English transcription ---------------------
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="en", task="transcribe"
    )

    # ----- Load dataset (test split) ----------------------------------------
    dataset_path = str(PROJECT_ROOT / "data" / "singing_dataset")
    print(f"[INFO] Loading dataset from: {dataset_path}")
    dataset_dict = load_from_disk(dataset_path)
    test_dataset = dataset_dict["test"]
    total_samples = len(test_dataset)
    print(f"[INFO] Test split contains {total_samples} samples.")

    # ----- Reset CUDA peak memory stats if available ------------------------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ----- Inference loop ---------------------------------------------------
    records: list[dict] = []

    print("[INFO] Starting inference…")
    with torch.no_grad():
        for idx, sample in enumerate(test_dataset):
            # Extract audio and metadata
            audio_array = sample["audio"]["array"]
            sampling_rate = sample["audio"]["sampling_rate"]
            duration_sec = len(audio_array) / sampling_rate

            # Prepare input features via the feature extractor
            input_features = processor.feature_extractor(
                audio_array,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            ).input_features.to(device)

            # ---------- Generate (measure latency) ----------
            start_time = time.perf_counter()
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=max_new_tokens,
            )
            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000.0

            # Decode predicted token IDs to text
            hypothesis = processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )[0].strip()

            # Collect record
            records.append(
                {
                    "song_id": sample.get("song_id", idx),
                    "source": sample.get("source", ""),
                    "reference": sample.get("text", ""),
                    "hypothesis": hypothesis,
                    "duration_sec": round(duration_sec, 3),
                    "latency_ms": round(latency_ms, 2),
                }
            )

            # Progress logging every 20 samples
            if (idx + 1) % 20 == 0 or (idx + 1) == total_samples:
                print(
                    f"  [{idx + 1}/{total_samples}] "
                    f"latency={latency_ms:.1f}ms  dur={duration_sec:.1f}s"
                )

    # ----- Save predictions CSV ---------------------------------------------
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"[INFO] Predictions CSV saved to: {output_csv}")

    # ----- Compute & save meta JSON -----------------------------------------
    avg_latency_ms = df["latency_ms"].mean()

    # VRAM usage (peak bytes during inference); 0 for CPU
    vram_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )

    meta = {
        "total_samples": total_samples,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "vram_bytes": vram_bytes,
        "adapter_path": adapter_path,
        "max_new_tokens": max_new_tokens,
    }

    # Derive meta JSON path from CSV path (replace .csv → _meta.json)
    meta_path = output_csv.replace(".csv", "_meta.json")
    if meta_path == output_csv:
        # Fallback: append _meta.json if output doesn't end with .csv
        meta_path = output_csv + "_meta.json"

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[INFO] Meta JSON saved to: {meta_path}")

    print("[INFO] Inference complete.")


if __name__ == "__main__":
    main()
