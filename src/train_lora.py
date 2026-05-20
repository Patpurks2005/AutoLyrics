"""
train_lora.py — Fine-tune Whisper-base with LoRA on singing lyric data.

Modes:
  python train_lora.py             # Train without augmentation  -> models/lora_adapter/
  python train_lora.py --augment   # Train with augmentation     -> models/lora_aug_adapter/

Outputs:
  - LoRA adapter weights in the appropriate models/ subfolder.
  - models/training_log.json with per-epoch metrics keyed by 'lora' or 'lora_aug'.
"""

import argparse
import json
import math
import os
import random
import types
from pathlib import Path

import jiwer
import numpy as np
import torch
import torchaudio.functional as AF
from accelerate import Accelerator
from datasets import load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_linear_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# Project root is one level above src/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_VALIDATION_NEW_TOKENS = 32
VALIDATION_TOKEN_MARGIN = 32


# ============================= Custom Dataset ==============================
class SingingDataset(Dataset):
    """Wraps an HF dataset split for Whisper training with optional augmentation."""

    def __init__(self, hf_split, processor: WhisperProcessor, augment: bool = False):
        """
        Args:
            hf_split: A single split from a HuggingFace DatasetDict.
            processor: WhisperProcessor (feature extractor + tokenizer).
            augment: Whether to apply random audio augmentations.
        """
        self.data = hf_split
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # --- a) Extract audio ------------------------------------------------
        audio_array = np.array(sample["audio"]["array"], dtype=np.float32)
        sampling_rate = sample["audio"]["sampling_rate"]  # expected 16000

        # --- b) Augmentations (each applied independently with p=0.5) ---------
        if self.augment:
            audio_tensor = torch.from_numpy(audio_array).unsqueeze(0)  # (1, T)

            # Pitch shift ±2 semitones
            if random.random() < 0.5:
                semitones = random.uniform(-2, 2)
                audio_tensor = AF.pitch_shift(
                    audio_tensor, sample_rate=sampling_rate, n_steps=semitones
                )

            # Time stretch via resample trick (factor 0.9–1.1)
            if random.random() < 0.5:
                stretch_factor = random.uniform(0.9, 1.1)
                intermediate_sr = int(sampling_rate * stretch_factor)
                # Resample to intermediate rate, then back to original rate
                audio_tensor = AF.resample(audio_tensor, sampling_rate, intermediate_sr)
                audio_tensor = AF.resample(audio_tensor, intermediate_sr, sampling_rate)

            # Gaussian noise (SNR 20–30 dB)
            if random.random() < 0.5:
                snr_db = random.uniform(20, 30)
                signal_power = audio_tensor.pow(2).mean()
                noise_power = signal_power / (10 ** (snr_db / 10))
                noise_std = noise_power.sqrt()
                noise = torch.randn_like(audio_tensor) * noise_std
                audio_tensor = audio_tensor + noise

            # Volume variation (scale by 0.7–1.3)
            if random.random() < 0.5:
                volume_factor = random.uniform(0.7, 1.3)
                audio_tensor = audio_tensor * volume_factor

            audio_array = audio_tensor.squeeze(0).numpy()

        # --- c) Extract Whisper input features --------------------------------
        input_features = self.processor.feature_extractor(
            audio_array, return_tensors="pt", sampling_rate=16000
        ).input_features.squeeze(0)  # remove batch dim -> (80, 3000)

        # --- d) Tokenize text as labels ---------------------------------------
        labels = self.processor.tokenizer(
            sample["text"], return_tensors="pt"
        ).input_ids.squeeze(0)  # remove batch dim -> (seq_len,)

        # --- e) Return dict ---------------------------------------------------
        return {"input_features": input_features, "labels": labels}


# ============================== Collate Fn =================================
def collate_fn(batch):
    """Stack input_features and pad labels to uniform length with -100."""
    input_features = torch.stack([item["input_features"] for item in batch])

    # Determine max label length in this batch
    label_lengths = [item["labels"].size(0) for item in batch]
    max_len = max(label_lengths)

    # Pad each label tensor with -100 (CrossEntropy ignore index)
    padded_labels = []
    for item in batch:
        lbl = item["labels"]
        pad_len = max_len - lbl.size(0)
        if pad_len > 0:
            lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=lbl.dtype)])
        padded_labels.append(lbl)

    labels = torch.stack(padded_labels)
    return {"input_features": input_features, "labels": labels}


def patch_whisper_peft_forward(model):
    """Route PEFT's generic text forward through Whisper's audio forward.

    PEFT's CausalLM/Seq2Seq wrappers pass an `input_ids` keyword that is correct
    for text models, but Whisper expects encoder audio features named
    `input_features`. With current PEFT/Transformers versions that extra
    `input_ids` leaks into the Whisper decoder and raises:

        TypeError: WhisperDecoder got multiple values for keyword argument 'input_ids'

    The LoRA layers are already injected into `model.base_model`, so calling the
    base model directly still trains the adapter weights correctly.
    """

    if not hasattr(model, "base_model"):
        return model

    def whisper_forward(
        self,
        input_features=None,
        labels=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        **kwargs,
    ):
        # Drop text-model kwargs that PEFT may add. Whisper's encoder input is
        # `input_features`, not `input_ids` / `inputs_embeds`.
        kwargs.pop("input_ids", None)
        kwargs.pop("inputs_embeds", None)
        kwargs.pop("attention_mask", None)

        return self.base_model(
            input_features=input_features,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            **kwargs,
        )

    model.forward = types.MethodType(whisper_forward, model)
    return model


def validation_max_new_tokens(labels, model):
    """Choose a fast validation generation length without clipping lyrics.

    The dataset contains short lyric-line targets. Whisper's default generation
    horizon is much longer than these labels, so CPU/GPU time is wasted decoding
    hundreds of unused tokens. We use the longest reference in the batch plus a
    generous margin; this does not affect training loss or gradients.
    """
    valid_lengths = (labels != -100).sum(dim=1)
    longest_reference = int(valid_lengths.max().item())
    requested_tokens = max(
        MIN_VALIDATION_NEW_TOKENS,
        longest_reference + VALIDATION_TOKEN_MARGIN,
    )

    # Respect Whisper's decoder position limit if the config exposes one.
    max_length = getattr(getattr(model, "generation_config", None), "max_length", None)
    if max_length is None:
        max_length = getattr(getattr(model, "config", None), "max_length", None)

    if max_length is not None:
        requested_tokens = min(requested_tokens, int(max_length))

    return requested_tokens


# =============================== Training ==================================
def train(augment: bool):
    """Main training routine."""

    # ---- 7. Device handling --------------------------------------------------
    if torch.cuda.is_available():
        print("[INFO] CUDA detected — training on GPU.")
    else:
        print("[WARNING] CUDA not available — falling back to CPU. Training will be slow.")

    # ---- 9. Create output directories ----------------------------------------
    adapter_name = "lora_aug_adapter" if augment else "lora_adapter"
    save_path = PROJECT_ROOT / "models" / adapter_name
    log_path = PROJECT_ROOT / "models" / "training_log.json"
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(log_path.parent, exist_ok=True)

    # ---- Load dataset --------------------------------------------------------
    dataset_path = PROJECT_ROOT / "data" / "singing_dataset"
    print(f"[INFO] Loading dataset from {dataset_path}")
    ds = load_from_disk(str(dataset_path))
    train_split = ds["train"]
    val_split = ds["val"]
    print(f"[INFO] Train samples: {len(train_split)}, Val samples: {len(val_split)}")

    # ---- 2. Model setup ------------------------------------------------------
    model_name = "openai/whisper-base"
    print(f"[INFO] Loading model and processor: {model_name}")
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.config.use_cache = False

    # Set forced decoder ids for English transcription
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="en", task="transcribe"
    )

    # Apply LoRA to decoder attention layers only
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    model = patch_whisper_peft_forward(model)

    # Print trainable parameter count
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[INFO] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    # ---- 3. Datasets ---------------------------------------------------------
    mode_label = "lora_aug" if augment else "lora"
    print(f"[INFO] Mode: {mode_label} | Augmentation: {augment}")

    train_dataset = SingingDataset(train_split, processor, augment=augment)
    val_dataset = SingingDataset(val_split, processor, augment=False)  # no aug for val

    # ---- 5. Training loop setup ----------------------------------------------
    batch_size = 8
    gradient_accumulation_steps = 2
    num_train_epochs = 5

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    # Optimizer — only trainable (LoRA) parameters
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
    )

    # LR scheduler: linear warmup (50 steps) then linear decay
    total_steps = math.ceil(len(train_loader) / gradient_accumulation_steps) * num_train_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=50, num_training_steps=total_steps
    )

    # Accelerator — mixed precision on CUDA, none on CPU
    mixed_precision = "fp16" if torch.cuda.is_available() else "no"
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    # ---- Training epochs -----------------------------------------------------
    epoch_logs = []
    best_val_wer = float("inf")
    pad_token_id = processor.tokenizer.pad_token_id

    print(f"\n[INFO] Starting training for {num_train_epochs} epochs...")
    print(f"       Batch size: {batch_size}, Grad accum steps: {gradient_accumulation_steps}")
    print(f"       Total optimiser steps: {total_steps}\n")
    print(
        "[INFO] Validation generation uses a dynamic cap: "
        f"max({MIN_VALIDATION_NEW_TOKENS}, longest label + {VALIDATION_TOKEN_MARGIN}) tokens."
    )

    for epoch in range(1, num_train_epochs + 1):
        # ---- a) Train --------------------------------------------------------
        model.train()
        running_loss = 0.0
        num_train_batches = 0

        for step, batch in enumerate(train_loader):
            # accelerator.accumulate handles grad accumulation, sync, and
            # no-ops for optimizer/scheduler on non-accumulation steps.
            with accelerator.accumulate(model):
                outputs = model(
                    input_features=batch["input_features"],
                    labels=batch["labels"],
                )
                loss = outputs.loss
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            running_loss += loss.detach().float().item()
            num_train_batches += 1

        avg_train_loss = running_loss / max(num_train_batches, 1)

        # ---- b) Validate -----------------------------------------------------
        model.eval()
        val_running_loss = 0.0
        num_val_batches = 0
        all_references = []
        all_hypotheses = []

        with torch.no_grad():
            for batch in val_loader:
                # Compute validation loss
                outputs = model(
                    input_features=batch["input_features"],
                    labels=batch["labels"],
                )
                val_running_loss += outputs.loss.detach().float().item()
                num_val_batches += 1

                # Generate predictions
                unwrapped_model = accelerator.unwrap_model(model)
                max_new_tokens = validation_max_new_tokens(
                    batch["labels"],
                    unwrapped_model,
                )
                generated_ids = unwrapped_model.generate(
                    input_features=batch["input_features"],
                    max_new_tokens=max_new_tokens,
                )

                # Decode predictions
                pred_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
                all_hypotheses.extend([t.strip() for t in pred_texts])

                # Decode references — replace -100 with pad_token_id first
                label_ids = batch["labels"].clone()
                label_ids[label_ids == -100] = pad_token_id
                ref_texts = processor.batch_decode(label_ids, skip_special_tokens=True)
                all_references.extend([t.strip() for t in ref_texts])

        avg_val_loss = val_running_loss / max(num_val_batches, 1)

        # ---- c) Compute WER --------------------------------------------------
        val_wer = jiwer.wer(all_references, all_hypotheses)

        # ---- d) Log and print ------------------------------------------------
        epoch_info = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_wer": round(val_wer, 4),
        }
        epoch_logs.append(epoch_info)
        print(
            f"  Epoch {epoch}/{num_train_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val WER: {val_wer:.4f}"
        )

        # ---- e) Save best model (lowest val_wer) ----------------------------
        if val_wer < best_val_wer:
            best_val_wer = val_wer
            print(f"    -> New best WER ({val_wer:.4f}). Saving adapter to {save_path}")
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(str(save_path))
            processor.save_pretrained(str(save_path))

    # ---- 6. Post-training: save training log ---------------------------------
    training_log = {}
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            training_log = json.load(f)

    training_log[mode_label] = epoch_logs

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)

    print(f"\n[INFO] Training complete.")
    print(f"       Best Val WER: {best_val_wer:.4f}")
    print(f"       Adapter saved to: {save_path}")
    print(f"       Training log saved to: {log_path}")


# ================================ CLI ======================================
def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper-base with LoRA on singing lyric data."
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable audio augmentations (pitch shift, time stretch, noise, volume).",
    )
    return parser.parse_args()


# ================================ Main =====================================
if __name__ == "__main__":
    args = parse_args()
    train(augment=args.augment)
