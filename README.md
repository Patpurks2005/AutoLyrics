# AutoLyrics

AutoLyrics is a singing lyric transcription project built on OpenAI Whisper. It prepares sung-audio lyric data, fine-tunes `openai/whisper-base` with LoRA, compares the result against a zero-shot Whisper baseline, applies lyric-aware post-processing, and provides a Gradio demo for side-by-side transcription.

## What This Project Does

- Prepares singing lyric datasets from Jamendo/Jam-ALT and optional NUS-48E sources.
- Standardizes audio to 16 kHz mono WAV and creates song-wise train/validation/test splits.
- Fine-tunes Whisper-base with parameter-efficient LoRA adapters.
- Optionally trains an augmented LoRA model with pitch, speed, noise, and volume augmentation.
- Runs baseline and LoRA inference on the held-out test split.
- Computes WER, CER, latency, and per-sample metrics.
- Applies rule-based lyric post-processing for repetition, vowel elongation, fillers, and line breaks.
- Launches a Gradio UI for comparing baseline, LoRA, and post-processed outputs.

## Project Structure

```text
AutoLyrics/
+-- app/
|   +-- gradio_app.py          # Interactive transcription demo
|   +-- generate_report.py     # PDF report generator
+-- src/
|   +-- prepare_dataset.py     # Build processed audio and HF DatasetDict
|   +-- train_lora.py          # Train Whisper LoRA adapter
|   +-- infer_baseline.py      # Run zero-shot Whisper inference
|   +-- infer_lora.py          # Run Whisper + LoRA inference
|   +-- postprocess.py         # Clean singing-specific transcription artifacts
|   +-- evaluate.py            # Compute aggregate and per-sample metrics
|   +-- error_analysis.py      # Generate error examples and plots
+-- prepare_jam_alt_lines.py   # Export Jam-ALT lines from Hugging Face
+-- data/                      # Generated dataset artifacts, ignored by git
+-- models/                    # Generated LoRA adapters/logs, ignored by git
+-- results/                   # Generated predictions/metrics/logs, ignored by git
```

## Setup

Python 3.10+ is recommended. Create and activate a virtual environment first:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the main dependencies:

```bash
pip install torch torchaudio transformers peft accelerate datasets jiwer pandas numpy scikit-learn tqdm gradio matplotlib rich reportlab soundfile
```

If you have an NVIDIA GPU, install the CUDA-compatible `torch` and `torchaudio` builds from the official PyTorch instructions before training. CPU mode works, but training and inference will be much slower.

## Data Preparation

To export the English Jam-ALT lines dataset from Hugging Face:

```bash
python prepare_jam_alt_lines.py
```

This writes a processed copy to:

```text
%USERPROFILE%\Desktop\AutoLyrics_Datasets\jam_alt_lines_en
```

To build the project dataset:

```bash
python src/prepare_dataset.py --dry-run
python src/prepare_dataset.py
```

You can also point directly at local dataset folders:

```bash
python src/prepare_dataset.py --jamendo-root "Jamendo dataset" --nus-root "NUS 48 E dataset"
```

Generated outputs:

- `data/processed/` - standardized 16 kHz WAV clips
- `data/metadata.csv` - clip metadata and transcripts
- `data/dataset_info.json` - dataset statistics
- `data/singing_dataset/` - Hugging Face `DatasetDict` with `train`, `val`, and `test`

The current generated dataset contains 919 Jamendo clips across 26 songs:

| Split | Clips | Songs |
| --- | ---: | ---: |
| Train | 611 | 18 |
| Validation | 116 | 4 |
| Test | 192 | 4 |

Total duration is about 51.17 minutes at 16 kHz.

## Training

Train the standard LoRA adapter:

```bash
python src/train_lora.py
```

Train the augmented LoRA adapter:

```bash
python src/train_lora.py --augment
```

Outputs:

- `models/lora_adapter/`
- `models/lora_aug_adapter/`
- `models/training_log.json`

The LoRA setup uses Whisper-base with adapters on decoder attention `q_proj` and `v_proj`, rank `r=8`, alpha `16`, dropout `0.05`, batch size `8`, gradient accumulation `2`, and `5` training epochs.

## Inference

Run the baseline Whisper model on the test split:

```bash
python src/infer_baseline.py
```

Run a trained LoRA adapter:

```bash
python src/infer_lora.py --adapter-path models/lora_adapter --output results/predictions/lora_predictions.csv
```

Run the augmented adapter, if trained:

```bash
python src/infer_lora.py --adapter-path models/lora_aug_adapter --output results/predictions/lora_aug_predictions.csv
```

Apply post-processing to the augmented LoRA predictions:

```bash
python src/postprocess.py
```

## Evaluation

Compute aggregate WER/CER and per-sample metrics:

```bash
python src/evaluate.py
```

Generate error analysis tables and plots:

```bash
python src/error_analysis.py
```

Generate the PDF report:

```bash
python app/generate_report.py
```

Key output files:

- `results/predictions/*.csv`
- `results/metrics/final_comparison.json`
- `results/metrics/per_sample_metrics.csv`
- `results/error_examples/error_examples.csv`
- `results/plots/*.png`
- `report/autolyrics_report.pdf`

## Current Results

The current workspace includes baseline and standard LoRA predictions on 192 test clips:

| System | WER | CER | Avg latency |
| --- | ---: | ---: | ---: |
| Baseline Whisper | 72.82% | 49.46% | 1529.41 ms |
| LoRA Whisper | 57.61% | 38.19% | 1753.67 ms |

The standard LoRA model gives a 20.89% relative WER reduction over the baseline in the current run. Augmented and post-processed evaluation paths are implemented, but their result files are not present in the current workspace.

## Gradio Demo

Launch the interactive demo:

```bash
python app/gradio_app.py
```

The UI lets you upload or record audio, optionally paste ground-truth lyrics, and compare:

- Baseline Whisper
- LoRA Whisper
- LoRA + post-processing

The demo loads `models/lora_adapter/` first, falling back to `models/lora_aug_adapter/` if available.

## Notes

- `data/`, `models/`, and `results/` are ignored by git because they contain generated artifacts, model weights, predictions, and logs.
- The project uses song-wise splitting to avoid leakage between train, validation, and test sets.
- Inference defaults to `max_new_tokens=64` to keep CPU runs practical.
- The Gradio app can launch even if model loading fails, but transcription will only work after a LoRA adapter exists in `models/`.
