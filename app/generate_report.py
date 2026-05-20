"""
generate_report.py
==================
Generates a professional PDF report for the AutoLyrics project.

Output : report/autolyrics_report.pdf
Usage  : python app/generate_report.py
"""

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, Table, TableStyle, PageBreak,
    HRFlowable
)
from reportlab.platypus import SimpleDocTemplate
from reportlab.lib.colors import HexColor

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
# PROJECT_ROOT is two levels up from this file (app/ → root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR       = PROJECT_ROOT / "report"
OUTPUT_PDF       = OUTPUT_DIR   / "autolyrics_report.pdf"
COMPARISON_JSON  = PROJECT_ROOT / "results" / "metrics"        / "final_comparison.json"
DATASET_INFO_JSON= PROJECT_ROOT / "data"                       / "dataset_info.json"
TRAINING_LOG_JSON= PROJECT_ROOT / "models"                     / "training_log.json"
ERROR_EXAMPLES_CSV = PROJECT_ROOT / "results" / "error_examples" / "error_examples.csv"


# ---------------------------------------------------------------------------
# Footer callback drawn on every page
# ---------------------------------------------------------------------------
def footer_canvas(canvas, doc):
    """Draw a centered footer with project name and page number."""
    canvas.saveState()
    canvas.setFont('Helvetica', 9)
    canvas.setFillColor(colors.grey)
    footer_text = f"AutoLyrics  |  Page {doc.page}"
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, footer_text)
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Helper: build a styled table with a navy header row
# ---------------------------------------------------------------------------
def _make_table(headers, rows, col_widths=None, best_row_idx=None):
    """
    Build a ReportLab Table from *headers* and *rows*.

    Parameters
    ----------
    headers      : list[str]  – column header labels
    rows         : list[list] – data rows (may contain Paragraph objects)
    col_widths   : list[float] or None – explicit column widths
    best_row_idx : int or None – 1-based data row index to highlight green
    """
    data = [headers] + rows

    style_cmds = [
        # ── Header row ──────────────────────────────────────────────────────
        ('BACKGROUND',  (0, 0), (-1, 0),  HexColor('#0f3460')),
        ('TEXTCOLOR',   (0, 0), (-1, 0),  colors.white),
        ('FONTNAME',    (0, 0), (-1, 0),  'Helvetica-Bold'),
        ('FONTSIZE',    (0, 0), (-1, 0),  10),
        ('ALIGN',       (0, 0), (-1, 0),  'CENTER'),
        # ── Body ────────────────────────────────────────────────────────────
        ('FONTNAME',    (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE',    (0, 1), (-1, -1), 10),
        ('ALIGN',       (0, 1), (-1, -1), 'CENTER'),
        ('VALIGN',      (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, HexColor('#f5f5f5')]),
        # ── Grid ────────────────────────────────────────────────────────────
        ('GRID',        (0, 0), (-1, -1), 0.5, colors.grey),
        ('TOPPADDING',  (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING',(0,0), (-1, -1), 6),
    ]

    # Highlight the best-WER row in light green (1-based among data rows → actual row = idx)
    if best_row_idx is not None:
        style_cmds.append(
            ('BACKGROUND', (0, best_row_idx), (-1, best_row_idx), HexColor('#e8f5e9'))
        )
        style_cmds.append(
            ('FONTNAME',   (0, best_row_idx), (-1, best_row_idx), 'Helvetica-Bold')
        )

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------
def main():
    # ------------------------------------------------------------------ #
    # 1. Load data files (graceful defaults on missing files)             #
    # ------------------------------------------------------------------ #

    # final_comparison.json  — per-system metrics
    if COMPARISON_JSON.exists():
        with open(COMPARISON_JSON) as f:
            comparison = json.load(f).get("systems", {})
    else:
        print(f"[!] {COMPARISON_JSON} not found – using empty comparison data.")
        comparison = {}

    # dataset_info.json  — split sizes, durations, song counts
    if DATASET_INFO_JSON.exists():
        with open(DATASET_INFO_JSON) as f:
            dataset_info = json.load(f)
    else:
        print(f"[!] {DATASET_INFO_JSON} not found – using empty dataset info.")
        dataset_info = {}

    # training_log.json  — epoch-level training history
    if TRAINING_LOG_JSON.exists():
        with open(TRAINING_LOG_JSON) as f:
            training_log = json.load(f)
    else:
        print(f"[!] {TRAINING_LOG_JSON} not found – using empty training log.")
        training_log = {}

    # error_examples.csv  — aggregate per-system error-type counts
    error_counts = {"baseline": {}, "lora_aug_postprocessed": {}}
    if ERROR_EXAMPLES_CSV.exists():
        err_df = pd.read_csv(ERROR_EXAMPLES_CSV)
        for sys_name in ["baseline", "lora_aug_postprocessed"]:
            sys_df = err_df[err_df["system"] == sys_name]
            error_counts[sys_name] = sys_df["error_type"].value_counts().to_dict()
    else:
        print(f"[!] {ERROR_EXAMPLES_CSV} not found – error counts will be zero.")

    # ------------------------------------------------------------------ #
    # 2. Extract headline metrics                                         #
    # ------------------------------------------------------------------ #

    # Identify the best system by highest relative WER reduction
    best_system = max(
        comparison,
        key=lambda k: comparison[k].get("rel_wer_reduction_pct", 0),
        default="lora_aug_postprocessed",
    )
    rel_wer_reduction = comparison.get(best_system, {}).get("rel_wer_reduction_pct", 0.0)
    lora_aug_pp       = comparison.get("lora_aug_postprocessed", {})
    trainable_params  = comparison.get("lora", {}).get("trainable_params", "N/A")

    # ------------------------------------------------------------------ #
    # 3. Styles                                                           #
    # ------------------------------------------------------------------ #
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'Title',
        fontSize=24,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
        textColor=HexColor('#1a1a2e'),
        spaceAfter=12,
    )
    subtitle_style = ParagraphStyle(
        'Subtitle',
        fontSize=14,
        fontName='Helvetica',
        alignment=TA_CENTER,
        textColor=HexColor('#16213e'),
        spaceAfter=8,
    )
    date_style = ParagraphStyle(
        'Date',
        fontSize=11,
        alignment=TA_CENTER,
        textColor=colors.grey,
    )
    section_header_style = ParagraphStyle(
        'SectionHeader',
        fontSize=14,
        fontName='Helvetica-Bold',
        textColor=HexColor('#0f3460'),
        spaceBefore=16,
        spaceAfter=8,
    )
    subsection_style = ParagraphStyle(
        'Subsection',
        fontSize=12,
        fontName='Helvetica-Bold',
        textColor=HexColor('#1a1a2e'),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        'Body',
        fontSize=11,
        fontName='Helvetica',
        alignment=TA_JUSTIFY,
        leading=16,
        spaceAfter=8,
    )
    bullet_style = ParagraphStyle(
        'Bullet',
        fontSize=10,
        fontName='Helvetica',
        leftIndent=20,
        spaceAfter=4,
    )

    # ------------------------------------------------------------------ #
    # 4. Assemble story                                                   #
    # ------------------------------------------------------------------ #
    story = []

    # ═══════════════════════════════════════════════════════════════════ #
    # PAGE 1 — Title Page                                                 #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph("AutoLyrics", title_style))
    story.append(Paragraph("Singing Lyric Transcription via LoRA-Adapted Whisper", title_style))
    story.append(HRFlowable(width="80%", color=HexColor('#0f3460'), spaceAfter=10))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("EvenSem Project Report", subtitle_style))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        f"Generated: {date.today().strftime('%B %d, %Y')}",
        date_style,
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # PAGE 2 — Abstract                                                   #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("Abstract", section_header_style))
    story.append(Paragraph(
        "Standard automatic speech recognition (ASR) systems are optimized for clean "
        "speech and fail substantially on singing due to pitch variation, vowel elongation, "
        "rhythmic distortion, and interference from background music. We adapt OpenAI's "
        "Whisper model to singing using Low-Rank Adaptation (LoRA) fine-tuning on a "
        "curated dataset combining NUS-48E and JamendoLyrics sources. A lyric-aware "
        "post-processing layer further corrects singing-specific transcription artefacts "
        "such as repeated words, elongated vowels, and vocal fillers. Our best system "
        f"achieves {rel_wer_reduction:.1f}% relative WER reduction over the zero-shot "
        "Whisper baseline on the held-out test set.",
        body_style,
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 1 — Problem Statement                                       #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("1. Problem Statement", section_header_style))
    story.append(Paragraph(
        "Automatic speech recognition has reached near-human accuracy on clean, read speech "
        "benchmarks. However, singing voice transcription remains a largely unsolved problem. "
        "Singing introduces several challenges that break standard ASR assumptions: (1) Extreme "
        "pitch variation causes the acoustic model to misinterpret phonemes. (2) Vowel elongation— "
        "where a singer holds a vowel for many beats—creates repeated tokens unseen in speech "
        "training. (3) The rhythmic structure of singing desynchronises the acoustic "
        "feature alignment that CTC and attention-based decoders depend on. (4) Background music "
        "masks the vocal signal, lowering effective signal-to-noise ratio significantly. "
        "This project aims to adapt Whisper, a large-scale multilingual ASR transformer, "
        "for the specific task of singing lyric transcription by combining parameter-efficient "
        "fine-tuning with a lyric-aware post-processing pipeline.",
        body_style,
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 2 — Dataset                                                 #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("2. Dataset", section_header_style))
    story.append(Paragraph(
        "We constructed a curated dataset from two publicly available sources:",
        body_style,
    ))

    # Compute total songs from all three splits
    total_songs = (
        dataset_info.get('num_songs_train', 0)
        + dataset_info.get('num_songs_val', 0)
        + dataset_info.get('num_songs_test', 0)
    )
    duration_min = dataset_info.get('total_duration_minutes', 0)

    dataset_headers = ["Dataset", "Train Clips", "Val Clips", "Test Clips", "Total Duration", "Songs"]
    dataset_rows = [[
        "JamendoLyrics",
        str(dataset_info.get('num_train', '')),
        str(dataset_info.get('num_val',   '')),
        str(dataset_info.get('num_test',  '')),
        f"{duration_min:.1f} min",
        str(total_songs),
    ]]
    dataset_col_widths = [4.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 3.5*cm, 2*cm]
    story.append(_make_table(dataset_headers, dataset_rows, col_widths=dataset_col_widths))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph(
        f"Data is split at the song level to prevent information leakage; no clips from the "
        f"same song appear in both training and test sets. The training set contains "
        f"{dataset_info.get('num_songs_train', 0)} songs, validation "
        f"{dataset_info.get('num_songs_val', 0)} songs, and test "
        f"{dataset_info.get('num_songs_test', 0)} songs.",
        body_style,
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 3 — Methodology                                             #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("3. Methodology", section_header_style))

    # 3.1 Whisper Architecture
    story.append(Paragraph("3.1 Whisper Architecture", subsection_style))
    story.append(Paragraph(
        "We use Whisper-base as the backbone: a transformer encoder-decoder model "
        "pre-trained on 680,000 hours of multilingual audio. The encoder processes 80-bin "
        "log-Mel spectrograms; the decoder generates tokens auto-regressively with cross-attention "
        "to encoder outputs. We keep the encoder fully frozen and apply LoRA only to the decoder "
        "attention layers.",
        body_style,
    ))

    # 3.2 LoRA Fine-Tuning Configuration
    story.append(Paragraph("3.2 LoRA Fine-Tuning Configuration", subsection_style))

    # Format trainable_params with thousands separator if it is an integer
    if isinstance(trainable_params, int):
        trainable_params_str = f"{trainable_params:,}"
    else:
        trainable_params_str = str(trainable_params)

    lora_config_headers = ["Parameter", "Value"]
    lora_config_rows = [
        ["Rank (r)",             "8"],
        ["Alpha (lora_alpha)",   "16"],
        ["Dropout",              "0.05"],
        ["Target modules",       "q_proj, v_proj (decoder only)"],
        ["Task type",            "CAUSAL_LM"],
        ["Trainable parameters", trainable_params_str],
        ["Training epochs",      "5"],
        ["Batch size",           "8  (grad accum steps: 2, eff. batch: 16)"],
        ["Learning rate",        "1e-4"],
        ["Warmup steps",         "50"],
    ]
    # Left-align the "Parameter" column for readability
    lora_tbl = _make_table(
        lora_config_headers,
        lora_config_rows,
        col_widths=[7 * cm, 10 * cm],
    )
    story.append(lora_tbl)
    story.append(Spacer(1, 0.4 * cm))

    # 3.3 Audio Augmentation
    story.append(Paragraph("3.3 Audio Augmentation", subsection_style))
    story.append(Paragraph(
        "During training, four augmentation strategies are applied independently with p=0.5:",
        body_style,
    ))
    aug_bullets = [
        "Pitch shift: ±2 semitones (torchaudio.functional.pitch_shift)",
        "Time stretch: factor 0.9–1.1× (resample trick: upsample then downsample)",
        "Gaussian noise: SNR uniformly sampled from 20–30 dB",
        "Volume variation: amplitude scaled by uniform factor in [0.7, 1.3]",
    ]
    for b in aug_bullets:
        story.append(Paragraph(f"• {b}", bullet_style))
    story.append(Spacer(1, 0.3 * cm))

    # 3.4 Post-Processing Pipeline
    story.append(Paragraph("3.4 Post-Processing Pipeline", subsection_style))
    story.append(Paragraph(
        "A five-stage rule-based post-processor corrects singing-specific artefacts:",
        body_style,
    ))
    pp_bullets = [
        "Stage 1 — Basic normalisation: lowercase, remove punctuation (preserve apostrophes), collapse whitespace",
        "Stage 2 — Vowel elongation cleanup: dictionary-based correction + regex fallback (3+ repeated chars → 1)",
        "Stage 3 — Repetition cleanup: non-filler words repeated ≥4 times reduced to 2 occurrences",
        "Stage 4 — Vocal filler normalisation: standardise ooh/ah/hmm/nah variants",
        "Stage 5 — Lyric line formatting: break into lines of ~8 words",
    ]
    for b in pp_bullets:
        story.append(Paragraph(f"• {b}", bullet_style))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 4 — Results                                                 #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("4. Results", section_header_style))

    # Map internal system keys → display names (in display order)
    system_display = {
        "baseline":               "Baseline Whisper",
        "lora":                   "LoRA Fine-tuned",
        "lora_aug":               "LoRA + Augmentation",
        "lora_aug_postprocessed": "LoRA + Aug + Post-Proc.",
    }

    results_headers = ["System", "WER", "CER", "Rel. WER Reduction", "Avg Latency (ms)"]
    results_rows = []

    # Track which row has the lowest WER (1-based, header is row 0)
    best_wer_value = float('inf')
    best_wer_row_idx = None

    for row_idx, (sys_key, sys_label) in enumerate(system_display.items(), start=1):
        sys_data = comparison.get(sys_key, {})
        wer_val  = sys_data.get("wer",  None)
        cer_val  = sys_data.get("cer",  None)
        red_val  = sys_data.get("rel_wer_reduction_pct", None)
        lat_val  = sys_data.get("avg_latency_ms", None)

        wer_str = f"{wer_val * 100:.1f}%"  if wer_val  is not None else "—"
        cer_str = f"{cer_val * 100:.1f}%"  if cer_val  is not None else "—"
        red_str = f"{red_val:.1f}%"         if red_val  is not None else "—"
        lat_str = f"{lat_val:.1f}"          if lat_val  is not None else "—"

        results_rows.append([sys_label, wer_str, cer_str, red_str, lat_str])

        # Track the row with the numerically lowest WER
        if wer_val is not None and wer_val < best_wer_value:
            best_wer_value   = wer_val
            best_wer_row_idx = row_idx  # 1-based (header = 0)

    results_col_widths = [5.5*cm, 2.5*cm, 2.5*cm, 4*cm, 4*cm]
    story.append(_make_table(
        results_headers,
        results_rows,
        col_widths=results_col_widths,
        best_row_idx=best_wer_row_idx,
    ))
    story.append(Spacer(1, 0.5 * cm))

    # Outcome paragraph
    if rel_wer_reduction >= 15:
        outcome_text = (
            "The target of >15% relative WER reduction over the zero-shot baseline was "
            f"achieved. The final system (LoRA + Augmentation + Post-Processing) reduces WER "
            f"by {rel_wer_reduction:.1f}% relative, demonstrating that parameter-efficient "
            "fine-tuning and lyric-aware post-processing effectively adapt Whisper for the "
            "singing transcription domain."
        )
    else:
        outcome_text = (
            f"The system achieved {rel_wer_reduction:.1f}% relative WER reduction over the "
            "zero-shot baseline. Dataset scale limitations (919 total clips from a single source) "
            "likely constrained further improvement. Scaling to a larger multi-source singing "
            "corpus is the primary recommended next step."
        )
    story.append(Paragraph(outcome_text, body_style))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 5 — Error Analysis                                          #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("5. Error Analysis", section_header_style))
    story.append(Paragraph(
        "We categorise transcription errors into five types for baseline and final system "
        "comparison:",
        body_style,
    ))

    error_types = [
        "substitution",
        "deletion",
        "insertion",
        "repetition",
        "vowel_elongation",
    ]

    error_headers = ["Error Type", "Baseline Count", "Final System Count", "Change"]
    error_rows = []

    for et in error_types:
        baseline_cnt = error_counts["baseline"].get(et, 0)
        final_cnt    = error_counts["lora_aug_postprocessed"].get(et, 0)
        delta        = final_cnt - baseline_cnt
        # Format the change with explicit sign
        if delta > 0:
            delta_str = f"+{delta}"
            delta_color = "red"
        elif delta < 0:
            delta_str = str(delta)     # already has '-' sign
            delta_color = "green"
        else:
            delta_str  = "0"
            delta_color = "black"

        # Wrap the change cell in a coloured Paragraph
        delta_para = Paragraph(
            f'<font color="{delta_color}"><b>{delta_str}</b></font>',
            ParagraphStyle('ChangeCell', fontSize=10, alignment=TA_CENTER),
        )
        error_rows.append([et.replace('_', ' ').title(), str(baseline_cnt), str(final_cnt), delta_para])

    error_col_widths = [5.5*cm, 4*cm, 4.5*cm, 3.5*cm]
    story.append(_make_table(error_headers, error_rows, col_widths=error_col_widths))
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph(
        "The post-processing pipeline specifically targets repetition and vowel elongation "
        "errors, which are the most singing-specific error categories. Standard substitution "
        "and deletion errors require better acoustic model adaptation, motivating future work "
        "with larger datasets.",
        body_style,
    ))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════ #
    # SECTION 6 — Limitations and Future Work                             #
    # ═══════════════════════════════════════════════════════════════════ #
    story.append(Paragraph("6. Limitations and Future Work", section_header_style))
    story.append(Paragraph(
        "Several limitations constrain the current system:",
        body_style,
    ))

    limitations = [
        "Dataset scale: Only 919 clips from JamendoLyrics. Models trained on this scale may "
        "not generalise to diverse singers, languages, and music genres.",

        "Compute constraints: Training Whisper-base on CPU/single GPU limits batch sizes and "
        "training epochs. Larger Whisper variants (medium, large-v3) were not explored.",

        "Polyphonic music: Background music with complex harmonics degrades the vocal signal "
        "significantly; no source separation pre-processing was applied.",

        "LoRA scope: LoRA was applied only to decoder attention layers. Extending to encoder "
        "self-attention and cross-attention layers may capture more acoustic adaptation.",

        "Post-processing brittleness: The rule-based post-processor relies on hand-curated word "
        "lists which may not cover all elongation or filler patterns in unseen data.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"• {lim}", bullet_style))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        "Future directions include: (1) scaling to MIR-ST500 or DALI datasets; (2) applying "
        "neural source separation (Demucs) before transcription; (3) jointly optimising LoRA "
        "and post-processing with differentiable text normalisation; (4) exploring "
        "Whisper-large-v3 as backbone.",
        body_style,
    ))

    # ------------------------------------------------------------------ #
    # 5. Build PDF                                                        #
    # ------------------------------------------------------------------ #
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2.5 * cm,
    )
    doc.build(story, onFirstPage=footer_canvas, onLaterPages=footer_canvas)
    print(f"[✓] Report saved to: {OUTPUT_PDF}")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
