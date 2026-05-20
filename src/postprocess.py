"""
postprocess.py — Post-process Whisper transcription outputs for singing lyrics.

Applies a multi-stage cleaning pipeline to raw hypothesis text and saves the
results alongside the original predictions.

Pipeline stages:
  1. Basic normalization (lowercase, strip punctuation except apostrophes, collapse whitespace)
  2. Vowel elongation cleanup (dictionary + regex fallback)
  3. Accidental repetition cleanup (reduce non-filler word runs of 4+)
  4. Vocal filler normalization (standardise oh/ooh/ah/aah/hmm/nah patterns)
  5. Lyric line formatting (break into ~8-word lines)
"""

import re
import os
import string
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Project root is one level above the src/ directory that contains this file.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ============================= STAGE 2 DATA ================================

# Dictionary mapping common singing-elongated spellings to their clean forms.
ELONGATION_MAP = {
    "looove": "love", "loove": "love", "looooove": "love",
    "feeeel": "feel", "feeel": "feel",
    "seeee": "see", "seee": "see",
    "youuuu": "you", "youuu": "you",
    "meee": "me", "meeee": "me",
    "sooo": "so", "soooo": "so",
    "tooo": "too", "toooo": "too",
    "nooo": "no", "noooo": "no",
    "gooo": "go", "goooo": "go",
    "baaby": "baby", "baaaby": "baby",
    "pleease": "please", "pleeease": "please",
    "neeed": "need", "neeeed": "need",
    "freeee": "free", "freee": "free",
    "heeeey": "hey", "heeey": "hey",
    "yeeeah": "yeah", "yeeah": "yeah",
    "niight": "night", "niiight": "night",
    "liight": "light", "liiight": "light",
    "tiime": "time", "tiiime": "time",
    "liife": "life", "liiife": "life",
    "riight": "right", "riiight": "right",
    "awaay": "away", "awaaay": "away",
    "staaay": "stay", "staay": "stay",
    "daaay": "day", "daay": "day",
}

# Elongated words that are legitimate and should be left alone.
VALID_ELONGATED = {"ooh", "aah", "hmm", "nah", "shh", "ohh"}

# ============================= STAGE 3 DATA ================================

# Filler / chant words whose repetitions are intentional and should be kept.
FILLER_WORDS = {
    "na", "la", "oh", "ooh", "ah", "yeah", "baby",
    "hey", "whoa", "no", "da", "do", "sha",
}

# ========================== CLEANING PIPELINE ==============================


def _stage1_basic_normalisation(text: str) -> str:
    """Stage 1 — Lowercase, strip punctuation (keep apostrophes), collapse whitespace."""
    # Lowercase
    text = text.lower()

    # Build a set of punctuation characters to remove (everything except apostrophe)
    punct_to_remove = set(string.punctuation) - {"'"}
    # Remove each unwanted punctuation character
    text = text.translate(str.maketrans("", "", "".join(punct_to_remove)))

    # Collapse multiple spaces into one and strip edges
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _stage2_vowel_elongation(text: str) -> str:
    """Stage 2 — Replace singing-elongated words using a dictionary, then a
    regex fallback that compresses any character repeated 3+ times to 1."""
    words = text.split()
    cleaned = []
    for word in words:
        if word in ELONGATION_MAP:
            # Direct dictionary hit
            cleaned.append(ELONGATION_MAP[word])
        elif word in VALID_ELONGATED:
            # Legitimate elongated filler — leave untouched
            cleaned.append(word)
        else:
            # Fallback: compress runs of 3+ identical characters to 1.
            # Natural doubles (e.g. "see", "too", "feel") have only 2
            # consecutive repeats and are therefore safe from this regex.
            cleaned.append(re.sub(r"(.)\1{2,}", r"\1", word))
    return " ".join(cleaned)


def _stage3_repetition_cleanup(text: str) -> str:
    """Stage 3 — Reduce accidental consecutive repetitions of non-filler words.

    Rules:
      - Filler words: keep ALL repetitions.
      - Non-filler repeated exactly 3 times: keep all 3 (may be intentional).
      - Non-filler repeated 4+ times: reduce to 2 occurrences.
    """
    words = text.split()
    if not words:
        return text

    result: list[str] = []
    i = 0
    while i < len(words):
        current = words[i]
        # Count the length of the consecutive run of `current`
        run_length = 1
        while i + run_length < len(words) and words[i + run_length] == current:
            run_length += 1

        if current in FILLER_WORDS:
            # Keep every occurrence of filler words
            result.extend([current] * run_length)
        elif run_length >= 4:
            # Non-filler with 4+ repeats → reduce to 2
            result.extend([current] * 2)
        else:
            # 1, 2, or 3 repeats of a non-filler → keep as-is
            result.extend([current] * run_length)

        i += run_length

    return " ".join(result)


def _stage4_filler_normalisation(text: str) -> str:
    """Stage 4 — Normalise elongated vocal fillers to standard forms.

    Patterns handled (applied in order):
      oo+h+  → ooh       (e.g. ooohhh → ooh)
      oh+    → oh        (e.g. ohhh   → oh)
      aa+h+  → aah       (e.g. aaahh  → aah)
      ah+    → ah        (e.g. ahhh   → ah)
      hm+    → hmm       (e.g. hmmmm  → hmm)
      na+h*  → nah (if length > 3, else keep)
    """
    # ooh-family: two or more o's followed by one or more h's
    text = re.sub(r"\boo+h+\b", "ooh", text)
    # oh-family: single o followed by one or more h's
    text = re.sub(r"\boh+\b", "oh", text)

    # aah-family: two or more a's followed by one or more h's
    text = re.sub(r"\baa+h+\b", "aah", text)
    # ah-family: single a followed by one or more h's
    text = re.sub(r"\bah+\b", "ah", text)

    # hmm-family
    text = re.sub(r"\bhm+\b", "hmm", text)

    # nah-family: keep short forms (≤3 chars) as-is, normalise longer ones
    def _normalise_nah(match: re.Match) -> str:
        token = match.group(0)
        return token if len(token) <= 3 else "nah"

    text = re.sub(r"\bna+h*\b", _normalise_nah, text)

    return text


def _stage5_line_formatting(text: str) -> str:
    """Stage 5 — Break the cleaned text into lyric lines of ~8 words each.

    If the total word count is ≤10 the text is returned as a single line.
    Otherwise words are grouped into lines of 8, with the last line allowed
    to be between 6 and 10 words so that we avoid very short trailing lines.
    """
    words = text.split()
    if len(words) <= 10:
        return " ".join(words)

    target = 8  # target words per line
    lines: list[str] = []
    i = 0
    while i < len(words):
        remaining = len(words) - i
        if remaining <= 10:
            # Everything left fits comfortably on one final line
            lines.append(" ".join(words[i:]))
            break
        lines.append(" ".join(words[i : i + target]))
        i += target

    return "\n".join(lines)


# ========================= PUBLIC API ======================================


def clean_lyric_output(text: str) -> str:
    """Apply the full 5-stage cleaning pipeline to a raw hypothesis string.

    Parameters
    ----------
    text : str
        Raw transcription hypothesis from the Whisper model.

    Returns
    -------
    str
        Cleaned and formatted lyric text.
    """
    # Handle missing / empty input gracefully
    if not isinstance(text, str) or not text.strip():
        return ""

    text = _stage1_basic_normalisation(text)
    text = _stage2_vowel_elongation(text)
    text = _stage3_repetition_cleanup(text)
    text = _stage4_filler_normalisation(text)
    text = _stage5_line_formatting(text)
    return text


# ========================= MAIN SCRIPT =====================================


def main() -> None:
    """Load predictions CSV, apply cleaning, save post-processed results."""

    # ----- paths -----------------------------------------------------------
    input_path = PROJECT_ROOT / "results" / "predictions" / "lora_aug_predictions.csv"
    output_dir = PROJECT_ROOT / "results" / "predictions"
    output_path = output_dir / "lora_aug_postprocessed_predictions.csv"

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # ----- load ------------------------------------------------------------
    print(f"Loading predictions from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"  Loaded {len(df)} samples.")

    # ----- apply cleaning --------------------------------------------------
    df["hypothesis_cleaned"] = df["hypothesis"].apply(clean_lyric_output)

    # ----- save ------------------------------------------------------------
    df.to_csv(output_path, index=False)
    print(f"  Saved post-processed predictions to: {output_path}")

    # ----- summary ---------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Post-processing complete — {len(df)} samples processed.")
    print(f"{'=' * 60}\n")

    # Show before/after for the first 3 samples
    n_preview = min(3, len(df))
    for idx in range(n_preview):
        row = df.iloc[idx]
        print(f"--- Sample {idx + 1} (song_id={row['song_id']}) ---")
        print(f"  BEFORE: {row['hypothesis']}")
        print(f"  AFTER:\n{row['hypothesis_cleaned']}\n")


if __name__ == "__main__":
    main()
