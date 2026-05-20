"""
Prepare AutoLyrics singing transcription data.

This script only does data preparation:
1. Find NUS-48E and Jamendo/Jam-ALT audio-text pairs.
2. Standardize audio to 16 kHz mono WAV with peak normalization.
3. Clean lyric transcripts.
4. Split by song_id, not by random clip.
5. Save metadata.csv, dataset_info.json, and a Hugging Face DatasetDict.

Run a scan without writing anything:
    python src/prepare_dataset.py --dry-run

Build the dataset:
    python src/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


TARGET_SAMPLE_RATE = 16_000
RANDOM_SEED = 42
TARGET_PEAK_DBFS = -3.0
TARGET_PEAK_AMPLITUDE = float(10 ** (TARGET_PEAK_DBFS / 20.0))

AUDIO_EXTS = {".wav", ".mp3", ".flac"}
TEXT_EXTS = {".txt"}
SPLIT_NAMES = ("train", "val", "test")

METADATA_COLUMNS = [
    "audio_path",
    "transcript",
    "duration_sec",
    "dataset_name",
    "singer_id",
    "song_id",
    "chunk_id",
    "split",
]


@dataclass(frozen=True)
class AudioTextPair:
    """One raw audio file and its transcript source."""

    dataset_name: str
    audio_path: Path
    singer_id: str
    song_id: str
    original_stem: str
    transcript_path: Path | None = None
    transcript_text: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare singing lyric transcription data for AutoLyrics."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw"),
        help="Canonical raw data root. Defaults to data/raw.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data"),
        help="Output root for processed audio, metadata, and DatasetDict.",
    )
    parser.add_argument(
        "--nus-root",
        type=Path,
        default=None,
        help="Optional explicit NUS-48E root.",
    )
    parser.add_argument(
        "--jamendo-root",
        type=Path,
        default=None,
        help="Optional explicit Jamendo/Jam-ALT root.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only scan folders and print pairing summary. Do not process audio.",
    )
    return parser.parse_args()


def normalize_name(value: str) -> str:
    """Normalize names for loose folder matching."""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def safe_stem(value: str, max_len: int = 90) -> str:
    """Create a short Windows-safe filename stem."""
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (value or "clip")[:max_len]


def short_hash(path: Path) -> str:
    """Small stable suffix for avoiding accidental filename collisions."""
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()
    return digest[:8]


def path_for_csv(path: Path, base: Path) -> str:
    """Store project-relative paths when possible."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def read_text_file(path: Path) -> str:
    """Read lyric text while tolerating common encodings."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="ignore")


def clean_transcript(text: str) -> str:
    """Clean lyric text while preserving real word repetitions and apostrophes."""
    text = "" if text is None else str(text)
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")

    # Remove timestamps such as [00:12], (00:12), [01:02.5], or (00:01:02).
    timestamp = r"[\[\(]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s*[\]\)]"
    text = re.sub(timestamp, " ", text)

    # Remove common section labels. This intentionally does not remove repeated
    # lyric words, only bracketed/parenthesized directions.
    annotation_words = (
        "chorus",
        "verse",
        "intro",
        "outro",
        "bridge",
        "hook",
        "pre chorus",
        "pre-chorus",
        "post chorus",
        "refrain",
        "instrumental",
        "solo",
        "interlude",
        "repeat",
    )
    annotation_pattern = (
        r"[\[\(]\s*(?:"
        + "|".join(re.escape(word) for word in annotation_words)
        + r")\b[^\]\)]*[\]\)]"
    )
    text = re.sub(annotation_pattern, " ", text, flags=re.IGNORECASE)

    # Remove punctuation except apostrophes. Apostrophes matter for words like
    # "don't", while commas, periods, quotes, brackets, etc. are not useful for
    # Whisper transcript targets.
    text = "".join(
        char
        if char == "'" or not unicodedata.category(char).startswith("P")
        else " "
        for char in text
    )

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def looks_like_phone_alignment(text: str) -> bool:
    """Detect NUS-style phone-level annotation files, not lyric transcripts."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if len(lines) < 3:
        return False

    alignment_lines = 0
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue

        try:
            float(parts[0])
            float(parts[1])
        except ValueError:
            continue

        alignment_lines += 1

    return alignment_lines / len(lines) >= 0.70


def is_audio(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTS


def is_text(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in TEXT_EXTS


def has_path_part(path: Path, names: set[str]) -> bool:
    parts = {part.lower() for part in path.parts}
    return bool(parts & names)


def find_matching_text(
    audio_path: Path,
    search_roots: Iterable[Path],
    warnings: list[str],
) -> Path | None:
    """Find a same-stem .txt transcript near an audio file."""
    candidates: list[Path] = [audio_path.with_suffix(".txt")]

    for root in search_roots:
        candidates.append(root / "lyrics" / f"{audio_path.stem}.txt")
        candidates.append(root / "Lyrics" / f"{audio_path.stem}.txt")

    existing = []
    seen = set()
    for candidate in candidates:
        if candidate.exists() and candidate.resolve() not in seen:
            existing.append(candidate)
            seen.add(candidate.resolve())

    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        warnings.append(
            f"WARNING: multiple transcripts for {audio_path}; using {existing[0]}"
        )
        return existing[0]

    warnings.append(f"WARNING: no matching .txt transcript for {audio_path}; skipped")
    return None


def discover_candidate_root(
    explicit_root: Path | None,
    canonical_root: Path,
    project_root: Path,
    keywords: tuple[str, ...],
) -> Path | None:
    """Prefer explicit/canonical paths, then search shallow project folders."""
    if explicit_root is not None:
        return explicit_root if explicit_root.exists() else None

    if canonical_root.exists():
        return canonical_root

    normalized_keywords = tuple(normalize_name(word) for word in keywords)
    candidates: list[Path] = []

    for path in [project_root, *project_root.glob("*"), *project_root.glob("*/*")]:
        if not path.is_dir():
            continue
        normalized = normalize_name(path.name)
        if all(keyword in normalized for keyword in normalized_keywords):
            candidates.append(path)

    return sorted(candidates, key=lambda item: len(item.parts))[0] if candidates else None


def discover_nus_pairs(root: Path | None) -> tuple[list[AudioTextPair], list[str]]:
    """Discover NUS-48E sung audio and matching lyric files."""
    pairs: list[AudioTextPair] = []
    warnings: list[str] = []

    if root is None or not root.exists():
        warnings.append("WARNING: NUS-48E root not found; skipped source")
        return pairs, warnings

    sing_dirs = [path for path in root.rglob("*") if path.is_dir() and path.name.lower() == "sing"]

    if sing_dirs:
        audio_files = []
        for sing_dir in sing_dirs:
            audio_files.extend(path for path in sing_dir.iterdir() if is_audio(path))
    else:
        # Fallback for slightly different layouts. Still skip spoken/read folders.
        audio_files = [
            path
            for path in root.rglob("*")
            if is_audio(path) and not has_path_part(path, {"speak", "spoken", "read"})
        ]

    used_texts: set[Path] = set()
    for audio_path in sorted(audio_files):
        if has_path_part(audio_path, {"speak", "spoken", "read"}):
            continue

        singer_root = audio_path.parent.parent if audio_path.parent.name.lower() == "sing" else audio_path.parent
        singer_id = singer_root.name
        transcript = find_matching_text(
            audio_path,
            search_roots=[audio_path.parent, singer_root],
            warnings=warnings,
        )
        if transcript is None:
            continue

        used_texts.add(transcript.resolve())
        song_id = f"NUS-48E_{safe_stem(audio_path.stem)}"
        pairs.append(
            AudioTextPair(
                dataset_name="NUS-48E",
                audio_path=audio_path,
                transcript_path=transcript,
                transcript_text=None,
                singer_id=singer_id,
                song_id=song_id,
                original_stem=audio_path.stem,
            )
        )

    text_files = [
        path
        for path in root.rglob("*.txt")
        if not has_path_part(path, {"speak", "spoken", "read"})
    ]
    for text_path in sorted(text_files):
        if text_path.resolve() not in used_texts and (
            text_path.with_suffix(".wav").exists()
            or text_path.with_suffix(".mp3").exists()
            or text_path.with_suffix(".flac").exists()
        ):
            warnings.append(f"WARNING: unmatched transcript file {text_path}; skipped")

    return pairs, warnings


def discover_jamendo_from_metadata(root: Path, warnings: list[str]) -> list[AudioTextPair]:
    """Support already-prepared Jam-ALT folders that have metadata.csv."""
    pairs: list[AudioTextPair] = []
    metadata_files = sorted(root.rglob("metadata.csv"))

    for metadata_path in metadata_files:
        try:
            metadata = pd.read_csv(metadata_path)
        except Exception as exc:
            warnings.append(f"WARNING: could not read {metadata_path}: {exc}")
            continue

        if "audio_path" not in metadata.columns or "transcript" not in metadata.columns:
            continue

        base_dir = metadata_path.parent
        for index, row in metadata.iterrows():
            raw_audio_path = Path(str(row["audio_path"]))
            audio_path = raw_audio_path if raw_audio_path.is_absolute() else base_dir / raw_audio_path
            if not audio_path.exists():
                warnings.append(f"WARNING: metadata audio path missing {audio_path}; skipped")
                continue

            song_name = row.get("song_name", audio_path.stem)
            song_id = f"jamendo_{safe_stem(song_name)}"
            pairs.append(
                AudioTextPair(
                    dataset_name="jamendo",
                    audio_path=audio_path,
                    transcript_path=None,
                    transcript_text=str(row["transcript"]),
                    singer_id="",
                    song_id=song_id,
                    original_stem=audio_path.stem,
                )
            )

    return pairs


def discover_jamendo_pairs(root: Path | None) -> tuple[list[AudioTextPair], list[str]]:
    """Discover Jamendo/Jam-ALT audio and matching lyric text."""
    pairs: list[AudioTextPair] = []
    warnings: list[str] = []

    if root is None or not root.exists():
        warnings.append("WARNING: Jamendo root not found; skipped source")
        return pairs, warnings

    audio_root = root / "audio" if (root / "audio").exists() else root
    audio_files = sorted(path for path in audio_root.rglob("*") if is_audio(path))

    used_texts: set[Path] = set()
    for audio_path in audio_files:
        search_roots = [audio_path.parent, root]
        if audio_path.parent.name.lower() == "audio":
            search_roots.append(audio_path.parent.parent)

        transcript = find_matching_text(audio_path, search_roots, warnings)
        if transcript is None:
            continue

        used_texts.add(transcript.resolve())
        song_id = f"jamendo_{safe_stem(audio_path.stem)}"
        pairs.append(
            AudioTextPair(
                dataset_name="jamendo",
                audio_path=audio_path,
                transcript_path=transcript,
                transcript_text=None,
                singer_id="",
                song_id=song_id,
                original_stem=audio_path.stem,
            )
        )

    if pairs:
        for text_path in sorted(path for path in root.rglob("*.txt") if is_text(path)):
            if text_path.resolve() not in used_texts:
                matching_audio = any((text_path.with_suffix(ext)).exists() for ext in AUDIO_EXTS)
                if matching_audio:
                    warnings.append(f"WARNING: unmatched transcript file {text_path}; skipped")
        return pairs, warnings

    # If there are no .txt lyric files, support the Jam-ALT processed layout from
    # the previous preparation step by reading metadata.csv transcripts.
    metadata_pairs = discover_jamendo_from_metadata(root, warnings)
    if metadata_pairs:
        metadata_audio_paths = {pair.audio_path.resolve() for pair in metadata_pairs}
        warnings = [
            warning
            for warning in warnings
            if not any(str(path) in warning for path in metadata_audio_paths)
        ]
        return metadata_pairs, warnings

    return pairs, warnings


def discover_all_pairs(args: argparse.Namespace) -> tuple[list[AudioTextPair], list[str]]:
    project_root = Path.cwd()
    raw_root = args.raw_root

    nus_root = discover_candidate_root(
        explicit_root=args.nus_root,
        canonical_root=raw_root / "NUS-48E",
        project_root=project_root,
        keywords=("nus", "48"),
    )
    jamendo_root = discover_candidate_root(
        explicit_root=args.jamendo_root,
        canonical_root=raw_root / "jamendo",
        project_root=project_root,
        keywords=("jamendo",),
    )

    pairs: list[AudioTextPair] = []
    warnings: list[str] = []

    print(f"NUS-48E root: {nus_root if nus_root else 'not found'}")
    print(f"Jamendo root: {jamendo_root if jamendo_root else 'not found'}")

    nus_pairs, nus_warnings = discover_nus_pairs(nus_root)
    jamendo_pairs, jamendo_warnings = discover_jamendo_pairs(jamendo_root)

    pairs.extend(nus_pairs)
    pairs.extend(jamendo_pairs)
    warnings.extend(nus_warnings)
    warnings.extend(jamendo_warnings)
    return pairs, warnings


def raw_transcript_for_pair(pair: AudioTextPair) -> str:
    """Read a pair transcript from a file or from metadata text."""
    if pair.transcript_text is not None:
        return pair.transcript_text
    if pair.transcript_path is None:
        return ""
    return read_text_file(pair.transcript_path)


def filter_non_lyric_pairs(
    pairs: list[AudioTextPair],
) -> tuple[list[AudioTextPair], list[str], int]:
    """Skip paired files whose transcripts are not usable lyric text."""
    usable_pairs: list[AudioTextPair] = []
    warnings: list[str] = []
    phone_alignment_skips: list[Path] = []
    empty_transcript_skips: list[Path] = []

    for pair in pairs:
        try:
            raw_text = raw_transcript_for_pair(pair)
        except Exception as exc:
            warnings.append(f"WARNING: could not read transcript for {pair.audio_path}: {exc}; skipped")
            continue

        if looks_like_phone_alignment(raw_text):
            phone_alignment_skips.append(pair.audio_path)
            continue

        if not clean_transcript(raw_text):
            empty_transcript_skips.append(pair.audio_path)
            continue

        usable_pairs.append(pair)

    if phone_alignment_skips:
        warnings.append(
            "WARNING: skipped "
            f"{len(phone_alignment_skips)} files whose .txt files look like "
            "phone-level alignments rather than lyric transcripts. "
            f"Example: {phone_alignment_skips[0]}"
        )
    if empty_transcript_skips:
        warnings.append(
            "WARNING: skipped "
            f"{len(empty_transcript_skips)} files with empty transcripts after cleaning. "
            f"Example: {empty_transcript_skips[0]}"
        )

    return usable_pairs, warnings, len(phone_alignment_skips) + len(empty_transcript_skips)


def import_audio_stack():
    """Import torchaudio only when audio processing is actually requested."""
    try:
        import torch
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "Audio processing requires torch and torchaudio. Install them before "
            "running without --dry-run, for example: pip install torch torchaudio"
        ) from exc

    return torch, torchaudio


def load_standardize_audio(audio_path: Path, torch, torchaudio):
    """Load, mono-mix, resample, trim silence, and normalize one audio file."""
    waveform, sample_rate = torchaudio.load(str(audio_path))
    waveform = waveform.float()

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )
        waveform = resampler(waveform)

    waveform = trim_leading_trailing_silence(waveform, torch, TARGET_SAMPLE_RATE)
    waveform = normalize_peak(waveform, torch)
    return waveform


def trim_leading_trailing_silence(waveform, torch, sample_rate: int):
    """Remove leading/trailing silence only when it is longer than 0.5 seconds."""
    min_silence_samples = int(0.5 * sample_rate)
    frame_size = max(1, int(0.05 * sample_rate))
    hop_size = max(1, int(0.01 * sample_rate))
    samples = waveform.squeeze(0)

    if samples.numel() < frame_size:
        return waveform

    frames = samples.unfold(0, frame_size, hop_size)
    rms = torch.sqrt(torch.mean(frames * frames, dim=1) + 1e-12)
    max_rms = float(rms.max().item())

    if max_rms <= 0:
        return waveform

    threshold = max(max_rms * 0.02, 1e-4)
    active_frames = torch.nonzero(rms > threshold).flatten()

    if active_frames.numel() == 0:
        return waveform

    start_sample = int(active_frames[0].item() * hop_size)
    end_sample = int(active_frames[-1].item() * hop_size + frame_size)
    end_sample = min(end_sample, waveform.shape[1])

    if start_sample <= min_silence_samples:
        start_sample = 0
    if waveform.shape[1] - end_sample <= min_silence_samples:
        end_sample = waveform.shape[1]

    if end_sample <= start_sample:
        return waveform

    return waveform[:, start_sample:end_sample]


def normalize_peak(waveform, torch):
    """Normalize peak volume to -3 dBFS without changing silent clips."""
    peak = torch.max(torch.abs(waveform))
    if float(peak.item()) <= 0:
        return waveform
    waveform = waveform * (TARGET_PEAK_AMPLITUDE / peak)
    return torch.clamp(waveform, -1.0, 1.0)


def make_chunks(waveform, sample_rate: int):
    """Return one full clip or overlapping 20 second chunks for long audio."""
    total_samples = waveform.shape[1]
    if total_samples <= int(30.0 * sample_rate):
        return [(0, waveform)]

    chunk_samples = int(20.0 * sample_rate)
    stride_samples = int(18.0 * sample_rate)
    min_chunk_samples = int(0.25 * sample_rate)

    chunks = []
    start = 0
    chunk_index = 0
    while start < total_samples:
        end = min(start + chunk_samples, total_samples)
        chunk = waveform[:, start:end]
        if chunk.shape[1] >= min_chunk_samples:
            chunks.append((chunk_index, chunk))
            chunk_index += 1
        if end >= total_samples:
            break
        start += stride_samples

    return chunks


def make_output_path(
    pair: AudioTextPair,
    chunk_index: int,
    num_chunks: int,
    output_root: Path,
    used_paths: set[Path],
) -> Path:
    """Build a deterministic processed WAV path without collisions."""
    processed_dir = output_root / "processed" / pair.dataset_name
    processed_dir.mkdir(parents=True, exist_ok=True)

    singer_prefix = f"{safe_stem(pair.singer_id)}_" if pair.singer_id else ""
    base = f"{singer_prefix}{safe_stem(pair.original_stem)}"
    if not base:
        base = short_hash(pair.audio_path)

    chunk_suffix = f"_chunk_{chunk_index:03d}" if num_chunks > 1 else ""
    candidate = processed_dir / f"{base}{chunk_suffix}.wav"

    if candidate not in used_paths:
        used_paths.add(candidate)
        return candidate

    candidate = processed_dir / f"{base}_{short_hash(pair.audio_path)}{chunk_suffix}.wav"
    counter = 1
    while candidate in used_paths:
        candidate = processed_dir / f"{base}_{short_hash(pair.audio_path)}_{counter}{chunk_suffix}.wav"
        counter += 1

    used_paths.add(candidate)
    return candidate


def process_pairs(
    pairs: list[AudioTextPair],
    output_root: Path,
    project_root: Path,
) -> tuple[pd.DataFrame, int]:
    """Standardize all paired files and return metadata rows."""
    torch, torchaudio = import_audio_stack()
    metadata_rows: list[dict] = []
    skipped = 0
    used_paths: set[Path] = set()

    for pair in tqdm(pairs, desc="Processing audio"):
        try:
            transcript_raw = raw_transcript_for_pair(pair)
            if looks_like_phone_alignment(transcript_raw):
                print(
                    "WARNING: transcript looks like phone-level alignment, "
                    f"not lyric text for {pair.audio_path}; skipped"
                )
                skipped += 1
                continue

            transcript = clean_transcript(transcript_raw)
            if not transcript:
                print(f"WARNING: empty transcript after cleaning for {pair.audio_path}; skipped")
                skipped += 1
                continue

            waveform = load_standardize_audio(pair.audio_path, torch, torchaudio)
            chunks = make_chunks(waveform, TARGET_SAMPLE_RATE)

            for chunk_index, chunk in chunks:
                output_path = make_output_path(
                    pair=pair,
                    chunk_index=chunk_index,
                    num_chunks=len(chunks),
                    output_root=output_root,
                    used_paths=used_paths,
                )
                torchaudio.save(
                    str(output_path),
                    chunk.cpu(),
                    TARGET_SAMPLE_RATE,
                    encoding="PCM_S",
                    bits_per_sample=16,
                )

                chunk_id = f"{pair.song_id}_chunk_{chunk_index}"
                metadata_rows.append(
                    {
                        "audio_path": path_for_csv(output_path, project_root),
                        "transcript": transcript,
                        "duration_sec": round(chunk.shape[1] / TARGET_SAMPLE_RATE, 3),
                        "dataset_name": pair.dataset_name,
                        "singer_id": pair.singer_id,
                        "song_id": pair.song_id,
                        "chunk_id": chunk_id,
                        "split": "",
                    }
                )

        except Exception as exc:
            print(f"WARNING: failed to process {pair.audio_path}: {exc}; skipped")
            skipped += 1

    metadata = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    return metadata, skipped


def split_song_ids(song_ids: list[str]) -> dict[str, set[str]]:
    """Split song IDs approximately 70/15/15."""
    song_ids = sorted(song_ids)
    if len(song_ids) == 0:
        return {"train": set(), "val": set(), "test": set()}

    if len(song_ids) < 4:
        rng = np.random.default_rng(RANDOM_SEED)
        shuffled = list(rng.permutation(song_ids))
        return {
            "train": set(shuffled[:1]),
            "val": set(shuffled[1:2]),
            "test": set(shuffled[2:]),
        }

    train_songs, temp_songs = train_test_split(
        song_ids,
        test_size=0.30,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    val_songs, test_songs = train_test_split(
        temp_songs,
        test_size=0.50,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    return {
        "train": set(train_songs),
        "val": set(val_songs),
        "test": set(test_songs),
    }


def assign_songwise_splits(metadata: pd.DataFrame) -> pd.DataFrame:
    """Assign train/val/test by song_id, separately for each dataset source."""
    metadata = metadata.copy()
    split_by_song: dict[str, str] = {}

    for source, source_rows in metadata.groupby("dataset_name"):
        song_ids = sorted(source_rows["song_id"].unique())
        splits = split_song_ids(song_ids)

        if len(song_ids) >= 3 and any(len(splits[name]) == 0 for name in SPLIT_NAMES):
            print(f"WARNING: {source} has too few songs to appear in every split")

        for split_name, split_songs in splits.items():
            for song_id in split_songs:
                split_by_song[song_id] = split_name

    metadata["split"] = metadata["song_id"].map(split_by_song)

    if metadata["split"].isna().any():
        missing = metadata.loc[metadata["split"].isna(), "song_id"].unique()
        raise RuntimeError(f"Some songs did not receive a split: {missing}")

    for song_id, rows in metadata.groupby("song_id"):
        if rows["split"].nunique() != 1:
            raise RuntimeError(f"Data leakage risk: song {song_id} appears in multiple splits")

    return metadata


def safe_remove_dataset_dir(dataset_dir: Path, output_root: Path) -> None:
    """Remove an old saved DatasetDict only inside the requested output root."""
    if not dataset_dir.exists():
        return

    resolved_dataset_dir = dataset_dir.resolve()
    resolved_output_root = output_root.resolve()

    if resolved_dataset_dir == resolved_output_root or resolved_output_root not in resolved_dataset_dir.parents:
        raise RuntimeError(f"Refusing to delete unsafe path: {resolved_dataset_dir}")

    shutil.rmtree(resolved_dataset_dir)


def clear_generated_outputs(output_root: Path) -> None:
    """Remove previous generated outputs so stale clips cannot linger."""
    output_root.mkdir(parents=True, exist_ok=True)

    for child_name in ("processed", "singing_dataset"):
        safe_remove_dataset_dir(output_root / child_name, output_root)

    for file_name in ("metadata.csv", "dataset_info.json"):
        file_path = output_root / file_name
        if file_path.exists():
            file_path.unlink()


def load_processed_array(audio_path: Path, torch, torchaudio) -> np.ndarray:
    """Load a processed WAV into a float32 NumPy array for DatasetDict storage."""
    waveform, sample_rate = torchaudio.load(str(audio_path))
    if sample_rate != TARGET_SAMPLE_RATE:
        raise ValueError(f"Expected {TARGET_SAMPLE_RATE} Hz, got {sample_rate} Hz for {audio_path}")
    if waveform.ndim == 2 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze(0).cpu().numpy().astype(np.float32)


def build_dataset_dict(metadata: pd.DataFrame, output_root: Path, project_root: Path) -> None:
    """Build and save a Hugging Face DatasetDict with train/val/test splits."""
    from datasets import Dataset, DatasetDict, Features, Sequence, Value

    torch, torchaudio = import_audio_stack()
    features = Features(
        {
            "audio": {
                "array": Sequence(Value("float32")),
                "sampling_rate": Value("int32"),
            },
            "text": Value("string"),
            "source": Value("string"),
            "singer_id": Value("string"),
            "song_id": Value("string"),
            "split": Value("string"),
        }
    )

    dataset_splits = {}
    for split_name in SPLIT_NAMES:
        split_rows = metadata[metadata["split"] == split_name]
        examples = []

        for row in tqdm(
            split_rows.itertuples(index=False),
            total=len(split_rows),
            desc=f"Building HF {split_name}",
        ):
            audio_path = Path(row.audio_path)
            if not audio_path.is_absolute():
                audio_path = project_root / audio_path

            examples.append(
                {
                    "audio": {
                        "array": load_processed_array(audio_path, torch, torchaudio),
                        "sampling_rate": TARGET_SAMPLE_RATE,
                    },
                    "text": row.transcript,
                    "source": row.dataset_name,
                    "singer_id": row.singer_id,
                    "song_id": row.song_id,
                    "split": row.split,
                }
            )

        dataset_splits[split_name] = Dataset.from_list(examples, features=features)

    dataset_dict = DatasetDict(dataset_splits)
    dataset_dict.set_format(type="numpy", columns=["audio"], output_all_columns=True)

    dataset_dir = output_root / "singing_dataset"
    safe_remove_dataset_dir(dataset_dir, output_root)
    dataset_dict.save_to_disk(str(dataset_dir))


def save_dataset_info(metadata: pd.DataFrame, output_root: Path) -> None:
    """Save compact dataset statistics for reproducibility."""
    sources = {}
    for source, rows in metadata.groupby("dataset_name"):
        sources[source] = {
            "total_clips": int(len(rows)),
            "total_songs": int(rows["song_id"].nunique()),
        }

    info = {
        "num_train": int((metadata["split"] == "train").sum()),
        "num_val": int((metadata["split"] == "val").sum()),
        "num_test": int((metadata["split"] == "test").sum()),
        "total_duration_minutes": round(float(metadata["duration_sec"].sum() / 60.0), 3),
        "avg_text_length": round(float(metadata["transcript"].str.len().mean()), 3),
        "sampling_rate": TARGET_SAMPLE_RATE,
        "num_songs_train": int(metadata.loc[metadata["split"] == "train", "song_id"].nunique()),
        "num_songs_val": int(metadata.loc[metadata["split"] == "val", "song_id"].nunique()),
        "num_songs_test": int(metadata.loc[metadata["split"] == "test", "song_id"].nunique()),
        "sources": {
            "NUS-48E": sources.get("NUS-48E", {"total_clips": 0, "total_songs": 0}),
            "jamendo": sources.get("jamendo", {"total_clips": 0, "total_songs": 0}),
        },
    }

    (output_root / "dataset_info.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8",
    )


def print_pairing_summary(
    pairs: list[AudioTextPair],
    warnings: list[str],
    dry_run: bool,
    skipped_count: int,
) -> None:
    """Print source-level pairing counts and warnings."""
    print("\nPairing summary")
    print("===============")

    if not pairs:
        print("No paired audio/transcript files found.")
    else:
        frame = pd.DataFrame(
            {
                "dataset_name": [pair.dataset_name for pair in pairs],
                "song_id": [pair.song_id for pair in pairs],
            }
        )
        for source, rows in frame.groupby("dataset_name"):
            print(
                f"{source}: {len(rows)} paired files, "
                f"{rows['song_id'].nunique()} unique songs"
            )

    for warning in warnings:
        print(warning)

    print(f"Skipped/unmatched files count: {skipped_count}")
    if dry_run:
        print("Dry run complete: no files were written.")


def print_final_summary(metadata: pd.DataFrame, skipped_count: int) -> None:
    """Print the terminal summary requested by the project brief."""
    print("\nFinal summary")
    print("=============")

    for source, rows in metadata.groupby("dataset_name"):
        print(f"{source} clips: {len(rows)}")

    print(f"train clips: {(metadata['split'] == 'train').sum()}")
    print(f"val clips: {(metadata['split'] == 'val').sum()}")
    print(f"test clips: {(metadata['split'] == 'test').sum()}")
    print(f"total duration minutes: {metadata['duration_sec'].sum() / 60.0:.3f}")
    print(f"skipped files count: {skipped_count}")


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    output_root = args.output_root

    discovered_pairs, discovery_warnings = discover_all_pairs(args)
    pairs, validation_warnings, validation_skips = filter_non_lyric_pairs(discovered_pairs)
    warnings = discovery_warnings + validation_warnings
    initial_skips = len(discovery_warnings) + validation_skips
    print_pairing_summary(
        pairs,
        warnings,
        dry_run=args.dry_run,
        skipped_count=initial_skips,
    )

    if args.dry_run:
        return

    if not pairs:
        raise RuntimeError("No usable audio/transcript pairs found.")

    clear_generated_outputs(output_root)
    metadata, processing_skips = process_pairs(pairs, output_root, project_root)

    if metadata.empty:
        raise RuntimeError("No processed clips were created.")

    metadata = assign_songwise_splits(metadata)
    metadata.to_csv(output_root / "metadata.csv", index=False)

    build_dataset_dict(metadata, output_root, project_root)
    save_dataset_info(metadata, output_root)
    print_final_summary(metadata, skipped_count=initial_skips + processing_skips)


if __name__ == "__main__":
    main()
