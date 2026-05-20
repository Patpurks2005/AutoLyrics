from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm


DATASET_NAME = "jamendolyrics/jam-alt-lines"
CONFIG_NAME = "pure-en"
SPLIT_NAME = "test"
TARGET_SAMPLE_RATE = 16_000
RANDOM_SEED = 42


CSV_COLUMNS = [
    "id",
    "audio_path",
    "transcript",
    "duration",
    "song_name",
    "artist",
    "title",
    "genre",
    "language",
    "song_language",
    "start_time",
    "end_time",
    "merged",
    "license_type",
    "source_dataset",
    "config",
]


def find_desktop() -> Path:
    """Find the Windows Desktop, including the common OneDrive location."""
    candidates = [
        Path.home() / "Desktop",
        Path.home() / "OneDrive" / "Desktop",
    ]
    for path in candidates:
        if path.exists():
            return path

    checked = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find Desktop. Checked:\n{checked}")


def clean_transcript(text: str) -> str:
    """Lowercase, trim, and collapse repeated whitespace."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def slugify(value: str, max_length: int = 80) -> str:
    """Make a short Windows-safe filename part."""
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (value or "segment")[:max_length]


def prepare_audio_array(audio: dict) -> np.ndarray:
    """Return a clean mono float32 array ready to write as a WAV."""
    array = np.asarray(audio["array"], dtype=np.float32)
    array = np.squeeze(array)

    if array.ndim == 2:
        array = array.mean(axis=0)
    if array.ndim != 1:
        raise ValueError(f"Expected a mono audio array, got shape {array.shape}")

    array = np.nan_to_num(array)
    return np.clip(array, -1.0, 1.0)


def create_splits(df: pd.DataFrame, output_dir: Path) -> None:
    """Create train/val/test CSVs by assigning whole songs to each split."""
    songs = sorted(df["song_name"].dropna().unique())
    if len(songs) < 3:
        raise ValueError("Need at least 3 unique songs to make train/val/test splits.")

    train_songs, temp_songs = train_test_split(
        songs,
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

    split_map = {
        "train": set(train_songs),
        "val": set(val_songs),
        "test": set(test_songs),
    }

    assert split_map["train"].isdisjoint(split_map["val"])
    assert split_map["train"].isdisjoint(split_map["test"])
    assert split_map["val"].isdisjoint(split_map["test"])

    for split_name, split_songs in split_map.items():
        split_df = df[df["song_name"].isin(split_songs)].copy()
        split_df.to_csv(output_dir / f"{split_name}.csv", index=False)


def write_check_script(output_dir: Path) -> None:
    script = '''from pathlib import Path

import pandas as pd
import soundfile as sf


ROOT = Path(__file__).resolve().parent


def load_csv(name):
    return pd.read_csv(ROOT / name)


def song_count(df):
    return df["song_name"].nunique()


def main():
    metadata = load_csv("metadata.csv")
    train = load_csv("train.csv")
    val = load_csv("val.csv")
    test = load_csv("test.csv")

    sample = metadata.iloc[0]
    sample_audio_path = ROOT / sample["audio_path"]
    sample_info = sf.info(sample_audio_path)

    print(f"number of rows: {len(metadata)}")
    print(f"number of unique songs: {song_count(metadata)}")
    print(f"train row count: {len(train)}")
    print(f"val row count: {len(val)}")
    print(f"test row count: {len(test)}")
    print(f"train song count: {song_count(train)}")
    print(f"val song count: {song_count(val)}")
    print(f"test song count: {song_count(test)}")
    print(f"average duration: {metadata['duration'].mean():.3f}")
    print(f"minimum duration: {metadata['duration'].min():.3f}")
    print(f"maximum duration: {metadata['duration'].max():.3f}")
    print(f"one sample audio path: {sample_audio_path}")
    print(f"sampling rate of that sample: {sample_info.samplerate}")
    print(f"transcript of that sample: {sample['transcript']}")


if __name__ == "__main__":
    main()
'''
    (output_dir / "check_dataset.py").write_text(script, encoding="utf-8")


def write_readme(output_dir: Path) -> None:
    readme = f"""# Jam-ALT Lines English Dataset

This folder contains a processed copy of the Hugging Face dataset `{DATASET_NAME}`, config `{CONFIG_NAME}`, split `{SPLIT_NAME}`.

## Audio Processing

Each dataset row was decoded with Hugging Face `datasets`, converted to mono, resampled to {TARGET_SAMPLE_RATE} Hz, and saved as a 16-bit WAV file in `audio/`.

## CSV Files

`metadata.csv` contains one row per exported lyric line segment. It includes the local audio path, cleaned transcript, duration, song metadata, timing, license type, source dataset, and config name.

`train.csv`, `val.csv`, and `test.csv` contain the same columns as `metadata.csv`, but split into train/validation/test sets.

## Transcript Cleaning

Transcripts were lowercased, stripped of leading and trailing spaces, and normalized so repeated whitespace becomes a single space.

## Song-wise Splitting

Splits were made by `song_name` instead of by individual lyric line. This keeps all lines from the same song in the same split, which avoids data leakage during singing lyrics transcription experiments.

## Verification

From this folder, run:

```bash
python check_dataset.py
```

The script prints row counts, unique song counts, split counts, duration statistics, one sample audio path, its sampling rate, and its transcript.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    desktop = find_desktop()
    output_dir = desktop / "AutoLyrics_Datasets" / "jam_alt_lines_en"
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output folder: {output_dir}")
    print(f"Loading {DATASET_NAME}, config={CONFIG_NAME}, split={SPLIT_NAME}")

    dataset = load_dataset(DATASET_NAME, CONFIG_NAME, split=SPLIT_NAME)
    dataset = dataset.cast_column(
        "audio",
        Audio(sampling_rate=TARGET_SAMPLE_RATE, mono=True),
    )

    rows = []
    errors = []

    for index in tqdm(range(len(dataset)), desc="Exporting WAV files"):
        try:
            item = dataset[index]
            audio_array = prepare_audio_array(item["audio"])

            row_id = f"{index:05d}"
            start_time = item.get("start")
            end_time = item.get("end")
            song_name = item.get("song_name") or "unknown_song"
            filename_part = slugify(f"{song_name}_{start_time}_{end_time}")
            audio_filename = f"{row_id}_{filename_part}.wav"
            audio_path = audio_dir / audio_filename

            sf.write(audio_path, audio_array, TARGET_SAMPLE_RATE, subtype="PCM_16")

            rows.append(
                {
                    "id": row_id,
                    "audio_path": str(Path("audio") / audio_filename),
                    "transcript": clean_transcript(item.get("text")),
                    "duration": round(len(audio_array) / TARGET_SAMPLE_RATE, 6),
                    "song_name": song_name,
                    "artist": item.get("artist"),
                    "title": item.get("title"),
                    "genre": item.get("genre"),
                    "language": item.get("language"),
                    "song_language": item.get("song_language"),
                    "start_time": start_time,
                    "end_time": end_time,
                    "merged": item.get("merged"),
                    "license_type": item.get("license_type"),
                    "source_dataset": DATASET_NAME,
                    "config": CONFIG_NAME,
                }
            )
        except Exception as exc:
            errors.append({"index": index, "error": str(exc)})
            print(f"Skipping row {index}: {exc}")

    if not rows:
        raise RuntimeError("No audio rows were exported. Check the dataset download and audio decoding.")

    metadata = pd.DataFrame(rows, columns=CSV_COLUMNS)
    metadata.to_csv(output_dir / "metadata.csv", index=False)

    create_splits(metadata, output_dir)
    write_check_script(output_dir)
    write_readme(output_dir)

    if errors:
        pd.DataFrame(errors).to_csv(output_dir / "audio_decode_errors.csv", index=False)
        print(f"Finished with {len(errors)} skipped rows. See audio_decode_errors.csv.")
    else:
        print("Finished with 0 audio decoding errors.")

    print(f"Rows exported: {len(metadata)}")
    print(f"Unique songs: {metadata['song_name'].nunique()}")
    print(f"Saved files in: {output_dir}")


if __name__ == "__main__":
    main()
