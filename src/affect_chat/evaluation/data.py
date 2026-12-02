"""Manifest loading and validation for affect-model evaluation."""

import csv
import warnings
from dataclasses import dataclass
from pathlib import Path


LABEL_ALIASES = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "happy": "happy",
    "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
}
CANONICAL_LABELS = tuple(sorted(set(LABEL_ALIASES.values())))


@dataclass(frozen=True)
class ImageRecord:
    """One face-cropped image and its ground-truth metadata."""

    path: Path
    label: str
    split: str
    subject_id: str | None


def normalize_label(value: str) -> str:
    """Normalize common expression-label spellings to the FER-7 label set."""
    normalized = value.strip().casefold().replace(" ", "_")
    try:
        return LABEL_ALIASES[normalized]
    except KeyError as error:
        allowed = ", ".join(CANONICAL_LABELS)
        raise ValueError(
            f"Unsupported affect label {value!r}; expected one of: {allowed}"
        ) from error


def load_manifest(manifest_path: Path, image_root: Path | None = None) -> list[ImageRecord]:
    """Read and validate a CSV with `path,label,split[,subject_id]` columns.

    Relative image paths resolve against `image_root`, or the manifest's parent
    directory if no image root is provided. Splits must be explicitly assigned
    before evaluation to avoid accidental train/test leakage.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    root = image_root or manifest_path.parent
    records: list[ImageRecord] = []
    with manifest_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"path", "label", "split"}
        columns = set(reader.fieldnames or [])
        missing = required - columns
        if missing:
            raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            try:
                raw_path = row["path"].strip()
                label = normalize_label(row["label"])
                split = row["split"].strip().casefold()
            except (AttributeError, ValueError) as error:
                raise ValueError(f"Invalid manifest row {line_number}: {error}") from error
            if not raw_path:
                raise ValueError(f"Manifest row {line_number} has an empty image path")
            if split not in {"train", "test"}:
                raise ValueError(
                    f"Manifest row {line_number} has split {split!r}; use 'train' or 'test'"
                )

            path = Path(raw_path)
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                raise FileNotFoundError(f"Image from manifest row {line_number} not found: {path}")

            subject_id = (row.get("subject_id") or "").strip() or None
            records.append(ImageRecord(path, label, split, subject_id))

    if not records:
        raise ValueError("Manifest contains no image records")
    train = [record for record in records if record.split == "train"]
    test = [record for record in records if record.split == "test"]
    if not train or not test:
        raise ValueError("Manifest must include at least one train row and one test row")

    train_labels = {record.label for record in train}
    test_labels = {record.label for record in test}
    unseen_test_labels = test_labels - train_labels
    if unseen_test_labels:
        raise ValueError(
            "Test labels absent from the training split: "
            + ", ".join(sorted(unseen_test_labels))
        )

    train_subjects = {record.subject_id for record in train if record.subject_id}
    test_subjects = {record.subject_id for record in test if record.subject_id}
    overlap = train_subjects & test_subjects
    if overlap:
        example = ", ".join(sorted(overlap)[:5])
        raise ValueError(f"Subject leakage across train/test splits (examples: {example})")
    identified_records = sum(record.subject_id is not None for record in records)
    if identified_records == 0:
        warnings.warn(
            "No subject_id column values found; verify the split is subject-independent.",
            stacklevel=2,
        )
    elif identified_records != len(records):
        warnings.warn(
            "Some manifest rows have no subject_id; leakage checks are incomplete.",
            stacklevel=2,
        )

    return records