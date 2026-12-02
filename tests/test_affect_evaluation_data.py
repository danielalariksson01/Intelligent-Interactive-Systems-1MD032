import csv
from pathlib import Path
from collections.abc import Callable

from affect_chat.evaluation.data import load_manifest, normalize_label


def _write_manifest(
    tmp_path: Path,
    rows: list[dict[str, str]],
) -> Path:
    (tmp_path / "train.png").write_bytes(b"not decoded by manifest validation")
    (tmp_path / "test.png").write_bytes(b"not decoded by manifest validation")
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["path", "label", "split", "subject_id"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _assert_value_error(message: str, operation: Callable[[], object]) -> None:
    try:
        operation()
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError(f"Expected ValueError containing {message!r}")


def test_normalize_label_accepts_common_aliases() -> None:
    assert normalize_label("Happiness") == "happy"
    assert normalize_label("ANGER") == "angry"


def test_load_manifest_accepts_disjoint_subject_splits(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": "train.png", "label": "happy", "split": "train", "subject_id": "a"},
            {"path": "test.png", "label": "neutral", "split": "test", "subject_id": "b"},
        ],
    )

    records = load_manifest(manifest)

    assert len(records) == 2
    assert records[0].label == "happy"
    assert records[1].split == "test"


def test_load_manifest_rejects_subject_leakage(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": "train.png", "label": "happy", "split": "train", "subject_id": "same"},
            {"path": "test.png", "label": "happy", "split": "test", "subject_id": "same"},
        ],
    )

    _assert_value_error("Subject leakage", lambda: load_manifest(manifest))


def test_load_manifest_rejects_test_label_missing_from_train(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [
            {"path": "train.png", "label": "happy", "split": "train", "subject_id": "a"},
            {"path": "test.png", "label": "sad", "split": "test", "subject_id": "b"},
        ],
    )

    _assert_value_error(
        "absent from the training split", lambda: load_manifest(manifest)
    )
