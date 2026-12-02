"""Metrics and report serialization for affect-recognition evaluation."""

import csv
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def build_report(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict[str, Any]:
    """Build aggregate and per-class metrics with a stable class order."""
    return {
        "sample_count": len(y_true),
        "labels": labels,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def write_confusion_csv(report: dict[str, Any], output_path: Path) -> None:
    """Write confusion matrix rows (true labels) against prediction columns."""
    labels = report["labels"]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["true\\predicted", *labels])
        for label, row in zip(labels, report["confusion_matrix"], strict=True):
            writer.writerow([label, *row])