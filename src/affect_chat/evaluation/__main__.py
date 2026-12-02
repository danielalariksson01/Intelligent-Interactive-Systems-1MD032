"""Run the affect-recognition evaluation pipeline from the command line."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from affect_chat.evaluation.data import load_manifest
from affect_chat.evaluation.metrics import build_report, write_confusion_csv
from affect_chat.evaluation.models import (
    choose_device,
    evaluate_dinov3_probe,
    evaluate_pretrained_classifier,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a frozen DINOv3 linear probe with a FER classifier."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with path,label,split columns")
    parser.add_argument("--image-root", type=Path, help="Base directory for relative image paths")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/affect-eval"))
    parser.add_argument(
        "--dinov3-model",
        default="facebook/dinov3-vitb16-pretrain-lvd1689m",
        help="Hugging Face DINOv3 backbone id (default is gated; accept its terms first)",
    )
    parser.add_argument(
        "--classifier-model",
        action="append",
        help=(
            "Hugging Face FER-7 classifier id; repeat to compare more models. "
            "Defaults to trpakov/vit-face-expression and "
            "dima806/facial_emotions_image_detection."
        ),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--class-weight",
        choices=("balanced", "none"),
        default="balanced",
        help="Class weighting for the DINOv3 logistic-regression probe",
    )
    return parser


def _save_report(
    output_dir: Path,
    name: str,
    model_id: str,
    report: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report["model_id"] = model_id
    json_path = output_dir / f"{name}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_confusion_csv(report, output_dir / f"{name}_confusion.csv")
    print(
        f"{name}: accuracy={report['accuracy']:.3f}, "
        f"balanced_accuracy={report['balanced_accuracy']:.3f}, "
        f"macro_f1={report['macro_f1']:.3f} ({report['sample_count']} test images)"
    )


def main() -> None:
    args = _parser().parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")

    records = load_manifest(args.manifest, args.image_root)
    classifier_models = args.classifier_model or [
        "trpakov/vit-face-expression",
        "dima806/facial_emotions_image_detection",
    ]
    device = choose_device(args.device)
    print(f"Loaded {len(records)} images; evaluating on {device}.")

    y_true, y_pred = evaluate_dinov3_probe(
        records,
        model_id=args.dinov3_model,
        device=device,
        batch_size=args.batch_size,
        class_weight=None if args.class_weight == "none" else args.class_weight,
    )
    _save_report(
        args.output_dir,
        "dinov3_linear_probe",
        args.dinov3_model,
        build_report(y_true, y_pred, sorted(set(y_true) | set(y_pred))),
    )

    for model_id in classifier_models:
        y_true, y_pred = evaluate_pretrained_classifier(
            records,
            model_id=model_id,
            device=device,
            batch_size=args.batch_size,
        )
        model_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_id).strip("_")
        _save_report(
            args.output_dir,
            f"classifier_{model_name}",
            model_id,
            build_report(y_true, y_pred, sorted(set(y_true) | set(y_pred))),
        )


if __name__ == "__main__":
    main()