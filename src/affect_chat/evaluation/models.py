"""DINOv3 feature extraction and pretrained affect-classifier inference."""

from collections.abc import Sequence

import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from transformers import AutoImageProcessor, AutoModel, AutoModelForImageClassification

from affect_chat.evaluation.data import ImageRecord, normalize_label


def choose_device(requested: str) -> torch.device:
    """Resolve an explicit device or choose CUDA, Apple MPS, then CPU."""
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _batches(records: Sequence[ImageRecord], batch_size: int):
    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        images: list[Image.Image] = []
        for record in batch_records:
            try:
                with Image.open(record.path) as image:
                    images.append(image.convert("RGB"))
            except Exception as error:
                raise ValueError(f"Could not load image {record.path}: {error}") from error
        yield batch_records, images


def _embeddings(
    records: Sequence[ImageRecord], processor, model, device: torch.device, batch_size: int
) -> tuple[torch.Tensor, list[str]]:
    vectors: list[torch.Tensor] = []
    labels: list[str] = []
    for batch_records, images in _batches(records, batch_size):
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        # DINOv3's pooled output is the global [CLS] representation used for probing.
        vectors.append(outputs.pooler_output.detach().cpu())
        labels.extend(record.label for record in batch_records)
    return torch.cat(vectors).numpy(), labels


def evaluate_dinov3_probe(
    records: Sequence[ImageRecord],
    *,
    model_id: str,
    device: torch.device,
    batch_size: int,
    class_weight: str | None = "balanced",
) -> tuple[list[str], list[str]]:
    """Fit a logistic-regression probe on frozen DINOv3 embeddings."""
    train = [record for record in records if record.split == "train"]
    test = [record for record in records if record.split == "test"]
    processor = AutoImageProcessor.from_pretrained(model_id)
    backbone = AutoModel.from_pretrained(model_id).to(device).eval()

    x_train, y_train = _embeddings(train, processor, backbone, device, batch_size)
    x_test, y_test = _embeddings(test, processor, backbone, device, batch_size)
    probe = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight,
        random_state=0,
    )
    probe.fit(x_train, y_train)
    predictions = probe.predict(x_test).tolist()

    del backbone, processor, probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return y_test, predictions


def evaluate_pretrained_classifier(
    records: Sequence[ImageRecord],
    *,
    model_id: str,
    device: torch.device,
    batch_size: int,
) -> tuple[list[str], list[str]]:
    """Evaluate a Hugging Face image-classification model on the test split."""
    test = [record for record in records if record.split == "test"]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).to(device).eval()
    label_by_id: dict[int, str] = {}
    for index, raw_label in model.config.id2label.items():
        try:
            label_by_id[int(index)] = normalize_label(str(raw_label))
        except ValueError as error:
            raise ValueError(
                f"Model {model_id!r} has unsupported output label {raw_label!r}; "
                "the baseline must use the FER-7 labels."
            ) from error

    y_true: list[str] = []
    predictions: list[str] = []
    for batch_records, images in _batches(test, batch_size):
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        class_ids = logits.argmax(dim=-1).cpu().tolist()
        try:
            predictions.extend(label_by_id[class_id] for class_id in class_ids)
        except KeyError as error:
            raise ValueError(f"Model {model_id!r} has no label for class id {error}") from error
        y_true.extend(record.label for record in batch_records)

    del model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return y_true, predictions