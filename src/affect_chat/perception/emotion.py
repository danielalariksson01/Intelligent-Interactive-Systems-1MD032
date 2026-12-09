"""Emotion from a face crop: frozen DINOv3 patches -> Tea's trained head
(from TeasTest/EmotionRecognizer.py). Board box: "DINOv3: 7 emotions".
"""

from __future__ import annotations

from pathlib import Path

from affect_chat.perception.affect import EMOTIONS
from affect_chat.perception.weights import DINO_MODEL


class EmotionClassifier:
    def __init__(self, head_path: Path, device: str = "cpu", dino_model: str = DINO_MODEL) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(dino_model)
        self.dino = AutoModel.from_pretrained(dino_model).to(device).eval()
        self.skip = 1 + self.dino.config.num_register_tokens  # CLS + register tokens come first
        self.head = torch.jit.load(str(head_path), map_location=device).eval()

    def predict(self, faces: list) -> list[dict[str, float]]:
        """224x224 RGB PIL faces -> one {emotion: probability} dict per face."""
        if not faces:
            return []
        torch = self.torch
        # Grayscale, like the FER2013 images the head was trained on.
        faces = [f.convert("L").convert("RGB") for f in faces]
        with torch.inference_mode():
            inputs = self.processor(images=faces, return_tensors="pt").to(self.device)
            patches = self.dino(**inputs).last_hidden_state[:, self.skip:]  # (B, 196, 384)
            probs = self.head(patches.float()).softmax(dim=1).cpu()
        return [dict(zip(EMOTIONS, p.tolist(), strict=True)) for p in probs]
