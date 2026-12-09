"""Finding and downloading model weights.

- OpenFace (face detection, gaze): 3 files from the Hugging Face repo
  ``nutPace/openface_weights`` (the same files `openface download` fetches),
  stored in ``weights/`` at the repo root (gitignored).
- Emotion head: Tea's trained head from ``TeaEdelborg/emotion-head``, unless a
  local ``emotion_head.pt`` is given (e.g. one just trained with ML.py).
- DINOv3 is loaded by `transformers` from its own cache. It is a gated model:
  accept its terms on huggingface.co and set HF_TOKEN in .env (or `hf auth login`).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_DIR = REPO_ROOT / "weights"

OPENFACE_REPO = "nutPace/openface_weights"
OPENFACE_FILES = ("Alignment_RetinaFace.pth", "mobilenetV1X0.25_pretrain.tar", "MTL_backbone.pth")
EMOTION_HEAD_REPO = "TeaEdelborg/emotion-head"
EMOTION_HEAD_FILE = "emotion_head.pt"
DINO_MODEL = "facebook/dinov3-vits16plus-pretrain-lvd1689m"


def openface_weights(directory: Path | None = None) -> Path:
    """Return the OpenFace weights folder, downloading missing files (~108 MB once)."""
    directory = directory or WEIGHTS_DIR
    missing = [name for name in OPENFACE_FILES if not (directory / name).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        directory.mkdir(parents=True, exist_ok=True)
        print(f"Downloading OpenFace weights to {directory} ...")
        for name in missing:
            hf_hub_download(OPENFACE_REPO, name, local_dir=directory)
    return directory


def emotion_head(path: Path | None = None) -> Path:
    """Return a local emotion head file, or download Tea's shared one."""
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"Emotion head not found: {path}")
        return path
    local = WEIGHTS_DIR / EMOTION_HEAD_FILE
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(EMOTION_HEAD_REPO, EMOTION_HEAD_FILE))
