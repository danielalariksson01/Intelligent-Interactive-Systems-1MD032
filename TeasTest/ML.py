import copy
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from transformers import AutoImageProcessor, AutoModel

#paths for all the images
DATA_DIR = Path(__file__).parent / "DiffusionFER" / "DiffusionEmotion_S"
IMG_ROOT = DATA_DIR / "DiffusionEmotion_S_cropped"  # same folder name as the paths in dataset_sheet.csv
EMOTIONS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]  # index = expression in the csv
DINO_NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
D, C, GRID = 384, len(EMOTIONS), 14  # DINO vector size, number of classes, 14x14 = 196 patches

# unzip cropped/<emotion>.zip once
for zf in (DATA_DIR / "cropped").glob("*.zip"):
    if not (IMG_ROOT / zf.stem).exists():
        zipfile.ZipFile(zf).extractall(IMG_ROOT)

# the csv gives the annotated emotion (y) for each image
df = pd.read_csv(DATA_DIR / "dataset_sheet.csv")
df["path"] = df["subDirectory_filePath"].apply(lambda p: DATA_DIR / p)
df["emotion"] = df["expression"].map(lambda i: EMOTIONS[i])

#incase there are duplicates or missing files
df = df[df["path"].apply(Path.exists)]
df = df.drop_duplicates("subDirectory_filePath").reset_index(drop=True)

images = [Image.open(p).convert("RGB") for p in df["path"]]  # X
labels = df["expression"].to_numpy()                          # y

SEED = 42
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# stratified split 70 / 15 / 15, every split gets the same class proportions
idx = np.arange(len(df))
idx_train, idx_tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=labels[idx_tmp], random_state=SEED)


# DINOv3 (frozen): one 384-dim vector per patch, 14x14 = 196 patches per image. Run once and save to disk.
# (EmotionRecognizer.py does the same for the webcam faces, keep the two in sync)
PATCH_FILE = DATA_DIR / "dino_patches.npy"
if not PATCH_FILE.exists():
    processor = AutoImageProcessor.from_pretrained(DINO_NAME)
    dino = AutoModel.from_pretrained(DINO_NAME).to(device).eval()
    skip = 1 + dino.config.num_register_tokens  # CLS + register tokens come before the patches

    feats = []
    with torch.inference_mode():
        for i in range(0, len(images), 32):
            inputs = processor(images=images[i:i + 32], return_tensors="pt").to(device)
            feats.append(dino(**inputs).last_hidden_state[:, skip:].half().cpu())
    np.save(PATCH_FILE, torch.cat(feats).numpy())

patches = torch.from_numpy(np.load(PATCH_FILE)).float()  # (N, 196, 384)
y = torch.from_numpy(labels).long()


# ---- per-patch models: different ways to use the 196 patch vectors ----
class AttentionPool(nn.Module):  # learns which patches matter (e.g. mouth, eyebrows)
    def __init__(self, dropout):
        super().__init__()
        self.score = nn.Linear(D, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(D, C)

    def forward(self, x):
        w = self.score(x).softmax(dim=1)  # (B, 196, 1), one weight per patch, sums to 1
        return self.fc(self.drop((w * x).sum(dim=1)))


class CNNHead(nn.Module):  # uses the 14x14 grid: looks at each patch together with its neighbours
    def __init__(self, dropout):
        super().__init__()
        self.d, self.grid = D, GRID
        self.conv = nn.Sequential(nn.Conv2d(D, 128, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(dropout))
        self.fc = nn.Linear(128, C)

    def forward(self, x):
        x = x.transpose(1, 2).reshape(-1, self.d, self.grid, self.grid)  # (B, 384, 14, 14)
        x = self.conv(x).amax(dim=(2, 3))  # strongest local response anywhere in the face
        return self.fc(x)


class TransformerHead(nn.Module):  # lets the patches exchange information (e.g. mouth + eyes)
    def __init__(self, dropout):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(D, nhead=6, dim_feedforward=512, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(D, C)

    def forward(self, x):
        return self.fc(self.layer(x).mean(dim=1))


def predict(model, ids):
    model.eval()
    with torch.no_grad():
        return model(patches[ids].to(device)).argmax(dim=1).cpu().numpy()


def train(model, lr, epochs=40, batch_size=64):
    model.to(device)
    # weighted loss: rare classes (fear, disgust) count more
    counts = np.bincount(labels[idx_train], minlength=C)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(idx_train) / (C * counts), dtype=torch.float).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    best_f1, best_state = -1, None
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(idx_train)).split(batch_size):
            ids = idx_train[b.numpy()]
            loss = loss_fn(model(patches[ids].to(device)), y[ids].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        # keep the epoch with the best validation macro-F1
        f1 = f1_score(labels[idx_val], predict(model, idx_val), average="macro")
        if f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_f1


# ---- hyperparameter search: every combination is trained on train and scored on val ----
LRS = [1e-4, 3e-4, 1e-3]
DROPOUTS = [0.1, 0.3]

models, search = {}, []
for Model in [AttentionPool, CNNHead, TransformerHead]:
    best_f1 = -1
    for lr in LRS:
        for dropout in DROPOUTS:
            torch.manual_seed(SEED)  # same initial weights for every run
            model, f1 = train(Model(dropout), lr=lr)
            search.append({"model": Model.__name__, "lr": lr, "dropout": dropout, "val_macro_f1": f1})
            print(f"{Model.__name__:16s} lr={lr:g} dropout={dropout}  val macro-F1 = {f1:.3f}")
            if f1 > best_f1:
                best_f1, models[Model.__name__] = f1, model

search = pd.DataFrame(search)
print("\nBest settings per model:")
print(search.loc[search.groupby("model")["val_macro_f1"].idxmax()].round({"val_macro_f1": 3}).to_string(index=False))

preds = {name: (predict(m, idx_val), predict(m, idx_test)) for name, m in models.items()}


# ---- compare: choose on validation, report test ----
results = {}
for name, (p_val, p_test) in preds.items():
    results[name] = {"val_macro_f1": f1_score(labels[idx_val], p_val, average="macro"),
                     "test_acc": accuracy_score(labels[idx_test], p_test),
                     "test_macro_f1": f1_score(labels[idx_test], p_test, average="macro")}
print(pd.DataFrame(results).T.round(3))

best = max(results, key=lambda n: results[n]["val_macro_f1"])
print(f"\nBest on validation: {best}")
print(classification_report(labels[idx_test], preds[best][1], target_names=EMOTIONS, digits=3))

# ---- save the winner so EmotionRecognizer.py can use it live ----
# TorchScript stores the model together with its code, so EmotionRecognizer.py doesn't need the classes above
MODEL_FILE = Path(__file__).parent / "emotion_head.pt"
torch.jit.script(models[best].cpu().eval()).save(str(MODEL_FILE))
print(f"Saved {best} to {MODEL_FILE}")
