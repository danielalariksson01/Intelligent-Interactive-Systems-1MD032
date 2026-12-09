import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from transformers import AutoImageProcessor, AutoModel

HERE = Path(__file__).parent
CSV_FILE = HERE / "fer2013.csv"
PATCH_FILE = HERE / "fer2013_patches.npy"
MODEL_FILE = HERE / "emotion_head.pt"
EMOTIONS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]  # same order as EmotionRecognizer.py
FER_TO_OURS = {0: 6, 1: 5, 2: 4, 3: 1, 4: 2, 5: 3, 6: 0}  # FER2013: 0 angry 1 disgust 2 fear 3 happy 4 sad 5 surprise 6 neutral
DINO_NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
D, C, GRID = 384, len(EMOTIONS), 14  # DINO vector size, number of classes, 14x14 = 196 patches

SEED = 42
TRAIN_PER_CLASS = 1500  # at most this many training images per emotion (disgust only has 436)
VAL_SIZE = 1500         # random part of PublicTest
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---- read FER2013: 48x48 grayscale faces, one row per image, already split by "Usage" ----
df = pd.read_csv(CSV_FILE)
df.columns = ["emotion", "pixels", "Usage"]
df["label"] = df["emotion"].map(FER_TO_OURS)

# the full dataset does not fit in memory as DINO patches, so use a subset:
#   train: at most TRAIN_PER_CLASS per emotion (more balanced), val: part of PublicTest, test: all of PrivateTest
train = df[df["Usage"] == "Training"].sample(frac=1, random_state=SEED).groupby("label").head(TRAIN_PER_CLASS)
val = df[df["Usage"] == "PublicTest"].sample(VAL_SIZE, random_state=SEED)
test = df[df["Usage"] == "PrivateTest"]
data = pd.concat([train, val, test]).reset_index(drop=True)

labels = data["label"].to_numpy()  # y
n_train, n_val = len(train), len(val)
idx_train = np.arange(n_train)
idx_val = np.arange(n_train, n_train + n_val)
idx_test = np.arange(n_train + n_val, len(data))
print(f"train {len(idx_train)}, val {len(idx_val)}, test {len(idx_test)} images")
print(pd.crosstab(data["label"].map(lambda i: EMOTIONS[i]), data["Usage"]))


def to_image(pixels):
    """'70 80 82 ...' (48*48 numbers) -> grayscale PIL image as RGB, which DINO expects."""
    return Image.fromarray(np.array(pixels.split(), dtype=np.uint8).reshape(48, 48)).convert("RGB")


# ---- DINOv3 (frozen): one 384-dim vector per patch, 14x14 = 196 patches per image. Run once and save to disk ----
# (EmotionRecognizer.py does the same for the webcam faces, keep the two in sync)
if not PATCH_FILE.exists():
    processor = AutoImageProcessor.from_pretrained(DINO_NAME)
    dino = AutoModel.from_pretrained(DINO_NAME).to(device).eval()
    skip = 1 + dino.config.num_register_tokens  # CLS + register tokens come before the patches

    feats = np.empty((len(data), GRID * GRID, D), dtype=np.float16)  # filled batch by batch to save memory
    with torch.inference_mode():
        for i in range(0, len(data), 64):
            images = [to_image(p) for p in data["pixels"].iloc[i:i + 64]]
            inputs = processor(images=images, return_tensors="pt").to(device)
            feats[i:i + 64] = dino(**inputs).last_hidden_state[:, skip:].half().cpu().numpy()
            if i % 1280 == 0:
                print(f"DINO: {i}/{len(data)} images")
    np.save(PATCH_FILE, feats)

patches = torch.from_numpy(np.load(PATCH_FILE))  # (N, 196, 384), kept as float16 to save memory
assert len(patches) == len(data), "fer2013_patches.npy does not match the data, delete it and run again"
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


def predict(model, ids, batch_size=256):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(patches[b].float().to(device)).argmax(dim=1).cpu().numpy()
                               for b in np.array_split(ids, max(1, len(ids) // batch_size))])


def train(model, lr, epochs=20, batch_size=64):
    model.to(device)
    # weighted loss: rare classes (disgust) count more
    counts = np.bincount(labels[idx_train], minlength=C)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(idx_train) / (C * counts), dtype=torch.float).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    best_f1, best_state = -1, None
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(idx_train)).split(batch_size):
            ids = idx_train[b.numpy()]
            loss = loss_fn(model(patches[ids].float().to(device)), y[ids].to(device))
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
LRS = [3e-4, 1e-3]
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
torch.jit.script(models[best].cpu().eval()).save(str(MODEL_FILE))
print(f"Saved {best} to {MODEL_FILE}")
