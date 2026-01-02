#!/usr/bin/env python3
"""
Pseudo-labeling improved:
 - temperature scaling (optional)
 - TTA averaging on probabilities (not hard vote)
 - batched inference for speed
 - tqdm progress bar and CSV with more info
 - per-class MAX_PER_CLASS support
"""

import os
import csv
import shutil
from pathlib import Path
from typing import List, Optional

from PIL import Image
import numpy as np
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset, DataLoader

# =======================
# CONFIG
# =======================
torch.backends.cudnn.benchmark = True
UNLABELED_DIR = "uncertain"
OUTPUT_DIR = "dataset_new"
MODEL_PATH = "digit_cnn_best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD = 0.90            # global threshold for accepting pseudo labels
PER_CLASS_THRESHOLD = None  # e.g. { "0":0.92, "1":0.88 } or None
MAX_PER_CLASS = None        # or dict {"0":1000}
USE_TTA = True
TTA_DELTAS = [(0,0), (-2,0),(2,0),(0,-2),(0,2)]
TEMPERATURE = 1.0           # 1.0 = no scaling; set >0 if using calibration
BATCH_SIZE = 256            # number images per batch for model forward (adjust to GPU)
NUM_WORKERS = 8

CSV_PATH = os.path.join(OUTPUT_DIR, "pseudo_labels.csv")
UNCERT_DIR = os.path.join(OUTPUT_DIR, "uncertain")

os.makedirs(OUTPUT_DIR, exist_ok=True)
for i in range(10):
    os.makedirs(os.path.join(OUTPUT_DIR, str(i)), exist_ok=True)
os.makedirs(UNCERT_DIR, exist_ok=True)

print("Device:", DEVICE)
print("Unlabeled dir:", UNLABELED_DIR)
print("Output dir:", OUTPUT_DIR)
print("Threshold:", THRESHOLD, "TTA:", USE_TTA, "T:", TEMPERATURE, "BATCH:", BATCH_SIZE)


# =======================
# MODEL (same as yours)
# =======================
class DigitCNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2,2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4,4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128*4*4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# =======================
# TRANSFORMS
# =======================
class CLAHETransform:
    def __init__(self, clipLimit=2.0, tileGridSize=(8,8)):
        self.clipLimit = clipLimit
        self.tileGridSize = tileGridSize

    def __call__(self, img_pil):
        arr = np.array(img_pil)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=self.clipLimit, tileGridSize=self.tileGridSize)
        out = clahe.apply(arr)
        return Image.fromarray(out)

transform_val = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    CLAHETransform(clipLimit=2.0, tileGridSize=(8,8)),
    transforms.Resize((32, 32), interpolation=InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# =======================
# DATASET for batching (no labels)
# =======================
class UnlabeledDataset(Dataset):
    def __init__(self, filepaths: List[Path]):
        self.filepaths = filepaths

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        p = self.filepaths[idx]
        # read with PIL for consistent pipeline
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            # fallback to cv2
            arr = cv2.imread(str(p))
            if arr is None:
                raise RuntimeError(f"Can't read {p}")
            img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        return str(p), img

# =======================
# UTIL FUNCTIONS
# =======================
def apply_temperature(probs: np.ndarray, T: float):
    if T == 1.0:
        return probs
    # assume probs are post-softmax; convert to logits, scale, re-softmax
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0))
    logits /= T
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)

def tta_probs_for_image(pil_img: Image.Image, model, device, deltas):
    """Return averaged probs (1D numpy) across TTA shifts. Uses transform_val for each shift."""
    probs_list = []
    w,h = pil_img.size
    arr_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for dx, dy in deltas if USE_TTA else [(0,0)]:
        M = np.float32([[1,0,dx],[0,1,dy]])
        shifted = cv2.warpAffine(arr_bgr, M, (w,h), borderMode=cv2.BORDER_REPLICATE)
        pil = Image.fromarray(cv2.cvtColor(shifted, cv2.COLOR_BGR2RGB))
        t = transform_val(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(t)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        probs_list.append(probs)
    # average probs (soft voting)
    mean_probs = np.mean(np.stack(probs_list, axis=0), axis=0, dtype=np.float32)
    return mean_probs

# Vectorized batch version: given list of PIL images returns probs batch (N, C)
def batch_forward(pil_imgs: List[Image.Image], model, device):
    ts = [transform_val(pil).unsqueeze(0) for pil in pil_imgs]
    batch = torch.cat(ts, dim=0).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = F.softmax(logits / TEMPERATURE, dim=1).cpu().numpy()
    return probs

# =======================
# LOAD MODEL
# =======================
model = DigitCNNv2().to(DEVICE)
state = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state)
model.eval()

# If TEMPERATURE > 0 and you have a validation set, you should fit T there.
# Here we just apply the provided TEMPERATURE scalar.

# collate function serializable (no lambda) para devolver listas
def pil_collate_fn(batch):
    # batch es lista de tuplas (path, pil_image)
    paths = [item[0] for item in batch]
    pil_imgs = [item[1] for item in batch]
    return paths, pil_imgs


# =======================
# FILES & DATALOADER
# =======================
files = sorted([p for p in Path(UNLABELED_DIR).glob("**/*.png")])
print("Found unlabeled files:", len(files))

dataset = UnlabeledDataset(files)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=True,
                    collate_fn=pil_collate_fn)

# counters and output
class_counts = {str(i):0 for i in range(10)}
accepted = 0
uncertain = 0

# Optionally allow per-class thresholds or limits
per_class_threshold = PER_CLASS_THRESHOLD or {}
per_class_max = {}
if MAX_PER_CLASS is None:
    per_class_max = {str(i): None for i in range(10)}
elif isinstance(MAX_PER_CLASS, dict):
    per_class_max = {str(i): MAX_PER_CLASS.get(str(i), None) for i in range(10)}
else:
    per_class_max = {str(i): MAX_PER_CLASS for i in range(10)}

# write CSV
with open(CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["filename","label","confidence","top2_conf_diff","probs_json"])

    for batch in tqdm(loader, desc="Batches"):
        paths, pil_imgs = batch  # paths: list, pil_imgs: list of PIL images
        # Strategy: if USE_TTA small set -> do per-image tta; otherwise, do batch without TTA (speed)
        if USE_TTA and len(TTA_DELTAS) <= 7:
            # do per-image TTA (slower but better)
            for p, pil in zip(paths, pil_imgs):
                probs = tta_probs_for_image(pil, model, DEVICE, TTA_DELTAS)
                # apply temperature scaling if TEMPERATURE != 1
                if TEMPERATURE != 1.0:
                    probs = apply_temperature(probs[np.newaxis, :], TEMPERATURE)[0]
                top = int(np.argmax(probs))
                conf = float(np.max(probs))
                # top2 diff for uncertainty heuristics
                sorted_idx = np.argsort(probs)[::-1]
                top2_diff = float(probs[sorted_idx[0]] - probs[sorted_idx[1]]) if len(probs) > 1 else 1.0

                # per-class threshold override if provided
                cls_thr = per_class_threshold.get(str(top), THRESHOLD)

                if conf >= cls_thr and (per_class_max[str(top)] is None or class_counts[str(top)] < per_class_max[str(top)]):
                    dst_dir = os.path.join(OUTPUT_DIR, str(top))
                    dst_path = os.path.join(dst_dir, os.path.basename(p))
                    shutil.copy2(p, dst_path)
                    class_counts[str(top)] += 1
                    accepted += 1
                    writer.writerow([p, top, f"{conf:.4f}", f"{top2_diff:.4f}", probs.tolist()])
                else:
                    dst_dir = UNCERT_DIR
                    dst_path = os.path.join(dst_dir, os.path.basename(p))
                    shutil.copy2(p, dst_path)
                    uncertain += 1
                    writer.writerow([p, "uncertain", f"{conf:.4f}", f"{top2_diff:.4f}", probs.tolist()])

        else:
            # fast batch forward WITHOUT TTA: use batch_forward and apply TTA by simple shifts would need
            # replicating inputs — for speed we skip heavy TTA here
            pil_list = list(pil_imgs)
            probs_batch = batch_forward(pil_list, model, DEVICE)  # shape (N, C)
            # optional apply temperature scaling: already applied inside batch_forward dividing logits by TEMPERATURE
            for p, probs in zip(paths, probs_batch):
                top = int(np.argmax(probs))
                conf = float(np.max(probs))
                sorted_idx = np.argsort(probs)[::-1]
                top2_diff = float(probs[sorted_idx[0]] - probs[sorted_idx[1]]) if len(probs) > 1 else 1.0
                cls_thr = per_class_threshold.get(str(top), THRESHOLD)
                if conf >= cls_thr and (per_class_max[str(top)] is None or class_counts[str(top)] < per_class_max[str(top)]):
                    dst_dir = os.path.join(OUTPUT_DIR, str(top))
                    dst_path = os.path.join(dst_dir, os.path.basename(p))
                    shutil.copy2(p, dst_path)
                    class_counts[str(top)] += 1
                    accepted += 1
                    writer.writerow([p, top, f"{conf:.4f}", f"{top2_diff:.4f}", probs.tolist()])
                else:
                    dst_dir = UNCERT_DIR
                    dst_path = os.path.join(dst_dir, os.path.basename(p))
                    shutil.copy2(p, dst_path)
                    uncertain += 1
                    writer.writerow([p, "uncertain", f"{conf:.4f}", f"{top2_diff:.4f}", probs.tolist()])

print("Done. Accepted:", accepted, "Uncertain:", uncertain)
print("Class counts:", class_counts)
print("CSV saved to", CSV_PATH)
