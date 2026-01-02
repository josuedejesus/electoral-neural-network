# ==========================
# train_improved.py
# ==========================
import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from digit_model import DigitCNNv2


# --- Stratified split helper
try:
    from sklearn.model_selection import train_test_split
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

# ==========================
# CONFIG
# ==========================
DATASET_PATH = "dataset_clahe"   # 👈 dataset YA preprocesado con CLAHE
BATCH_SIZE = 256                 # 👈 mejor para RTX 4070
EPOCHS = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BEST_MODEL_PATH = "digit_cnn_best.pth"

NUM_WORKERS = min(12, os.cpu_count() - 4)

# ==========================
# SEEDS
# ==========================
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

print("✅ Device:", DEVICE)
print("✅ Workers:", NUM_WORKERS)

# ==========================
# TRANSFORMS
# ==========================
transform_train = transforms.Compose([
    transforms.Grayscale(1),
    transforms.RandomRotation(6, interpolation=InterpolationMode.BILINEAR),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.06, 0.06),
        shear=2
    ),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_val = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================
# DATASET & STRATIFIED SPLIT
# ==========================
full_dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform_train)
targets = np.array(full_dataset.targets)

print("📦 Total imágenes:", len(full_dataset))
print("📚 Clases:", full_dataset.classes)

indices = np.arange(len(targets))

if _HAS_SKLEARN:
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.12,
        random_state=RANDOM_SEED,
        stratify=targets
    )
else:
    train_idx, val_idx = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        np.random.shuffle(idx)
        split = int(0.88 * len(idx))
        train_idx.extend(idx[:split])
        val_idx.extend(idx[split:])

train_dataset = Subset(
    datasets.ImageFolder(DATASET_PATH, transform=transform_train),
    train_idx
)

val_dataset = Subset(
    datasets.ImageFolder(DATASET_PATH, transform=transform_val),
    val_idx
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

print("🧪 Train samples:", len(train_dataset))
print("🧪 Val samples:", len(val_dataset))



model = DigitCNNv2().to(DEVICE)

# 👉 SOLO cargar si querés continuar entrenamiento
if os.path.exists(BEST_MODEL_PATH):
    print("🔁 Cargando checkpoint previo...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))

# ==========================
# LOSS / OPTIM / SCHEDULER
# ==========================
criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ==========================
# TRAIN LOOP
# ==========================
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += images.size(0)

    train_loss /= train_total
    train_acc = train_correct / train_total

    # ==========================
    # VALIDATION
    # ==========================
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += images.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    scheduler.step(val_loss)

    print(
        f"📈 Epoch {epoch}/{EPOCHS} | "
        f"Train Loss {train_loss:.4f} Acc {train_acc*100:.2f}% | "
        f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}% | "
        f"LR {optimizer.param_groups[0]['lr']:.6f}"
    )

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"💾 Nuevo mejor modelo guardado ({best_val_acc*100:.2f}%)")

torch.save(model.state_dict(), "digit_cnn_last.pth")
print("✅ Entrenamiento finalizado. Best Val Acc:", best_val_acc)
