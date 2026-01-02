import os
import shutil
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ==========================
# CONFIG
# ==========================
DATASET_ROOT = "dataset_clahe"
DEST_ROOT = "dataset_sospechosos_clahe"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.7
CLASSES = [str(i) for i in range(10)]

# ==========================
# TRANSFORM
# ==========================
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================
# MODELO
# ==========================
from digit_model import DigitCNNv2

MODEL_PATH = "digit_cnn_best.pth"

model = DigitCNNv2().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

torch.set_grad_enabled(False)

# ==========================
# LIMPIEZA GLOBAL
# ==========================
for label in CLASSES:
    src_dir = os.path.join(DATASET_ROOT, label)
    dst_dir = os.path.join(DEST_ROOT, label)
    os.makedirs(dst_dir, exist_ok=True)

    images = [
        f for f in os.listdir(src_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(f"\n🔍 Limpiando clase {label} ({len(images)} imágenes)")

    for img_name in tqdm(images, desc=f"Clase {label}", leave=False):
        src_path = os.path.join(src_dir, img_name)

        img = Image.open(src_path).convert("L")
        t = transform(img).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = model(t)
            probs = torch.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)

        conf = conf.item()
        pred = pred.item()

        if pred != int(label) or conf < THRESHOLD:
            new_name = f"{conf:.2f}_pred{pred}_{img_name}"
            shutil.move(
                src_path,
                os.path.join(dst_dir, new_name)
            )

print("\n✅ Limpieza COMPLETA: todas las clases auditadas")
