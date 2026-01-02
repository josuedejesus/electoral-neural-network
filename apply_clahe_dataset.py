import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

SRC_DIR = "dataset_new"
DST_DIR = "dataset_clahe"

CLIP_LIMIT = 2.0
TILE_GRID = (8, 8)

os.makedirs(DST_DIR, exist_ok=True)

clahe = cv2.createCLAHE(
    clipLimit=CLIP_LIMIT,
    tileGridSize=TILE_GRID
)

print("🚀 Iniciando CLAHE offline...")

for cls in sorted(os.listdir(SRC_DIR)):
    src_class_dir = os.path.join(SRC_DIR, cls)
    dst_class_dir = os.path.join(DST_DIR, cls)

    if not os.path.isdir(src_class_dir):
        continue

    os.makedirs(dst_class_dir, exist_ok=True)

    images = os.listdir(src_class_dir)

    for img_name in tqdm(images, desc=f"Clase {cls}"):
        src_path = os.path.join(src_class_dir, img_name)
        dst_path = os.path.join(dst_class_dir, img_name)

        try:
            img = Image.open(src_path).convert("L")
            img_np = np.array(img)

            img_clahe = clahe.apply(img_np)

            Image.fromarray(img_clahe).save(dst_path)
        except Exception as e:
            print(f"❌ Error con {src_path}: {e}")

print("✅ CLAHE offline terminado.")
print("👉 Dataset listo en:", DST_DIR)
