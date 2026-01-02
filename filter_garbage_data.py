import os
import cv2
import numpy as np
from tqdm import tqdm

SRC = "dataset_raw"
GOOD = "dataset_clean_raw"
GARBAGE = "dataset_garbage"

os.makedirs(GOOD, exist_ok=True)
os.makedirs(GARBAGE, exist_ok=True)

INK_THRESHOLD = 0.03      # % mínimo de píxeles oscuros
VAR_THRESHOLD = 200       # varianza mínima

def is_garbage(img):
    h, w = img.shape

    # binarizar
    _, bin_img = cv2.threshold(img, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    ink_ratio = np.sum(bin_img > 0) / (h * w)
    variance = np.var(img)

    if ink_ratio < INK_THRESHOLD:
        return True

    if variance < VAR_THRESHOLD:
        return True

    return False

for fname in tqdm(os.listdir(SRC)):
    path = os.path.join(SRC, fname)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    if is_garbage(img):
        cv2.imwrite(os.path.join(GARBAGE, fname), img)
    else:
        cv2.imwrite(os.path.join(GOOD, fname), img)

print("✅ Filtrado de basura terminado")
