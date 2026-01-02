import os
import cv2
import numpy as np
import json

# ==========================
# CONFIG
# ==========================
IMG_PATH = "actas_sin_ancla"
OUT_CROPS = "dataset_raw_temp"
OUT_DEBUG = "debug_overlay"

os.makedirs(OUT_CROPS, exist_ok=True)
os.makedirs(OUT_DEBUG, exist_ok=True)

BASE_WIDTH = 3163
BASE_HEIGHT = 5209

SAFE_MARGIN = 3   # margen interno fijo (igual para todas)

ACTAS_SIN_ANCLA = []


# ==========================
# BLOQUES BASE
# ==========================
BLOCKS = {
    "A": [
        (1214, 1137, 1454, 1257),
        (1464, 1137, 1704, 1257),
        (1714, 1137, 1954, 1257),
        (1214, 1269, 1454, 1389),
        (1464, 1269, 1704, 1389),
        (1714, 1269, 1954, 1389),
        (1214, 1401, 1454, 1521),
        (1464, 1401, 1704, 1521),
        (1714, 1401, 1954, 1521),
    ],
    "B": [
        (1214, 1660, 1454, 1780),
        (1464, 1660, 1704, 1780),
        (1714, 1660, 1954, 1780),
        (1214, 1792, 1454, 1912),
        (1464, 1792, 1704, 1912),
        (1714, 1792, 1954, 1912),
    ],
    "C": [
        (1214, 2051, 1454, 2171),
        (1464, 2051, 1704, 2171),
        (1714, 2051, 1954, 2171),
    ],
    "D": [
        (1214, 2417, 1454, 2537),
        (1464, 2417, 1704, 2537),
        (1714, 2417, 1954, 2537),
        (1214, 2549, 1454, 2669),
        (1464, 2549, 1704, 2669),
        (1714, 2549, 1954, 2669),
        (1214, 2681, 1454, 2801),
        (1464, 2681, 1704, 2801),
        (1714, 2681, 1954, 2801),
        (1214, 2813, 1454, 2933),
        (1464, 2813, 1704, 2933),
        (1714, 2813, 1954, 2933),
        (1214, 2945, 1454, 3065),
        (1464, 2945, 1704, 3065),
        (1714, 2945, 1954, 3065),
        (1214, 3077, 1454, 3197),
        (1464, 3077, 1704, 3197),
        (1714, 3077, 1954, 3197),
        (1214, 3209, 1454, 3329),
        (1464, 3209, 1704, 3329),
        (1714, 3209, 1954, 3329),
        (1214, 3341, 1454, 3461),
        (1464, 3341, 1704, 3461),
        (1714, 3341, 1954, 3461),
    ],
}

# ==========================
# AZUL / ANCLA (TOLERANTE)
# ==========================
def extract_blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # cualquier color saturado
    return cv2.inRange(
        hsv,
        np.array([85, 20, 100]),
        np.array([125, 255, 255])
    )

def find_anchor(img, search_zone):
    x0, y0, x1, y1 = search_zone
    roi = img[y0:y1, x0:x1]

    mask = extract_blue_mask(roi)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    best = None
    best_score = 1e9

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 40 or h < 40:
            continue
        score = y * 2 + x
        if score < best_score:
            best_score = score
            best = (x, y)

    if best is None:
        return None

    return best[0] + x0, best[1] + y0

# ==========================
# SAFE CROP (LA CLAVE)
# ==========================
def safe_crop(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    xx1 = max(0, x1 + SAFE_MARGIN)
    yy1 = max(0, y1 + SAFE_MARGIN)
    xx2 = min(w, x2 - SAFE_MARGIN)
    yy2 = min(h, y2 - SAFE_MARGIN)

    if xx2 <= xx1 or yy2 <= yy1:
        return None

    return img[yy1:yy2, xx1:xx2]

# ==========================
# MAIN
# ==========================
for archivo in os.listdir(IMG_PATH):
    if not archivo.lower().endswith(".png"):
        continue

    img = cv2.imread(os.path.join(IMG_PATH, archivo))
    if img is None:
        continue

    h, w = img.shape[:2]
    sx, sy = w / BASE_WIDTH, h / BASE_HEIGHT
    name = os.path.splitext(archivo)[0]

    debug = img.copy()

    scaled = {
        k: [(int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)) for x1,y1,x2,y2 in v]
        for k, v in BLOCKS.items()
    }
    
    search_zone = (
        int(0.2*w),
        int(0.1*h),
        int(0.8*w),
        int(0.4*h)
    )


    anchor = find_anchor(
        img,
        search_zone
    )

    # 🚨 SI NO HAY ANCLA → SALTAR ACTA
    if anchor is None:
        print(f"⚠️ Sin ancla: {name}")
        ACTAS_SIN_ANCLA.append(name)
        continue

    # ✅ solo si hay ancla
    base_x, base_y = scaled["A"][0][:2]
    dx = anchor[0] - base_x
    dy = anchor[1] - base_y

    for block, cells in scaled.items():
        for i, (x1, y1, x2, y2) in enumerate(cells, 1):

            xx1 = x1 + dx
            yy1 = y1 + dy
            xx2 = x2 + dx
            yy2 = y2 + dy

            # debug EXACTO
            cv2.rectangle(debug, (xx1, yy1), (xx2, yy2), (0,255,0), 1)

            crop = safe_crop(img, xx1, yy1, xx2, yy2)
            if crop is None:
                continue

            cv2.imwrite(
                os.path.join(OUT_CROPS, f"{name}_{block}_{i}.png"),
                crop
            )

    cv2.imwrite(os.path.join(OUT_DEBUG, archivo), debug)
    print(f"✅ {archivo}")

with open("actas_sin_ancla.json", "w", encoding="utf-8") as f:
    json.dump(
        {"sin_ancla": ACTAS_SIN_ANCLA},
        f,
        indent=2,
        ensure_ascii=False
    )

print(f"📄 Actas sin ancla registradas: {len(ACTAS_SIN_ANCLA)}")


print("🎉 Recorte generado EXACTAMENTE desde el debug")
