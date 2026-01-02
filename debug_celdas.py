import os
import cv2
import numpy as np

# ==========================
# CONFIG
# ==========================
IMG_PATH = "debug"     # carpeta con PNGs
OUTPUT = "debug_overlay"
os.makedirs(OUTPUT, exist_ok=True)

BASE_WIDTH = 3163
BASE_HEIGHT = 5209

# ==========================
# BLOQUES BASE (TUS COORDENADAS)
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
# AZUL / ANCLA
# ==========================
def extract_blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    

    # cualquier color saturado
    return cv2.inRange(
        hsv,
        np.array([80, 45, 80]),
        np.array([130, 255, 255])
    )




def find_blue_anchor_corner(img, search_zone):
    x0, y0, x1, y1 = search_zone
    roi = img[y0:y1, x0:x1]

    mask = extract_blue_mask(roi)
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    best = None
    best_score = 1e9

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)

        # filtros suaves
        if w < 40 or h < 40:
            continue

        # score: arriba + izquierda
        score = y * 2 + x

        if score < best_score:
            best_score = score
            best = (x, y, w, h)

    if best is None:
        return None

    x, y, w, h = best
    return x + x0, y + y0


# ==========================
# MAIN DEBUG
# ==========================
for archivo in os.listdir(IMG_PATH):
    if not archivo.lower().endswith(".png"):
        continue

    img = cv2.imread(os.path.join(IMG_PATH, archivo))
    if img is None:
        continue

    h, w = img.shape[:2]
    sx, sy = w / BASE_WIDTH, h / BASE_HEIGHT

    debug = img.copy()

    # escalar celdas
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


    # buscar ancla azul
    anchor = find_blue_anchor_corner(
        img,
        search_zone
    )

    if anchor is None:
        print(f"❌ No se detectó ancla en {archivo}")
        continue

    # base teórica
    base_x, base_y = scaled["A"][0][:2]
    dx = anchor[0] - base_x
    dy = anchor[1] - base_y

    print(f"{archivo} → dx={dx}, dy={dy}")

    # dibujar ancla
    cv2.circle(debug, anchor, 8, (0, 0, 255), -1)
    cv2.putText(
        debug,
        "ANCLA",
        (anchor[0] + 5, anchor[1] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    # dibujar celdas
    for block, cells in scaled.items():
        color = (0, 255, 0) if block == "A" else (255, 0, 0)

        for (x1, y1, x2, y2) in cells:
            xx1 = x1 + dx
            yy1 = y1 + dy
            xx2 = x2 + dx
            yy2 = y2 + dy

            cv2.rectangle(
                debug,
                (xx1, yy1),
                (xx2, yy2),
                color,
                2
            )

    out = os.path.join(OUTPUT, archivo)
    cv2.imwrite(out, debug)
    print(f"🖼️ Debug guardado: {out}")

print("✅ Debug visual completado")
