import os
import cv2
import torch
import torch.nn as nn
import json
import numpy as np
from PIL import Image
from torchvision import transforms
import gc

from process_results_incremental import procesar_resultados_incremental
from process_results import procesar_resultados_actas
from get_totals import generar_sumatoria_nacional
from graph import generar_grafica_pie_validas, generar_grafica_pie_inconsistentes

# ==========================
# CONFIG
# ==========================
CARPETA_ACTAS = "actas_png"
CARPETA_SALIDA = "resultados_por_acta"
CARPETA_DEBUG = "debug_celdas"
MODELO_PATH = "digit_cnn_best.pth"

BASE_WIDTH  = 3163
BASE_HEIGHT = 5209
SAFE_MARGIN = 3

DEBUG = False

os.makedirs(CARPETA_SALIDA, exist_ok=True)
os.makedirs(CARPETA_DEBUG, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# MODELO
# ==========================
class DigitCNNv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128*4*4,256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256,10)
        )

    def forward(self,x):
        return self.classifier(self.features(x))

model = DigitCNNv2().to(DEVICE)
model.load_state_dict(torch.load(MODELO_PATH, map_location=DEVICE))
model.eval()

transform_cnn = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================
# BLOQUES BASE (ESTRUCTURA)
# ==========================
BLOCKS = {
    "A": [
        (1214,1137,1454,1257),
        (1464,1137,1704,1257),
        (1714,1137,1954,1257),
        (1214,1269,1454,1389),
        (1464,1269,1704,1389),
        (1714,1269,1954,1389),
        (1214,1401,1454,1521),
        (1464,1401,1704,1521),
        (1714,1401,1954,1521),
    ],
    "B": [
        (1214,1660,1454,1780),
        (1464,1660,1704,1780),
        (1714,1660,1954,1780),
        (1214,1792,1454,1912),
        (1464,1792,1704,1912),
        (1714,1792,1954,1912),
    ],
    "C": [
        (1214,2051,1454,2171),
        (1464,2051,1704,2171),
        (1714,2051,1954,2171),
    ],
    "D": [
        (1214,2417,1454,2537),
        (1464,2417,1704,2537),
        (1714,2417,1954,2537),
        (1214,2549,1454,2669),
        (1464,2549,1704,2669),
        (1714,2549,1954,2669),
        (1214,2681,1454,2801),
        (1464,2681,1704,2801),
        (1714,2681,1954,2801),
        (1214,2813,1454,2933),
        (1464,2813,1704,2933),
        (1714,2813,1954,2933),
        (1214,2945,1454,3065),
        (1464,2945,1704,3065),
        (1714,2945,1954,3065),
        (1214,3077,1454,3197),
        (1464,3077,1704,3197),
        (1714,3077,1954,3197),
        (1214,3209,1454,3329),
        (1464,3209,1704,3329),
        (1714,3209,1954,3329),
        (1214,3341,1454,3461),
        (1464,3341,1704,3461),
        (1714,3341,1954,3461),
    ]
}

# ==========================
# MAPEO MATRIZ → BLOQUE
# ==========================
MATRIX_MAP = {
    "received_int": ("A", 0),
    "remaining_int": ("A", 3),
    "used_int": ("A", 6),
    "citizens_int": ("B", 0),
    "members_jrv_int": ("B", 3),
    "voters_total_int": ("C", 0),
    "dc_votes_int": ("D", 0),
    "libre_votes_int": ("D", 3),
    "pinu_votes_int": ("D", 6),
    "liberal_votes_int": ("D", 9),
    "nacional_votes_int": ("D", 12),
    "blank_int": ("D", 15),
    "invalid_int": ("D", 18),
    "total_int": ("D", 21),
}

def preprocess_digit(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # CLAHE suave
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )
    gray = clahe.apply(gray)

    # blur MUY leve (opcional)
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    return gray


# ==========================
# ANCLA
# ==========================
def extract_blue_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # cualquier color saturado
    return cv2.inRange(
        hsv,
        np.array([80, 45, 80]),
        np.array([130, 255, 255])
    )

def find_anchor(img, zone):
    x0,y0,x1,y1 = zone
    roi = img[y0:y1, x0:x1]
    mask = extract_blue_mask(roi)
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best=None; score=1e9
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w<40 or h<40: continue
        s = y*2+x
        if s<score:
            score=s; best=(x,y)
    return None if best is None else (best[0]+x0, best[1]+y0)

def safe_crop(img,x1,y1,x2,y2):
    h,w=img.shape[:2]
    x1=max(0,x1+SAFE_MARGIN)
    y1=max(0,y1+SAFE_MARGIN)
    x2=min(w,x2-SAFE_MARGIN)
    y2=min(h,y2-SAFE_MARGIN)
    if x2<=x1 or y2<=y1: return None
    return img[y1:y2,x1:x2]

# ==========================
# MAIN
# ==========================
procesados = 0
errores = 0
total = len([f for f in os.listdir(CARPETA_ACTAS) if f.endswith(".png")])

torch.set_grad_enabled(False)

for idx, archivo in enumerate(os.listdir(CARPETA_ACTAS), start=1):
    if not archivo.endswith(".png"):
        continue

    try:
        img = cv2.imread(os.path.join(CARPETA_ACTAS, archivo))
        if img is None:
            raise Exception("No se pudo leer la imagen")

        H, W, _ = img.shape
        sx, sy = W / BASE_WIDTH, H / BASE_HEIGHT

        anchor = find_anchor(
            img,
            (int(.2 * W), int(.1 * H), int(.8 * W), int(.4 * H))
        )
        if anchor is None:
            raise Exception("Sin ancla azul")

        base_x, base_y = int(1214 * sx), int(1137 * sy)
        dx, dy = anchor[0] - base_x, anchor[1] - base_y

        resultados = {}
        name = os.path.splitext(archivo)[0]

        for key, (block, start) in MATRIX_MAP.items():
            for i in range(3):
                x1, y1, x2, y2 = BLOCKS[block][start + i]
                x1 = int(x1 * sx) + dx
                y1 = int(y1 * sy) + dy
                x2 = int(x2 * sx) + dx
                y2 = int(y2 * sy) + dy

                crop = safe_crop(img, x1, y1, x2, y2)
                if crop is None:
                    continue
                if DEBUG:
                    # ==========================
                    # DEBUG: GUARDAR TODOS LOS RECORTES
                    # ==========================
                    cv2.imwrite(
                        os.path.join(
                            CARPETA_DEBUG,
                            f"{name}_{key}_{i+1}.png"
                        ),
                        crop
                    )


                proc = preprocess_digit(crop)

                t = transform_cnn(
                    Image.fromarray(proc)
                ).unsqueeze(0).to(DEVICE)


                with torch.inference_mode():
                    logits = model(t)
                    probs = torch.softmax(logits, dim=1)
                    conf, pred = torch.max(probs, dim=1)

                conf = conf.item()
                pred = pred.item()

                # 🔑 UMBRAL DE CONFIANZA
                if conf < 0.65:
                    pred = 0   # o tratar como blank / cero electoral

                resultados[f"{key}_{i+1}"] = pred


                del t

        with open(f"{CARPETA_SALIDA}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)

        procesados += 1
        print(f"✅ [{procesados}] {archivo}")
        
        if procesados % 20 == 0:
            print("🔁 Procesamiento incremental...")
            info = procesar_resultados_incremental()
            print(f"   nuevas procesadas: {info['nuevas']}")
            print(f"   inconsistentes nuevas: {len(info['inconsistentes'])}")

            generar_sumatoria_nacional()
            generar_grafica_pie_validas()
            generar_grafica_pie_inconsistentes()
            torch.cuda.empty_cache()
            gc.collect()


        if procesados % 20 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    except Exception as e:
        errores += 1
        print(f"❌ ERROR en {archivo}: {e}")




# ==========================
# 🏁 PIPELINE FINAL
# ==========================
print("\n🏁 EJECUTANDO PIPELINE FINAL...\n")
info = procesar_resultados_incremental()
generar_sumatoria_nacional()
generar_grafica_pie_validas()
generar_grafica_pie_inconsistentes()

print("\n🏁 COMPLETADO")
print(f"✅ Procesadas: {procesados}")
print(f"❌ Errores: {errores}")
