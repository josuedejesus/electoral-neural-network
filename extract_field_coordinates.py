import cv2
import numpy as np

# ==========================
# CONFIG
# ==========================
IMG_RUTA = "./actas_base/8494.png"
SCALE = 0.35

CELL_W = 240
CELL_H = 120

ROW_GAP = 12   # separación vertical entre filas (px)
COL_GAP = 10

# Bloques:
# tecla : (prefijo, filas, columnas)
BLOCKS = {
    1: ("A", 3, 3),
    2: ("B", 2, 3),
    3: ("C", 1, 3),
    4: ("D", 8, 3),
}

# ==========================
# LOAD IMAGE
# ==========================
img_original = cv2.imread(IMG_RUTA)
if img_original is None:
    raise Exception("❌ No se pudo cargar la imagen base")

H, W = img_original.shape[:2]
img_view_base = cv2.resize(
    img_original,
    (int(W * SCALE), int(H * SCALE))
)
img_view = img_view_base.copy()

print("✅ Imagen cargada:", W, "x", H)

# ==========================
# DATA
# ==========================
blocks = []          # bloques colocados
current_block = 1   # bloque activo (1,2,3)

# ==========================
# DRAW
# ==========================
def redraw():
    global img_view
    img_view = img_view_base.copy()

    for blk in blocks:
        for cell in blk["cells"]:
            x1, y1, x2, y2 = cell["coords"]

            cv2.rectangle(
                img_view,
                (int(x1 * SCALE), int(y1 * SCALE)),
                (int(x2 * SCALE), int(y2 * SCALE)),
                (0, 255, 0), 2
            )

            cv2.putText(
                img_view,
                cell["name"],
                (int(x1 * SCALE) + 3, int(y1 * SCALE) + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1
            )

    cv2.imshow("ACTA", img_view)

# ==========================
# CREATE BLOCK
# ==========================
def create_block(real_x, real_y):
    prefix, rows, cols = BLOCKS[current_block]
    cells = []

    for r in range(rows):
        for c in range(cols):
            x1 = real_x + c * (CELL_W + COL_GAP)
            y1 = real_y + r * (CELL_H + ROW_GAP)
            x2 = x1 + CELL_W
            y2 = y1 + CELL_H

            # no salir de la imagen
            if x2 > W or y2 > H:
                continue

            name = f"{prefix}_{r+1}_{c+1}"
            cells.append({
                "name": name,
                "coords": (x1, y1, x2, y2)
            })

    blocks.append({
        "prefix": prefix,
        "grid": (rows, cols),
        "cells": cells
    })

    redraw()

# ==========================
# MOUSE CALLBACK
# ==========================
def mouse_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        rx = int(x / SCALE)
        ry = int(y / SCALE)
        create_block(rx, ry)

# ==========================
# WINDOW
# ==========================
cv2.namedWindow("ACTA", cv2.WINDOW_NORMAL)
cv2.imshow("ACTA", img_view)
cv2.setMouseCallback("ACTA", mouse_event)

print("\n🖱️ Click = colocar bloque")
print("⌨️ 1 = bloque 3x3")
print("⌨️ 2 = bloque 3x6")
print("⌨️ 3 = bloque 3x8")
print("⌨️ Z = borrar último bloque")
print("⌨️ C = limpiar todo")
print("❌ ESC = salir")

# ==========================
# LOOP
# ==========================
while True:
    key = cv2.waitKey(30) & 0xFF

    if key == 27:  # ESC
        break

    elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
        current_block = int(chr(key))
        print(f"🔲 Bloque seleccionado: {BLOCKS[current_block][0]}")

    elif key == ord("z"):
        if blocks:
            blocks.pop()
            redraw()

    elif key == ord("c"):
        blocks.clear()
        redraw()

cv2.destroyAllWindows()

# ==========================
# OUTPUT
# ==========================
print("\n✅ COORDENADAS FINALES:\n")

for blk in blocks:
    for cell in blk["cells"]:
        x1, y1, x2, y2 = cell["coords"]
        print(f'"{cell["name"]}": ({x1}, {y1}, {x2}, {y2}),')

input("\nPresiona ENTER para cerrar...")
