import cv2
import numpy as np
from PIL import Image



IMG_RUTA = "./actas_base/BASE_REFERENCIA.png"   # 🔥 SOLO PNG
SCALE = 0.35

RECT_W = 325
RECT_H = 120



img_original = cv2.imread(IMG_RUTA)

if img_original is None:
    raise Exception("❌ No se pudo cargar BASE_REFERENCIA.png")

H, W = img_original.shape[:2]

print("✅ Imagen PNG cargada correctamente")
print("📐 TAMAÑO REAL → H =", H, "W =", W)

img_vista_base = cv2.resize(img_original, (int(W * SCALE), int(H * SCALE)))
img_vista = img_vista_base.copy()


rectangulos = []
rect_seleccionado = -1
arrastrando = False
offset_x = 0
offset_y = 0


def imprimir_rectangulos():
    print("\n📦 COORDENADAS ACTUALES:")
    if not rectangulos:
        print("  (ninguna)")
    else:
        for i, (x1, y1, x2, y2) in enumerate(rectangulos, start=1):
            print(f'  "CELDA_{i}": ({x1}, {y1}, {x2}, {y2}),')

def redibujar():
    global img_vista
    img_vista = img_vista_base.copy()

    for i, (x1, y1, x2, y2) in enumerate(rectangulos, start=1):
        cv2.rectangle(
            img_vista,
            (int(x1 * SCALE), int(y1 * SCALE)),
            (int(x2 * SCALE), int(y2 * SCALE)),
            (0, 255, 0), 2
        )

        cv2.putText(
            img_vista,
            str(i),
            (int(x1 * SCALE), int(y1 * SCALE) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    cv2.imshow("ACTA", img_vista)

def dentro_rect(x, y, r):
    x1, y1, x2, y2 = r
    return x1 <= x <= x2 and y1 <= y <= y2



def click_event(event, x, y, flags, param):
    global rect_seleccionado, arrastrando, offset_x, offset_y

    real_x = int(x / SCALE)
    real_y = int(y / SCALE)

    if event == cv2.EVENT_LBUTTONDOWN:
        for i, r in enumerate(rectangulos):
            if dentro_rect(real_x, real_y, r):
                rect_seleccionado = i
                arrastrando = True
                offset_x = real_x - r[0]
                offset_y = real_y - r[1]
                return

        x_min = int(real_x - RECT_W / 2)
        y_min = int(real_y - RECT_H / 2)
        x_max = int(real_x + RECT_W / 2)
        y_max = int(real_y + RECT_H / 2)

        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(W, x_max)
        y_max = min(H, y_max)

        rectangulos.append([x_min, y_min, x_max, y_max])
        redibujar()
        imprimir_rectangulos()

    elif event == cv2.EVENT_MOUSEMOVE and arrastrando:
        if rect_seleccionado != -1:
            x_min = real_x - offset_x
            y_min = real_y - offset_y

            x_max = x_min + RECT_W
            y_max = y_min + RECT_H

            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(W, x_max)
            y_max = min(H, y_max)

            rectangulos[rect_seleccionado] = [x_min, y_min, x_max, y_max]
            redibujar()

    elif event == cv2.EVENT_LBUTTONUP:
        arrastrando = False
        rect_seleccionado = -1

cv2.namedWindow("ACTA", cv2.WINDOW_NORMAL)
cv2.imshow("ACTA", img_vista)
cv2.setMouseCallback("ACTA", click_event)

print("\n🖱️ Click = crear celda")
print("🖱️ Arrastrar = mover celda")
print("⌨️ Z = borrar última")
print("⌨️ C = limpiar todo")
print("❌ ESC = salir")



while True:
    key = cv2.waitKey(30) & 0xFF

    if key == 27:
        print("\n✅ Finalizado por el usuario.")
        break

    elif key == ord("z"):
        if rectangulos:
            rectangulos.pop()
            redibujar()
            imprimir_rectangulos()

    elif key == ord("c"):
        rectangulos.clear()
        redibujar()
        imprimir_rectangulos()

cv2.destroyAllWindows()



print("\n✅ COORDENADAS FINALES LIMPIAS:")
for i, (x1, y1, x2, y2) in enumerate(rectangulos, start=1):
    print(f'"CELDA_{i}": ({x1}, {y1}, {x2}, {y2}),')

input("\nPresiona ENTER para cerrar...")
