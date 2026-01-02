import cv2
import os
import shutil

ORIGEN = "./dataset/uncertain"
DESTINO = "dataset"

os.makedirs(DESTINO, exist_ok=True)

for i in range(10):
    os.makedirs(os.path.join(DESTINO, str(i)), exist_ok=True)

imagenes = [f for f in os.listdir(ORIGEN) if f.lower().endswith(".png")]
imagenes.sort()

print("✅ Controles:")
print("0–9 → guardar como ese número")
print("d   → saltar")
print("q   → salir")

for nombre in imagenes:

    ruta = os.path.join(ORIGEN, nombre)
    img = cv2.imread(ruta)

    if img is None:
        continue

    cv2.imshow("CLASIFICADOR", img)

    tecla = cv2.waitKey(0) & 0xFF

    if tecla == ord("q"):
        break

    elif tecla == ord("d"):
        continue

    elif ord("0") <= tecla <= ord("9"):
        numero = chr(tecla)
        destino = os.path.join(DESTINO, numero, nombre)
        shutil.move(ruta, destino)
        print(f"✅ {nombre} → {numero}")

cv2.destroyAllWindows()
print("✅ Clasificación terminada")
