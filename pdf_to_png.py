#!/usr/bin/env python3
import os
import fitz
import cv2
import numpy as np
import gc
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

CARPETA_PDF = "actas_pdf"
CARPETA_PNG = "actas_png_new"

os.makedirs(CARPETA_PNG, exist_ok=True)

# ============================
# ⚡ OBTENER LISTADO DE PDFs (rápido)
# ============================
pdfs = []
with os.scandir(CARPETA_PDF) as it:
    for entry in it:
        if entry.is_file() and entry.name.lower().endswith(".pdf"):
            pdfs.append(entry.name)

total = len(pdfs)
print(f"📄 Total de PDFs a convertir: {total}\n")

# ============================
# ⚡ FUNCIÓN DE CONVERSIÓN
# ============================
def convertir_pdf(nombre_pdf):
    try:
        ruta_pdf = os.path.join(CARPETA_PDF, nombre_pdf)
        nombre = os.path.splitext(nombre_pdf)[0]

        doc = fitz.open(ruta_pdf)
        page = doc[0]

        pix = page.get_pixmap(dpi=300)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )

        salida = os.path.join(CARPETA_PNG, f"{nombre}.png")
        cv2.imwrite(salida, img)

        doc.close()

        del pix, img, page, doc
        gc.collect()

        return (nombre_pdf, True, None)

    except Exception as e:
        return (nombre_pdf, False, str(e))

# ============================
# ⚡ PROCESAMIENTO EN PARALELO
# ============================
# Determina número ideal de workers
workers = max(2, os.cpu_count() - 1)

procesados = 0
errores = 0

with ThreadPoolExecutor(max_workers=workers) as executor:
    futures = {executor.submit(convertir_pdf, pdf): pdf for pdf in pdfs}

    for fut in tqdm(as_completed(futures), total=total, desc="Convirtiendo"):
        nombre, ok, error = fut.result()
        if ok:
            procesados += 1
        else:
            errores += 1
            print(f"\n❌ Error en {nombre}: {error}")

print("\n🏁 PROCESO FINALIZADO")
print(f"✅ Convertidos correctamente: {procesados}")
print(f"❌ Errores: {errores}")
