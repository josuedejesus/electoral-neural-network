import os
import re
import json
from pathlib import Path

CARPETA = "actas_png"
LOG_DELETED = "deleted_duplicates.txt"

# Regex: número antes del primer _
PATRON = re.compile(r"^(\d+)_")

# Crear log limpio
with open(LOG_DELETED, "w", encoding="utf-8") as f:
    f.write("=== ARCHIVOS DUPLICADOS ELIMINADOS ===\n\n")

if not os.path.exists(CARPETA):
    print(f"❌ La carpeta '{CARPETA}' no existe.")
    exit()

# Map: numero -> [lista de archivos]
duplicados = {}

# Recorremos la carpeta
for archivo in sorted(os.listdir(CARPETA)):
    ruta = os.path.join(CARPETA, archivo)

    if not os.path.isfile(ruta):
        continue

    m = PATRON.match(archivo)
    if not m:
        continue

    numero = int(m.group(1))
    duplicados.setdefault(numero, []).append(archivo)

# Eliminamos solo si hay más de uno
total_eliminados = 0

for numero, archivos in duplicados.items():
    if len(archivos) > 1:
        archivos_ordenados = sorted(archivos)  # mantiene orden alfabético
        archivo_a_eliminar = archivos_ordenados[0]  # ELIMINAR LA PRIMERA

        ruta_eliminar = os.path.join(CARPETA, archivo_a_eliminar)

        try:
            os.remove(ruta_eliminar)
            total_eliminados += 1
            
            with open(LOG_DELETED, "a", encoding="utf-8") as f:
                f.write(f"NUM {numero} → eliminado: {archivo_a_eliminar}\n")

            print(f"🗑 Eliminado duplicado: {archivo_a_eliminar}")

        except Exception as e:
            print(f"❌ Error eliminando {archivo_a_eliminar}: {e}")

print(f"\n✅ Proceso completado. Total archivos eliminados: {total_eliminados}")
print(f"📄 Log guardado en: {LOG_DELETED}")
