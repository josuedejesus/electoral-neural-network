import os
import json
import shutil

# ==========================
# CONFIG
# ==========================
JSON_PATH = "actas_sin_ancla.json"
SRC_DIR = "actas_png"
DST_DIR = "actas_sin_ancla"

os.makedirs(DST_DIR, exist_ok=True)

# ==========================
# CARGAR JSON
# ==========================
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

actas = data.get("sin_ancla", [])

print(f"📄 Actas a copiar: {len(actas)}")

# ==========================
# COPIAR ACTAS
# ==========================
copiadas = 0
faltantes = []

for acta in actas:
    filename = f"{acta}.png"
    src = os.path.join(SRC_DIR, filename)
    dst = os.path.join(DST_DIR, filename)

    if not os.path.exists(src):
        print(f"❌ No existe: {filename}")
        faltantes.append(acta)
        continue

    shutil.copy2(src, dst)
    copiadas += 1
    print(f"✅ Copiada: {filename}")

# ==========================
# RESUMEN
# ==========================
print("\n📊 RESUMEN")
print(f"✔️ Copiadas: {copiadas}")
print(f"⚠️ Faltantes: {len(faltantes)}")

if faltantes:
    print("Actas faltantes:", faltantes)
