#!/usr/bin/env python3
import os
import re
import json
from typing import Dict, List

# ==============
# CONFIGURACIÓN
# ==============
CARPETA_ACTAS = "actas_png"   # <- cambia esto por la carpeta donde están tus PNG
EXTENSIONES = {".png", ".PNG", ".jpg", ".jpeg", ".JPG", ".JPEG", ".pdf"}  # si quieres incluir otros formatos
RANGO_INICIO = 1
RANGO_FIN = 19180
SALIDA_JSON = "resumen_actas.json"

# =========================
# LÓGICA
# =========================
def escanear_carpeta(carpeta: str) -> Dict[int, List[str]]:
    """Retorna un dict: numero_acta -> [archivos con ese numero]"""
    patron = re.compile(r"^(\d+)")
    mapping: Dict[int, List[str]] = {}
    otros_fuera_rango: Dict[int, List[str]] = {}

    for nombre in sorted(os.listdir(carpeta)):
        ruta = os.path.join(carpeta, nombre)
        if not os.path.isfile(ruta):
            continue
        _, ext = os.path.splitext(nombre)
        if ext not in EXTENSIONES:
            continue

        m = patron.match(nombre)
        if not m:
            # no tiene formato NUM_... -> lo ignoramos (podés registrarlo si querés)
            continue

        try:
            num = int(m.group(1))
        except ValueError:
            continue

        if RANGO_INICIO <= num <= RANGO_FIN:
            mapping.setdefault(num, []).append(nombre)
        else:
            otros_fuera_rango.setdefault(num, []).append(nombre)

    return mapping, otros_fuera_rango

def analizar(mapping: Dict[int, List[str]], otros_fuera_rango: Dict[int, List[str]]):
    todos_presentes = sorted(mapping.keys())
    missing = [n for n in range(RANGO_INICIO, RANGO_FIN + 1) if n not in mapping]
    duplicates = {str(num): files for num, files in mapping.items() if len(files) > 1}
    out_of_range = {str(num): files for num, files in otros_fuera_rango.items()}

    resumen = {
        "range": {"start": RANGO_INICIO, "end": RANGO_FIN},
        "stats": {
            "total_expected": RANGO_FIN - RANGO_INICIO + 1,
            "found_unique_numbers": len(todos_presentes),
            "missing_count": len(missing),
            "duplicate_numbers_count": len(duplicates),
            "files_out_of_range_count": sum(len(v) for v in out_of_range.values())
        },
        "missing": missing,
        "duplicates": duplicates,
        "out_of_range": out_of_range
    }
    return resumen

def guardar_json(resumen, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"✅ Resumen guardado en: {path}")

def main():
    if not os.path.isdir(CARPETA_ACTAS):
        print(f"❌ La carpeta '{CARPETA_ACTAS}' no existe. Ajusta CARPETA_ACTAS en el script.")
        return

    mapping, otros = escanear_carpeta(CARPETA_ACTAS)
    resumen = analizar(mapping, otros)
    guardar_json(resumen, SALIDA_JSON)

    # Resumen por consola
    print("📌 Resumen:")
    print(f"  Rango esperado: {RANGO_INICIO} -> {RANGO_FIN}")
    print(f"  Números únicos encontrados dentro del rango: {resumen['stats']['found_unique_numbers']}")
    print(f"  Números faltantes: {resumen['stats']['missing_count']}")
    print(f"  Números con duplicados: {resumen['stats']['duplicate_numbers_count']}")
    print(f"  Archivos con número fuera del rango: {resumen['stats']['files_out_of_range_count']}")
    if resumen["stats"]["missing_count"] <= 50:
        print("  Missing list (preview):", resumen["missing"])
    else:
        print("  Missing list demasiado larga para mostrar aquí. Revisa el JSON.")

if __name__ == "__main__":
    main()
