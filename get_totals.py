import os
import json
from collections import defaultdict


def generar_sumatoria_nacional(
    carpeta_entrada="resultados_procesados",
    archivo_validas="sumatoria_nacional_validas.json",
    archivo_inconsistentes="sumatoria_nacional_inconsistentes.json"
):
    """
    Lee todos los JSON procesados y genera dos sumatorias:
    - Una con actas válidas
    - Otra con actas inconsistentes
    """

    totales_validas = defaultdict(int)
    totales_inconsistentes = defaultdict(int)

    # ==========================
    # 🔁 RECORRER TODOS LOS JSON
    # ==========================

    for archivo in os.listdir(carpeta_entrada):

        if not archivo.endswith(".json"):
            continue

        ruta = os.path.join(carpeta_entrada, archivo)

        try:
            with open(ruta, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ Error leyendo {archivo}: {e}")
            continue

        es_inconsistente = data.get("inconsistent", True)

        # ==========================
        # ➕ SUMAR SEGÚN CONSISTENCIA
        # ==========================

        for clave, valor in data.items():

            # solo sumar números reales
            if not isinstance(valor, int):
                continue

            # no sumar el campo de control directamente
            if clave == "inconsistent":
                continue

            if es_inconsistente:
                totales_inconsistentes[clave] += valor
            else:
                totales_validas[clave] += valor

        estado = "❌ INCONSISTENTE" if es_inconsistente else "✅ VÁLIDA"
        print(f"{estado}: {archivo}")

    # ==========================
    # 💾 GUARDAR RESULTADOS FINALES
    # ==========================

    with open(archivo_validas, "w", encoding="utf-8") as f:
        json.dump(totales_validas, f, indent=2, ensure_ascii=False)

    with open(archivo_inconsistentes, "w", encoding="utf-8") as f:
        json.dump(totales_inconsistentes, f, indent=2, ensure_ascii=False)

    print("\n🏁 SUMATORIA NACIONAL COMPLETADA")
    print(f"✅ Actas válidas → {archivo_validas}")
    print(f"❌ Actas inconsistentes → {archivo_inconsistentes}")
