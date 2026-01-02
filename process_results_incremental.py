import os
import json
import re

STATE_FILE = "resultados_procesados/_estado.json"


def procesar_resultados_incremental(
    carpeta_entrada="resultados_por_acta",
    carpeta_salida="resultados_procesados"
):
    os.makedirs(carpeta_salida, exist_ok=True)

    # ==========================
    # CARGAR ESTADO
    # ==========================
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            estado = json.load(f)
    else:
        estado = {
            "procesadas": []
        }

    procesadas_set = set(estado["procesadas"])
    nuevas_procesadas = []

    actas_inconsistentes = []

    # ==========================
    # FORMAR NÚMERO
    # ==========================
    def formar_numero(dic, base):
        return int(
            str(dic.get(f"{base}_int_1", 0)) +
            str(dic.get(f"{base}_int_2", 0)) +
            str(dic.get(f"{base}_int_3", 0))
        )

    # ==========================
    # SOLO NUEVOS JSON
    # ==========================
    for archivo in os.listdir(carpeta_entrada):

        if not archivo.endswith(".json"):
            continue

        nombre = os.path.splitext(archivo)[0]
        if nombre in procesadas_set:
            continue  # 👈 YA PROCESADA

        with open(os.path.join(carpeta_entrada, archivo), "r", encoding="utf-8") as f:
            datos = json.load(f)

        resultado = {}
        bases = set()

        for k in datos:
            m = re.match(r"(.+)_int_[123]", k)
            if m:
                bases.add(m.group(1))

        for base in bases:
            resultado[base] = formar_numero(datos, base)

        suma = 0
        for k, v in resultado.items():
            if "_votes" in k or k.startswith("blank") or k.startswith("invalid"):
                suma += int(v)

        resultado["sum"] = suma

        used = resultado.get("used")

        if used is None:
            resultado["inconsistent"] = True
            resultado["validation_reason"] = "used_missing"
            actas_inconsistentes.append(nombre)
        else:
            diff = abs(suma - int(used))

            if diff <= 2:
                resultado["inconsistent"] = False
                resultado["validation_reason"] = "ok_tolerance_applied"
            else:
                resultado["inconsistent"] = True
                resultado["validation_reason"] = f"sum_differs_from_used_by_{diff}"
                actas_inconsistentes.append(nombre)



        # guardar resultado individual
        with open(
            os.path.join(carpeta_salida, archivo),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(resultado, f, indent=2, ensure_ascii=False)

        nuevas_procesadas.append(nombre)

    # ==========================
    # ACTUALIZAR ESTADO
    # ==========================
    estado["procesadas"].extend(nuevas_procesadas)

    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2)
        
        # ==========================
    # GUARDAR ACTAS INCONSISTENTES
    # ==========================
    ruta_inconsistentes = os.path.join(
        carpeta_salida,
        "actas_inconsistentes.json"
    )

    # cargar inconsistentes previas (si existen)
    if os.path.exists(ruta_inconsistentes):
        with open(ruta_inconsistentes, "r", encoding="utf-8") as f:
            data_inc = json.load(f)
            inconsistentes_previas = set(data_inc.get("actas", []))
    else:
        inconsistentes_previas = set()

    # unir con las nuevas
    inconsistentes_final = sorted(
        inconsistentes_previas.union(actas_inconsistentes)
    )

    with open(ruta_inconsistentes, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total": len(inconsistentes_final),
                "actas": inconsistentes_final
            },
            f,
            indent=2,
            ensure_ascii=False
        )


    return {
        "nuevas": len(nuevas_procesadas),
        "inconsistentes": actas_inconsistentes
    }
