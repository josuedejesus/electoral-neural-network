import os
import json
import re


def procesar_resultados_actas(
    carpeta_entrada="resultados_por_acta",
    carpeta_salida="resultados_procesados"
):
    """
    Procesa todos los JSON de una carpeta:
    - Reconstruye números desde *_int_1, *_int_2, *_int_3
    - Calcula la suma de votos
    - Verifica inconsistencias comparando SUMA vs voters_total
    - Guarda resultados procesados
    - Guarda listado de actas inconsistentes
    """

    os.makedirs(carpeta_salida, exist_ok=True)

    actas_inconsistentes = []

    # ==========================
    # FORMAR NÚMERO DESDE 3 DÍGITOS
    # ==========================
    def formar_numero(dic, base):
        d1 = str(dic.get(f"{base}_int_1", 0))
        d2 = str(dic.get(f"{base}_int_2", 0))
        d3 = str(dic.get(f"{base}_int_3", 0))
        return int(d1 + d2 + d3)

    # ==========================
    # PROCESAR JSON
    # ==========================
    for archivo in os.listdir(carpeta_entrada):

        if not archivo.endswith(".json"):
            continue

        ruta_entrada = os.path.join(carpeta_entrada, archivo)

        with open(ruta_entrada, "r", encoding="utf-8") as f:
            datos = json.load(f)

        resultado_final = {}
        bases_detectadas = set()

        # ==========================
        # DETECTAR BASES
        # ==========================
        for clave in datos:
            m = re.match(r"(.+)_int_[123]", clave)
            if m:
                bases_detectadas.add(m.group(1))

        # ==========================
        # FORMAR NÚMEROS
        # ==========================
        for base in sorted(bases_detectadas):
            resultado_final[base] = formar_numero(datos, base)

        # ==========================
        # SUMA DE VOTOS
        # ==========================
        suma_total = 0
        for clave, valor in resultado_final.items():
            if (
                "_votes" in clave
                or clave.startswith("blank")
                or clave.startswith("invalid")
            ):
                suma_total += int(valor)

        resultado_final["sum"] = suma_total

        # ==========================
        # VALIDACIÓN vs voters_total
        # ==========================
        voters_total = resultado_final.get("voters_total")
        
        print("El total de votantes es de: ", voters_total)

        if voters_total is None:
            resultado_final["inconsistent"] = True
            resultado_final["validation_reason"] = "voters_total_missing"
        else:
            diff = abs(suma_total - int(voters_total))
            
            print("La diferencia es de: ", diff)

            if diff <= 2:
                resultado_final["inconsistent"] = False
                resultado_final["validation_reason"] = "ok_tolerance_applied"
            else:
                resultado_final["inconsistent"] = True
                resultado_final["validation_reason"] = f"sum_differs_by_{diff}"


        # ==========================
        # REGISTRAR INCONSISTENCIAS
        # ==========================
        if resultado_final["inconsistent"]:
            actas_inconsistentes.append(
                os.path.splitext(archivo)[0]
            )

        # ==========================
        # GUARDAR RESULTADO
        # ==========================
        with open(
            os.path.join(carpeta_salida, archivo),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(resultado_final, f, indent=4, ensure_ascii=False)

        print(f"✅ Procesado: {archivo}")

    # ==========================
    # GUARDAR LISTADO DE INCONSISTENTES
    # ==========================
    ruta_inconsistentes = os.path.join(
        carpeta_salida,
        "actas_inconsistentes.json"
    )

    with open(ruta_inconsistentes, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total": len(actas_inconsistentes),
                "actas": actas_inconsistentes
            },
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n📄 Actas inconsistentes guardadas en:")
    print(f"   {ruta_inconsistentes}")
    print("✅ PROCESAMIENTO COMPLETO")
