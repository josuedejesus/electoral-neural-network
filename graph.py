import os
import json
import matplotlib.pyplot as plt

CARPETA_RESULTADOS = "resultados_procesados"
CARPETA_GRAFICAS = "graficas"

os.makedirs(CARPETA_GRAFICAS, exist_ok=True)

# ==========================
# PARTIDOS (ORDEN FIJO)
# ==========================
PARTIDOS = [
    "dc_votes",
    "libre_votes",
    "pinu_votes",
    "liberal_votes",
    "nacional_votes",
]

LABELS = {
    "dc_votes": "DC",
    "libre_votes": "LIBRE",
    "pinu_votes": "PINU",
    "liberal_votes": "LIBERAL",
    "nacional_votes": "NACIONAL",
}

COLORES = [
    "#6AA84F",   # DC - verde pastel
    "#cc0000",   # LIBRE - rojo pastel (tipo coral)
    "#E69138",   # PINU - naranja pastel
    "#EE2400",   # LIBERAL - rojo claro pastel
    "#3D85C6",   # NACIONAL - azul pastel
]





# ==========================
# CARGAR RESULTADOS
# ==========================
def cargar_resultados():
    resultados = []

    for archivo in os.listdir(CARPETA_RESULTADOS):
        if not archivo.endswith(".json"):
            continue
        if archivo.startswith("_"):
            continue

        with open(
            os.path.join(CARPETA_RESULTADOS, archivo),
            "r",
            encoding="utf-8"
        ) as f:
            resultados.append(json.load(f))

    return resultados

# ==========================
# ACUMULAR VOTOS
# ==========================
def acumular_votos(resultados, solo_inconsistentes=False):
    totales = {p: 0 for p in PARTIDOS}

    for r in resultados:
        if solo_inconsistentes and not r.get("inconsistent"):
            continue
        if not solo_inconsistentes and r.get("inconsistent"):
            continue

        for p in PARTIDOS:
            totales[p] += int(r.get(p, 0))

    return totales

# ==========================
# GRAFICA PIE
# ==========================
def graficar_pie(totales, titulo, nombre_archivo):
    valores = []
    etiquetas = []
    colores = []

    for i, p in enumerate(PARTIDOS):
        v = totales[p]
        if v <= 0:
            continue
        valores.append(v)
        etiquetas.append(LABELS[p])
        colores.append(COLORES[i])

    if not valores:
        print(f"⚠️ No hay datos para {titulo}")
        return

    # FIGURA DE TAMAÑO FIJO
    fig = plt.figure(figsize=(7, 7), facecolor="white")
    ax = fig.add_subplot(111)

    # POSICIÓN FIJA DEL PIE (CENTRADO)
    ax.set_position([0.15, 0.15, 0.7, 0.7])

    wedges, texts, autotexts = ax.pie(
        valores,
        labels=etiquetas,
        colors=colores,
        autopct="%1.1f%%",
        startangle=90,
        textprops=dict(color="#333333", fontsize=10),
        wedgeprops=dict(edgecolor="#444444", linewidth=0.8)
    )

    # Estilo de porcentajes (menos invasivo)
    for autotext in autotexts:
        autotext.set_fontsize(9)
        autotext.set_color("#222222")

    ax.set_title(
        titulo,
        fontsize=13,
        pad=20
    )

    ax.axis("equal")

    ruta = os.path.join(CARPETA_GRAFICAS, nombre_archivo)
    plt.savefig(ruta, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"📊 Gráfica guardada: {ruta}")

# ==========================
# API PUBLICA
# ==========================
def generar_grafica_pie_validas():
    resultados = cargar_resultados()
    totales = acumular_votos(resultados, solo_inconsistentes=False)

    graficar_pie(
        totales,
        "Resultados por Partido (Actas Válidas)",
        "resultados_partidos_validas.png"
    )

def generar_grafica_pie_inconsistentes():
    resultados = cargar_resultados()
    totales = acumular_votos(resultados, solo_inconsistentes=True)

    graficar_pie(
        totales,
        "Resultados por Partido (Actas Inconsistentes)",
        "resultados_partidos_inconsistentes.png"
    )
