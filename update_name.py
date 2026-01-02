import os

CARPETA = "actas_png"  # 👈 cambia esto por la ruta a tu carpeta

for archivo in os.listdir(CARPETA):
    ruta_original = os.path.join(CARPETA, archivo)

    # Ignorar carpetas
    if not os.path.isfile(ruta_original):
        continue

    # Separar nombre y extensión
    nombre, extension = os.path.splitext(archivo)

    # Tomar solo lo que está antes del primer "_"
    if "_" in nombre:
        numero = nombre.split("_")[0]
        nuevo_nombre = f"{numero}{extension}"
        ruta_nueva = os.path.join(CARPETA, nuevo_nombre)

        # Evitar sobrescribir archivos existentes
        if not os.path.exists(ruta_nueva):
            os.rename(ruta_original, ruta_nueva)
            print(f"✔ {archivo} → {nuevo_nombre}")
        else:
            print(f"⚠ Ya existe: {nuevo_nombre}")
