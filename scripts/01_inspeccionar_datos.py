
from pathlib import Path
import gzip
import csv

# Raíz del proyecto: Proyecto_Pokec
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FILES = {
    "perfiles": "soc-pokec-profiles.txt.gz",
    "relaciones": "soc-pokec-relationships.txt.gz",
}


def inspeccionar_archivo(nombre, cantidad=5):
    ruta = RAW / nombre

    print(f"\n{'=' * 70}")
    print(f"ARCHIVO: {nombre}")
    print(f"Tamaño comprimido: {ruta.stat().st_size:,} bytes")

    with gzip.open(
        ruta, "rt", encoding="utf-8", errors="replace",
        newline=""
    ) as archivo:
        lector = csv.reader(archivo, delimiter="\t")

        for i, fila in enumerate(lector):
            if i >= cantidad:
                break

            print(f"\nFila {i + 1}")
            print(f"Número de campos: {len(fila)}")
            print(f"Contenido: {fila[:12]}")

            if len(fila) > 12:
                print(f"Campos restantes: {len(fila) - 12}")


for nombre in FILES.values():
    inspeccionar_archivo(nombre)
