
from pathlib import Path

import pandas as pd

# Rutas del proyecto
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo procesado: {DATA_PATH}"
    )

# Leer una muestra; no cargamos los 1,6 millones de perfiles todavía.
df = pd.read_csv(
    DATA_PATH,
    compression="infer",
    nrows=2000,
    low_memory=False,
)

print("\n" + "=" * 70)
print("DIMENSIONES DE LA MUESTRA")
print("=" * 70)
print(f"Filas leídas: {len(df):,}")
print(f"Columnas encontradas: {len(df.columns)}")

print("\n" + "=" * 70)
print("NOMBRES DE LAS COLUMNAS")
print("=" * 70)

for columna in df.columns:
    print(repr(columna))

# Buscar columnas independientemente de mayúsculas/minúsculas.
objetivos = [
    "user_id",
    "age",
    "gender",
    "region",
    "last_login",
    "registration",
    "body",
    "completed_level_of_education",
    "relation_to_smoking",
    "relation_to_alcohol",
]

mapa = {str(c).strip().lower(): c for c in df.columns}

print("\n" + "=" * 70)
print("MUESTRA DE LAS VARIABLES DE INTERÉS")
print("=" * 70)

for nombre in objetivos:
    columna_real = mapa.get(nombre)

    if columna_real is None:
        print(f"\n[{nombre}] NO ENCONTRADA")
        continue

    serie = df[columna_real]

    print(f"\n--- {columna_real} ---")
    print(f"Valores ausentes en la muestra: {serie.isna().sum()}")
    print("Ejemplos:")
    print(serie.drop_duplicates().head(12).to_string(index=False))

    # En las variables textuales, observar las respuestas más frecuentes.
    if serie.dtype == "object":
        print("Valores más frecuentes:")
        print(serie.value_counts(dropna=False).head(10).to_string())

print("\nAuditoría terminada. No se modificó ningún archivo.")
