from pathlib import Path
import pandas as pd

# Rutas del proyecto
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

ARCHIVO = DATA / "profiles.csv.gz"

# Leer los datos: "null" se interpreta como dato ausente.
df = pd.read_csv(
    ARCHIVO,
    compression="gzip",
    na_values=["null"],
    low_memory=False
)

# 1. Comprobar los registros con completion_percentage = 0
sin_completar = df.loc[df["completion_percentage"].eq(0)]

print("Perfiles con porcentaje de completitud 0:",
      len(sin_completar))

# 2. Comprobar cuántos están vacíos en todas
# las columnas descriptivas
columnas_perfil = [
    c for c in df.columns
    if c not in [
        "user_id",
        "public",
        "completion_percentage"
    ]
]

vacios_perfil = df[columnas_perfil].isna().all(axis=1)

print("Perfiles vacíos en todas las variables descriptivas:",
      int(vacios_perfil.sum()))

# 3. Comprobar duplicados completos
print("Filas completamente duplicadas:",
      int(df.duplicated().sum()))

# 4. Revisar rangos y valores de las variables principales
for col in ["AGE", "gender", "public",
            "completion_percentage"]:
    print(f"\n--- {col} ---")
    print(df[col].describe())
    print("Valores más frecuentes:")
    print(df[col].value_counts(dropna=False).head(15))

    import numpy as np
import pandas as pd

age = df["AGE"]

# Comparación entre la distribución original y la que excluye ceros
print("Porcentaje de AGE = 0:")
print(f"{age.eq(0).mean() * 100:.2f}%")

print("\nDistribución original:")
print(age.describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]))

age_sin_ceros = age.mask(age.eq(0))

print("\nDistribución excluyendo AGE = 0:")
print(age_sin_ceros.describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
))

print("\nEdades mayores o iguales a 100:")
print(age[age >= 100].value_counts().sort_index())

print("\nEdades negativas:")
print(int(age.lt(0).sum()))