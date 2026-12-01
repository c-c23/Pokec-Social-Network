
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "profiles_features.csv.gz"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Leer únicamente las columnas necesarias.
df = pd.read_csv(
    INPUT_PATH,
    compression="gzip",
    usecols=["AGE", "AGE_clean"],
)

ages = df["AGE_clean"].dropna()

print("=" * 60)
print("DISTRIBUCIÓN DE EDADES")
print("=" * 60)

print(f"Perfiles totales: {len(df):,}")
print(f"Edades disponibles: {len(ages):,}")
print(f"Edades no informadas (AGE = 0): {(df['AGE'] == 0).sum():,}")
print(f"Edades ausentes originales: {df['AGE'].isna().sum():,}")

print("\nEstadísticas descriptivas:")
print(ages.describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]))

print("\nEdades más frecuentes:")
print(ages.value_counts().sort_values(ascending=False).head(20))

print("\nEdades superiores a 110:")
extreme = ages[ages > 110]
print(f"Cantidad: {len(extreme):,}")
print(extreme.value_counts().sort_index().to_string())

# Guardar distribución por edad exacta.
distribution = (
    ages.value_counts()
    .sort_index()
    .rename_axis("edad")
    .reset_index(name="cantidad")
)
distribution.to_csv(
    REPORTS_DIR / "distribucion_edad.csv",
    index=False,
)

# Histograma general: se limita el eje a 100 para facilitar la lectura.
plt.figure(figsize=(11, 6))
plt.hist(ages[ages <= 100], bins=range(0, 102), edgecolor="black")
plt.xlabel("Edad")
plt.ylabel("Número de perfiles")
plt.title("Distribución de edades registradas (AGE_clean <= 100)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "distribucion_edad.png", dpi=150)
plt.close()

# Histograma ampliado para revisar edades mayores de 100.
plt.figure(figsize=(11, 6))
plt.hist(ages, bins=50, edgecolor="black")
plt.xlabel("Edad")
plt.ylabel("Número de perfiles")
plt.title("Distribución completa de edades registradas")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "distribucion_edad_completa.png", dpi=150)
plt.close()

print("\nArchivos generados:")
print(REPORTS_DIR / "distribucion_edad.csv")
print(REPORTS_DIR / "distribucion_edad.png")
print(REPORTS_DIR / "distribucion_edad_completa.png")
