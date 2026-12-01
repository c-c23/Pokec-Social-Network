
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "profiles_features.csv.gz"
OUTPUT_PATH = ROOT / "reports" / "grupos_edad.csv"

df = pd.read_csv(
    INPUT_PATH,
    compression="gzip",
    usecols=["AGE", "AGE_clean"],
)

ages = df["AGE_clean"].dropna()

bins = [0, 12, 17, 24, 34, 44, 54, 64, 110, float("inf")]
labels = [
    "1-12",
    "13-17",
    "18-24",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-110",
    "111+",
]

groups = pd.cut(
    ages,
    bins=bins,
    labels=labels,
    include_lowest=True,
)

summary = (
    groups.value_counts(sort=False)
    .rename_axis("grupo_edad")
    .reset_index(name="cantidad")
)

summary["porcentaje_edades_conocidas"] = (
    summary["cantidad"] / len(ages) * 100
).round(2)

print("Distribución por grupos de edad:")
print(summary.to_string(index=False))

print("\nEdades menores de 13:", int((ages < 13).sum()))
print("Edades de 13 a 17:", int(ages.between(13, 17).sum()))
print("Edades de 111 o más:", int((ages >= 111).sum()))

summary.to_csv(OUTPUT_PATH, index=False)
print(f"\nInforme guardado en: {OUTPUT_PATH}")
