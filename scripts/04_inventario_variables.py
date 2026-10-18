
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

print("=" * 60)
print("AUDITORÍA INICIAL DE PERFILES POKEC")
print("=" * 60)

print(f"\nDimensiones: {df.shape}")
print(f"Número de usuarios: {len(df):,}")
print(f"Número de columnas: {len(df.columns)}")

print("\nPrimeras cinco filas:")
print(df.head().to_string())

print("\nTipos de datos:")
print(df.dtypes.to_string())

print("\nUso de memoria:")
print(f"{df.memory_usage(deep=True).sum() / 1024**2:,.2f} MB")

print("\nIdentificadores duplicados:")
print(df["user_id"].duplicated().sum())

# Guardar inventario de columnas y tipos
inventario = pd.DataFrame({
    "columna": df.columns,
    "tipo_dato": [str(df[col].dtype) for col in df.columns],
    "valores_no_nulos": [df[col].notna().sum() for col in df.columns],
    "valores_nulos": [df[col].isna().sum() for col in df.columns],
    "porcentaje_nulos": [
        df[col].isna().mean() * 100 for col in df.columns
    ],
    "valores_unicos": [df[col].nunique(dropna=True) for col in df.columns],
})

salida = REPORTS / "inventario_perfiles.csv"
inventario.to_csv(salida, index=False, encoding="utf-8-sig")

print(f"\nInventario guardado en: {salida}")

