"""
Auditoría y análisis detallado de la variable relation_to_alcohol en Pokec.
Fase 1 y Fase 2: Comprobaciones de calidad, consistencia y análisis de expresiones.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

print("Cargando relation_to_alcohol...")
df = pd.read_csv(
    DATA_PATH,
    usecols=["user_id", "relation_to_alcohol"],
    dtype="string",
    keep_default_na=True,
    na_values=["null"],
    low_memory=False
)

total_perfiles = len(df)
s_raw = df["relation_to_alcohol"]

# 4.1. Integridad de los registros
ausentes_originales = s_raw.isna().sum()
s_stripped = s_raw.str.strip()
cadenas_espacios = (~s_raw.isna() & s_stripped.eq("")).sum()
valores_no_ausentes = (~s_raw.isna() & ~s_stripped.eq("")).sum()

distintos_originales = s_raw.nunique(dropna=True)
s_norm = s_stripped.str.lower()
distintos_normalizados = s_norm.nunique(dropna=True)

print("=" * 60)
print("AUDITORÍA DE INTEGRIDAD")
print("=" * 60)
print(f"Número total de perfiles: {total_perfiles:,}")
print(f"Valores ausentes originales: {ausentes_originales:,}")
print(f"Cadenas vacías o solo espacios: {cadenas_espacios:,}")
print(f"Valores válidos no ausentes normalizados: {valores_no_ausentes:,}")
print(f"Suma ausentes + espacios: {ausentes_originales + cadenas_espacios:,}")
print(f"Distintos antes de normalizar: {distintos_originales:,}")
print(f"Distintos después de normalizar: {distintos_normalizados:,}")

# Detalle de las 56 cadenas vacías o de espacios
df_espacios = df[~s_raw.isna() & s_stripped.eq("")]
print("\nDetalle de valores de solo espacios (diferencia de 56):")
for val, cnt in df_espacios["relation_to_alcohol"].value_counts().items():
    print(f"  Longitud {len(val)}, repr: {repr(val)} -> {cnt} perfiles")

# Guardar top 100 respuestas normalizadas más frecuentes
top100_norm = s_norm.value_counts(dropna=True).head(100).reset_index()
top100_norm.columns = ["respuesta_normalizada", "frecuencia"]
top100_norm["porcentaje_perfiles"] = (top100_norm["frecuencia"] / total_perfiles * 100).round(4)
top100_norm["porcentaje_validos"] = (top100_norm["frecuencia"] / valores_no_ausentes * 100).round(4)
top100_norm.to_csv(REPORTS_DIR / "alcohol_top100_normalizado.csv", index=False)

print("\n--- TOP 35 RESPUESTAS NORMALIZADAS ---")
print(top100_norm.head(35).to_string())

# Ejecutar las reglas actuales para reproducir las categorías existentes
texto = s_norm.fillna("")
ausente = s_raw.isna() | texto.eq("")

df["cat_actual"] = "otro_o_ambiguo"
df.loc[ausente, "cat_actual"] = "desconocido"
pendiente = ~ausente

mixto = (
    (
        texto.str.contains(r"\b(nepijem|nepijem alkohol|abstinent)\b", regex=True, na=False)
        & texto.str.contains(r"\bpijem\b", regex=True, na=False)
    )
    |
    (
        texto.str.contains(r"\b(prilezitostne|obcasne|obcas|sem tam)\b", regex=True, na=False)
        & texto.str.contains(r"\b(pravidelne|casto|kazdy den)\b", regex=True, na=False)
    )
)
df.loc[pendiente & mixto, "cat_actual"] = "ambiguo_mixto"
pendiente &= ~mixto

exconsumo = texto.str.contains(
    r"\buz nepijem\b|\bprestal som pit\b|\bprestala som pit\b|\buz nepijem alkohol\b",
    regex=True, na=False
)
df.loc[pendiente & exconsumo, "cat_actual"] = "exconsumo"
pendiente &= ~exconsumo

no_consume = texto.str.fullmatch(
    r"\s*(abstinent|abstinentka|nepijem|nikdy|nikdy nepijem|nepijem alkohol|ziadny|ziadny alkohol)\s*",
    na=False
)
df.loc[pendiente & no_consume, "cat_actual"] = "no_consume"
pendiente &= ~no_consume

ocasional = texto.str.contains(
    r"\bpijem prilezitostne\b|\bprilezitostne\b|\bobcasne\b|\bobcas\b|\bsem tam\b",
    regex=True, na=False
)
df.loc[pendiente & ocasional, "cat_actual"] = "ocasional"
pendiente &= ~ocasional

habitual = texto.str.contains(
    r"\bpijem pravidelne\b|\bpravidelne pijem\b|\bpijem casto\b|\bcasto pijem\b|\bkazdy den\b",
    regex=True, na=False
)
df.loc[pendiente & habitual, "cat_actual"] = "habitual"
pendiente &= ~habitual

consumo_sin_frecuencia = texto.str.fullmatch(
    r"\s*(pijem|alkohol|pijem alkohol)\s*",
    na=False
)
df.loc[pendiente & consumo_sin_frecuencia, "cat_actual"] = "frecuencia_ambigua"

print("\n--- DISTRIBUCIÓN REGLAS ACTUALES ---")
conteo_actual = df["cat_actual"].value_counts(dropna=False)
pct_actual = (conteo_actual / total_perfiles * 100).round(3)
resumen_actual = pd.DataFrame({"cantidad": conteo_actual, "porcentaje": pct_actual})
print(resumen_actual)

print("\nValores nulos en cat_actual:", df["cat_actual"].isna().sum())
print("Suma total de categorías:", conteo_actual.sum())
assert conteo_actual.sum() == total_perfiles
