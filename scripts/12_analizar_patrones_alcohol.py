"""
Análisis detallado de patrones, contradicciones, ambigüedades y casos de borde
en relation_to_alcohol. Guarda el reporte completo en reports/auditoria_patrones_alcohol.txt en UTF-8.
"""
from pathlib import Path
import re
import sys
import pandas as pd
import numpy as np

# Configurar stdout para evitar errores de codificación en Windows
if sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"
REPORTS_DIR = ROOT / "reports"
OUTPUT_FILE = REPORTS_DIR / "auditoria_patrones_alcohol.txt"

df = pd.read_csv(
    DATA_PATH,
    usecols=["user_id", "relation_to_alcohol"],
    dtype="string",
    keep_default_na=True,
    na_values=["null"],
    low_memory=False
)

s_raw = df["relation_to_alcohol"]
s_norm = s_raw.str.strip().str.lower().fillna("")
ausente = s_raw.isna() | s_norm.eq("")

# 1. Reglas actuales
df["cat_actual"] = "otro_o_ambiguo"
df.loc[ausente, "cat_actual"] = "desconocido"
pendiente = ~ausente

mixto = (
    (
        s_norm.str.contains(r"\b(?:nepijem|nepijem alkohol|abstinent)\b", regex=True, na=False)
        & s_norm.str.contains(r"\bpijem\b", regex=True, na=False)
    )
    |
    (
        s_norm.str.contains(r"\b(?:prilezitostne|obcasne|obcas|sem tam)\b", regex=True, na=False)
        & s_norm.str.contains(r"\b(?:pravidelne|casto|kazdy den)\b", regex=True, na=False)
    )
)
df.loc[pendiente & mixto, "cat_actual"] = "ambiguo_mixto"
pendiente &= ~mixto

exconsumo = s_norm.str.contains(
    r"\buz nepijem\b|\bprestal som pit\b|\bprestala som pit\b|\buz nepijem alkohol\b",
    regex=True, na=False
)
df.loc[pendiente & exconsumo, "cat_actual"] = "exconsumo"
pendiente &= ~exconsumo

no_consume = s_norm.str.fullmatch(
    r"\s*(abstinent|abstinentka|nepijem|nikdy|nikdy nepijem|nepijem alkohol|ziadny|ziadny alkohol)\s*",
    na=False
)
df.loc[pendiente & no_consume, "cat_actual"] = "no_consume"
pendiente &= ~no_consume

ocasional = s_norm.str.contains(
    r"\bpijem prilezitostne\b|\bprilezitostne\b|\bobcasne\b|\bobcas\b|\bsem tam\b",
    regex=True, na=False
)
df.loc[pendiente & ocasional, "cat_actual"] = "ocasional"
pendiente &= ~ocasional

habitual = s_norm.str.contains(
    r"\bpijem pravidelne\b|\bpravidelne pijem\b|\bpijem casto\b|\bcasto pijem\b|\bkazdy den\b",
    regex=True, na=False
)
df.loc[pendiente & habitual, "cat_actual"] = "habitual"
pendiente &= ~habitual

consumo_sin_frecuencia = s_norm.str.fullmatch(
    r"\s*(pijem|alkohol|pijem alkohol)\s*",
    na=False
)
df.loc[pendiente & consumo_sin_frecuencia, "cat_actual"] = "frecuencia_ambigua"

with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
    def write_sec(title, content):
        out.write(f"\n{'='*70}\n{title}\n{'='*70}\n{content}\n")

    df_otro = df[df["cat_actual"] == "otro_o_ambiguo"]
    top_otro = df_otro["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'otro_o_ambiguo' ACTUAL", top_otro.to_string())

    df_mixto = df[df["cat_actual"] == "ambiguo_mixto"]
    top_mixto = df_mixto["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'ambiguo_mixto' ACTUAL", top_mixto.to_string())

    df_ex = df[df["cat_actual"] == "exconsumo"]
    top_ex = df_ex["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'exconsumo' ACTUAL", top_ex.to_string())

    df_no = df[df["cat_actual"] == "no_consume"]
    top_no = df_no["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'no_consume' ACTUAL", top_no.to_string())

    df_oc = df[df["cat_actual"] == "ocasional"]
    top_oc = df_oc["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'ocasional' ACTUAL", top_oc.to_string())

    df_hab = df[df["cat_actual"] == "habitual"]
    top_hab = df_hab["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'habitual' ACTUAL", top_hab.to_string())

    df_frec_amb = df[df["cat_actual"] == "frecuencia_ambigua"]
    top_frec_amb = df_frec_amb["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50)
    write_sec("TOP 50 EN 'frecuencia_ambigua' ACTUAL", top_frec_amb.to_string())

    # Expresiones compuestas de abandono + consumo
    ex_y_consumo = s_norm[
        s_norm.str.contains(r"\b(?:uz nepijem|prestal som|prestala som)\b", regex=True, na=False)
        & s_norm.str.contains(r"\b(?:ale|iba|len|obcas|prilezitostne|pijem|dam si|vypijem)\b", regex=True, na=False)
    ]
    write_sec(
        f"EXCONSUMO COMBINADO CON EXCEPCIÓN O CONSUMO ACTUAL ({len(ex_y_consumo):,} perfiles)",
        ex_y_consumo.value_counts().head(40).to_string()
    )

    # Expresiones de no consumo combinadas con excepciones
    nepijem_pero = s_norm[
        s_norm.str.contains(r"\b(?:nepijem|abstinent)\b", regex=True, na=False)
        & s_norm.str.contains(r"\b(?:ale|ked|iba|len|mozno|obcas|vynimocne|sviatocne)\b", regex=True, na=False)
    ]
    write_sec(
        f"ABSTINENCIA COMBINADA CON EXCEPCIÓN O CONSUMO ('ale', 'ked', 'iba', 'len') ({len(nepijem_pero):,} perfiles)",
        nepijem_pero.value_counts().head(40).to_string()
    )

    # Ocasional + habitual
    ocasional_y_habitual = s_norm[
        s_norm.str.contains(r"\b(?:prilezitostne|obcasne|obcas|sem tam)\b", regex=True, na=False)
        & s_norm.str.contains(r"\b(?:pravidelne|casto|kazdy den|furt|stale)\b", regex=True, na=False)
    ]
    write_sec(
        f"OCASIONAL Y HABITUAL SIMULTÁNEOS ({len(ocasional_y_habitual):,} perfiles)",
        ocasional_y_habitual.value_counts().head(40).to_string()
    )

    # Muestras reproducibles por categoría (seed 42)
    out.write(f"\n{'='*70}\nMUESTRAS REPRODUCIBLES POR CATEGORÍA ACTUAL (seed 42)\n{'='*70}\n")
    for cat in df["cat_actual"].unique():
        sub = df[df["cat_actual"] == cat]
        muestra = sub.sample(n=min(15, len(sub)), random_state=42)
        out.write(f"\n--- Categoría: {cat} (Total: {len(sub):,}) ---\n")
        for idx, row in muestra.iterrows():
            txt = row["relation_to_alcohol"]
            if pd.isna(txt):
                txt_disp = "<VALOR AUSENTE>"
            else:
                txt_disp = txt[:80] + "..." if len(txt) > 80 else txt
            out.write(f"  [id: {row['user_id']}] {repr(txt_disp)}\n")

print(f"Reporte generado exitosamente en: {OUTPUT_FILE}")
