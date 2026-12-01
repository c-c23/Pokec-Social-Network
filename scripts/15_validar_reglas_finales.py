"""
Validación completa y exhaustiva de las reglas refinadas de clasificación de alcohol.
Genera todas las tablas requeridas por las Fases 2 y 3.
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

# -------------------------------------------------------------------------
# FASE 2.1: INTEGRIDAD DE REGISTROS
# -------------------------------------------------------------------------
ausentes_originales = int(s_raw.isna().sum())
s_stripped = s_raw.str.strip()
cadenas_espacios = int((~s_raw.isna() & s_stripped.eq("")).sum())
valores_validos = int((~s_raw.isna() & ~s_stripped.eq("")).sum())
distintos_originales = int(s_raw.nunique(dropna=True))

# Normalización
s_clean = s_raw.str.replace(r"[\s\u3000\xa0]+", " ", regex=True).str.strip().str.lower()
s_clean = s_clean.replace("", pd.NA)
distintos_normalizados = int(s_clean.nunique(dropna=True))

print("=" * 60)
print("1. INTEGRIDAD DE REGISTROS")
print("=" * 60)
print(f"Total perfiles: {total_perfiles:,}")
print(f"Ausentes originales: {ausentes_originales:,}")
print(f"Cadenas vacías o solo espacios: {cadenas_espacios:,}")
print(f"Total ausentes/vacíos (desconocido): {ausentes_originales + cadenas_espacios:,}")
print(f"Valores válidos no ausentes: {valores_validos:,}")
print(f"Distintos antes de normalizar: {distintos_originales:,}")
print(f"Distintos después de normalizar: {distintos_normalizados:,}")

# Guardar desglose de las 56 cadenas vacías/espacios
df_espacios = df[~s_raw.isna() & s_stripped.eq("")]
espacios_detalle = df_espacios["relation_to_alcohol"].value_counts().reset_index()
espacios_detalle.columns = ["representacion", "cantidad"]
espacios_detalle["longitud"] = espacios_detalle["representacion"].str.len()
espacios_detalle["repr_python"] = espacios_detalle["representacion"].apply(repr)
espacios_detalle.to_csv(REPORTS_DIR / "detalle_56_espacios.csv", index=False)

# -------------------------------------------------------------------------
# FASE 2.3: INSPECCIÓN DE EXPRESIONES (TOP 50)
# -------------------------------------------------------------------------
top50_norm = s_clean.value_counts(dropna=True).head(50).reset_index()
top50_norm.columns = ["respuesta_normalizada", "cantidad"]
top50_norm["porcentaje_perfiles"] = (top50_norm["cantidad"] / total_perfiles * 100).round(4)
top50_norm["porcentaje_validos"] = (top50_norm["cantidad"] / valores_validos * 100).round(4)
top50_norm.to_csv(REPORTS_DIR / "tabla_top50_normalizadas.csv", index=False)

# -------------------------------------------------------------------------
# FASE 3: REGLAS DE CLASIFICACIÓN
# -------------------------------------------------------------------------
texto = s_clean.fillna("")
ausente = s_raw.isna() | s_clean.isna()

# Patrones léxicos compilados con boundaries
pat_habitual = (
    r"\b(?:pijem\s+pravidelne|pravidelne\s+pijem|pijem\s+casto|casto\s+pijem|kazdy\s+den|denne|"
    r"dennodenne|denodenne|furt|stale|nonstop|non\s+stop|vkuse|v\s+kuse|alkoholik|notorik|pijan)\b"
    r"|(?<!nie\s)\bcasto\b"
)

pat_ocasional = (
    r"\b(?:pijem\s+prilezitostne|pijem\s+prilezitosne|piji\s+prilezitostne|prilezitostne|prilezitosne|"
    r"obcasne|obcas|sem\s+tam|sem-tam|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
    r"iba\s+na\s+oslavach|len\s+na\s+oslavach|na\s+oslavach|s\s+mierou|len\s+s\s+mierou)\b"
)

pat_exconsumo = (
    r"\b(?:uz\s+nepijem|prestal\s+som\s+pit|prestala\s+som\s+pit|prestal\s+som|prestala\s+som|"
    r"uz\s+nepiem|uz\s+ne\s+pijem|uz\s+nepiju)\b"
)

pat_abstinencia_palabras = (
    r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiem|ne\s+pijem|nepiju|nikdy|"
    r"ziadny|ziaden|ani\s+kvapku|vobec\s+nepijem|nepijem\s+vobec|odporca\s+alkoholu|"
    r"neznasam\s+alkohol|nechuti\s+mi\s+alkohol)\b"
)

pat_no_alcohol_humor = (
    r"\b(?:vodu|voda|vody|cistu\s+vodu|mineralku|mineralka|nealko|kofolu|kofola|kavu|dzusik|dzus|caj|h2o|pitny\s+rezim)\b"
)

pat_consumo_afirmativo = r"\b(?:pijem|piji|dam\s+si|vypijem|chlastam|bumbam)\b"

pat_frec_ambigua = r"\b(?:ako\s+kedy|podla\s+nalady|podla\s+chuti|niekedy|kedy\s+ako|rozne)\b"

# Excepciones o justificaciones que contradicen abstinencia o modifican exconsumo:
# "ale ked", "iba ked", "len ked", "vzdy ma", "prilezitost sa vzdy", etc.
pat_ironia_prilezitost = r"\bprilezitost\s+(?:sa\s+)?(?:vzdy|stale|kazdy\s+den)\b"

has_abs = texto.str.contains(pat_abstinencia_palabras, regex=True, na=False)
has_hab = texto.str.contains(pat_habitual, regex=True, na=False)
has_oc = texto.str.contains(pat_ocasional, regex=True, na=False)
has_ex = texto.str.contains(pat_exconsumo, regex=True, na=False)
has_consumo = texto.str.contains(pat_consumo_afirmativo, regex=True, na=False)
has_noalko_joke = texto.str.contains(pat_no_alcohol_humor, regex=True, na=False)
has_ironia = texto.str.contains(pat_ironia_prilezitost, regex=True, na=False)

# Inicialización
cat = pd.Series("otro_o_ambiguo", index=df.index, dtype="string")
cat.loc[ausente] = "desconocido"
pend = ~ausente

# 1. AMBIGUO MIXTO
# Combinaciones contradictorias:
# - Abstinencia + consumo o frecuencia
# - Ocasional + habitual
# - Exconsumo + consumo actual remanente
# - Afirmación de consumo habitual/ocasional pero aclarando agua/no-alcohólico
# - Ironía de ocasión ("pijem prilezitostne, a prilezitost je kazdy den")
cond_mixto_abs_consumo = has_abs & (has_consumo | has_oc | has_hab)
cond_mixto_oc_hab = has_oc & has_hab
cond_mixto_ex_consumo = has_ex & (has_consumo | has_oc | has_hab)
cond_mixto_humor = (has_hab | has_oc) & has_noalko_joke
cond_mixto_ironia = has_oc & has_ironia

es_mixto = (
    cond_mixto_abs_consumo
    | cond_mixto_oc_hab
    | cond_mixto_ex_consumo
    | cond_mixto_humor
    | cond_mixto_ironia
)
cat.loc[pend & es_mixto] = "ambiguo_mixto"
pend &= ~es_mixto

# 2. EXCONSUMO
# Quienes dejaron de consumir sin consumo actual
cat.loc[pend & has_ex] = "exconsumo"
pend &= ~has_ex

# 3. NO CONSUME
# Respuestas que indican abstinencia clara
# Acepta términos directos de abstinencia, sin excepciones, permitiendo emoticones o puntuación final:
pat_no_consume_exacto = (
    r"^\s*(?:ja\s+)?(?:abstinent|abstinentka|nepijem|nepiem|ne\s+pijem|nepiju|nikdy|"
    r"nikdy\s+nepijem|nepijem\s+alkohol|vobec\s+nepijem|nepijem\s+vobec|vobec|"
    r"ziadny|ziaden|ziadny\s+alkohol|ziaden\s+alkohol|ani\s+kvapku|nie|ne|fuj|"
    r"nemusim|nemusim\s+alkohol|nechuti|nechuti\s+mi|neznasam|neznasam\s+alkohol|"
    r"odporca|odporca\s+alkoholu)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$"
)
es_no_consume = texto.str.match(pat_no_consume_exacto, na=False)
cat.loc[pend & es_no_consume] = "no_consume"
pend &= ~es_no_consume

# 4. OCASIONAL
cat.loc[pend & has_oc] = "ocasional"
pend &= ~has_oc

# 5. HABITUAL
cat.loc[pend & has_hab] = "habitual"
pend &= ~has_hab

# 6. FRECUENCIA AMBIGUA
# Expresiones de frecuencia indeterminada ("ako kedy", "niekedy", "podla nalady")
# o respuestas de consumo simple ("pijem", "pijem alkohol", "dam si")
es_frec_ambigua = (
    texto.str.contains(pat_frec_ambigua, regex=True, na=False)
    | texto.str.match(
        r"^\s*(?:pijem|piji|alkohol|pijem\s+alkohol|dam\s+si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$",
        na=False
    )
)
cat.loc[pend & es_frec_ambigua] = "frecuencia_ambigua"
pend &= ~es_frec_ambigua

# El resto permanece como 'otro_o_ambiguo'
df["alcohol_category"] = cat

# -------------------------------------------------------------------------
# VALIDACIONES FINALES
# -------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DISTRIBUCIÓN FINAL DE ALCOHOL_CATEGORY")
print("=" * 60)
tabla_alcohol = (
    df["alcohol_category"]
    .value_counts(dropna=False)
    .rename_axis("categoria")
    .reset_index(name="cantidad")
)
tabla_alcohol["porcentaje"] = (tabla_alcohol["cantidad"] / total_perfiles * 100).round(3)
print(tabla_alcohol.to_string())

print("\nComprobaciones de consistencia:")
print("Valores nulos en alcohol_category:", df["alcohol_category"].isna().sum())
print("Total de registros clasificados:", tabla_alcohol["cantidad"].sum())
assert tabla_alcohol["cantidad"].sum() == total_perfiles
assert df["alcohol_category"].isna().sum() == 0
assert len(tabla_alcohol) == 8

tabla_alcohol.to_csv(REPORTS_DIR / "tabla_frecuencias_alcohol_final.csv", index=False)

# Guardar tablas de inspección solicitadas por Fase 2.3
# 1. Respuestas en otro_o_ambiguo
df_otro = df[df["alcohol_category"] == "otro_o_ambiguo"]
top_otro = df_otro["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50).reset_index()
top_otro.columns = ["respuesta", "cantidad"]
top_otro.to_csv(REPORTS_DIR / "inspeccion_otro_o_ambiguo.csv", index=False)

# 2. Respuestas en ambiguo_mixto
df_mixto = df[df["alcohol_category"] == "ambiguo_mixto"]
top_mixto = df_mixto["relation_to_alcohol"].str.strip().str.lower().value_counts().head(50).reset_index()
top_mixto.columns = ["respuesta", "cantidad"]
top_mixto.to_csv(REPORTS_DIR / "inspeccion_ambiguo_mixto.csv", index=False)

# 3. Abstinencia + consumo
df_abs_cons = df[cond_mixto_abs_consumo]
top_abs_cons = df_abs_cons["relation_to_alcohol"].str.strip().str.lower().value_counts().head(30).reset_index()
top_abs_cons.columns = ["respuesta", "cantidad"]
top_abs_cons.to_csv(REPORTS_DIR / "inspeccion_abstinencia_y_consumo.csv", index=False)

# 4. Ocasional + habitual
df_oc_hab = df[cond_mixto_oc_hab]
top_oc_hab = df_oc_hab["relation_to_alcohol"].str.strip().str.lower().value_counts().head(30).reset_index()
top_oc_hab.columns = ["respuesta", "cantidad"]
top_oc_hab.to_csv(REPORTS_DIR / "inspeccion_ocasional_y_habitual.csv", index=False)

# 5. Exconsumo + consumo actual
df_ex_cons = df[cond_mixto_ex_consumo]
top_ex_cons = df_ex_cons["relation_to_alcohol"].str.strip().str.lower().value_counts().head(30).reset_index()
top_ex_cons.columns = ["respuesta", "cantidad"]
top_ex_cons.to_csv(REPORTS_DIR / "inspeccion_exconsumo_y_consumo.csv", index=False)

# 6. Muestra reproducible (seed 42)
muestras = []
for c in [
    "desconocido", "ocasional", "no_consume", "otro_o_ambiguo",
    "exconsumo", "habitual", "ambiguo_mixto", "frecuencia_ambigua"
]:
    sub = df[df["alcohol_category"] == c]
    m = sub.sample(n=min(10, len(sub)), random_state=42)[["user_id", "relation_to_alcohol"]].copy()
    m["categoria"] = c
    m["texto_abreviado"] = m["relation_to_alcohol"].apply(
        lambda x: "<VALOR AUSENTE>" if pd.isna(x) else (x[:60] + "..." if len(x) > 60 else x)
    )
    muestras.append(m)

df_muestras = pd.concat(muestras, ignore_index=True)
df_muestras.to_csv(REPORTS_DIR / "muestras_reproducibles_categorias.csv", index=False)
print("Todas las tablas e inspecciones guardadas en reports/ exitosamente.")
