"""
Script para comparar las reglas actuales contra las reglas mejoradas (propuesta).
Calcula la matriz de transición y muestra casos reclasificados.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"

print("Cargando datos...")
df = pd.read_csv(
    DATA_PATH,
    usecols=["user_id", "relation_to_alcohol"],
    dtype="string",
    keep_default_na=True,
    na_values=["null"],
    low_memory=False
)

s_raw = df["relation_to_alcohol"]
total_perfiles = len(df)

# =========================================================================
# 1. NORMALIZACIÓN MEJORADA
# =========================================================================
# - Colapsar múltiples espacios y espacios unicode (\u3000, \xa0)
# - Eliminar espacios extremos (.strip())
# - Convertir a minúsculas (.lower())
# - Cadenas vacías -> pd.NA
s_clean = s_raw.str.replace(r"[\s\u3000\xa0]+", " ", regex=True).str.strip().str.lower()
s_clean = s_clean.replace("", pd.NA)

# Texto de trabajo
texto = s_clean.fillna("")
ausente = s_raw.isna() | s_clean.isna()

# =========================================================================
# 2. REGLAS ACTUALES (BASELINE)
# =========================================================================
cat_actual = pd.Series("otro_o_ambiguo", index=df.index, dtype="string")
cat_actual.loc[ausente] = "desconocido"
pend_act = ~ausente

act_mixto = (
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
cat_actual.loc[pend_act & act_mixto] = "ambiguo_mixto"
pend_act &= ~act_mixto

act_ex = texto.str.contains(
    r"\buz nepijem\b|\bprestal som pit\b|\bprestala som pit\b|\buz nepijem alkohol\b",
    regex=True, na=False
)
cat_actual.loc[pend_act & act_ex] = "exconsumo"
pend_act &= ~act_ex

act_no = texto.str.fullmatch(
    r"\s*(abstinent|abstinentka|nepijem|nikdy|nikdy nepijem|nepijem alkohol|ziadny|ziadny alkohol)\s*",
    na=False
)
cat_actual.loc[pend_act & act_no] = "no_consume"
pend_act &= ~act_no

act_oc = texto.str.contains(
    r"\bpijem prilezitostne\b|\bprilezitostne\b|\bobcasne\b|\bobcas\b|\bsem tam\b",
    regex=True, na=False
)
cat_actual.loc[pend_act & act_oc] = "ocasional"
pend_act &= ~act_oc

act_hab = texto.str.contains(
    r"\bpijem pravidelne\b|\bpravidelne pijem\b|\bpijem casto\b|\bcasto pijem\b|\bkazdy den\b",
    regex=True, na=False
)
cat_actual.loc[pend_act & act_hab] = "habitual"
pend_act &= ~act_hab

act_frec = texto.str.fullmatch(r"\s*(pijem|alkohol|pijem alkohol)\s*", na=False)
cat_actual.loc[pend_act & act_frec] = "frecuencia_ambigua"

df["cat_actual"] = cat_actual

# =========================================================================
# 3. REGLAS MEJORADAS (PROPUESTA AUDITADA)
# =========================================================================
cat_mejorada = pd.Series("otro_o_ambiguo", index=df.index, dtype="string")
cat_mejorada.loc[ausente] = "desconocido"
pend = ~ausente

# Componentes léxicos robustos (con límites de palabra \b y variantes ortográficas):

# Consumo habitual o intensivo:
# pravidelne, casto, kazdy den, denne, furt, stale, dennodenne, denodenne, nonstop, vkuse, alkoholik, pijan, notorik
pat_habitual = (
    r"\b(?:pijem pravidelne|pravidelne pijem|pijem casto|casto pijem|kazdy den|denne|"
    r"dennodenne|denodenne|furt|stale|nonstop|non stop|vkuse|v kuse|alkoholik|notorik|pijan)\b"
)

# Consumo ocasional:
# prilezitostne, prilezitosne, obcas, obcasne, sem tam, sem-tam, zriedka, zriedkakedy,
# malokedy, sviatocne, vynimocne, na oslavach, s mierou, len s mierou, piji prilezitostne
pat_ocasional = (
    r"\b(?:pijem prilezitostne|pijem prilezitosne|piji prilezitostne|prilezitostne|prilezitosne|"
    r"obcasne|obcas|sem tam|sem-tam|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
    r"iba na oslavach|len na oslavach|na oslavach|s mierou|len s mierou)\b"
)

# Exconsumo:
# uz nepijem, prestal som pit, prestala som pit, prestal som, prestala som, uz nepiem, uz ne pijem
pat_exconsumo = (
    r"\b(?:uz nepijem|prestal som pit|prestala som pit|prestal som|prestala som|"
    r"uz nepiem|uz ne pijem|uz nepiju)\b"
)

# Expresiones de abstinencia / negación:
# abstinent, abstinentka, nepijem, nepiem, ne pijem, nepiju, nikdy, nikdy nepijem, vobec nepijem, nepijem vobec,
# ziadny, ziaden, ani kvapku, nechuti mi, neznasam alkohol, odporca alkoholu
pat_abstinencia_palabras = (
    r"\b(?:abstinent|abstinentka|nepijem|nepiem|ne pijem|nepiju|nikdy|ziadny|ziaden|"
    r"ani kvapku|vobec nepijem|nepijem vobec|odporca alkoholu|neznasam alkohol|nechuti mi alkohol)\b"
)

# Indicadores de bebidas no alcohólicas (humor de hidratación / bromas sobre 'pitny rezim')
pat_no_alcohol_humor = (
    r"\b(?:vodu|voda|vody|cistu vodu|mineralku|mineralka|nealko|kofolu|kofola|kavu|dzusik|dzus|caj|h2o|pitny rezim)\b"
)

# Indicadores de consumo afirmativo genérico o verbos de consumo:
# pijem, piji, dam si, vypijem, chlastam, bumbam
pat_consumo_afirmativo = r"\b(?:pijem|piji|dam si|vypijem|chlastam|bumbam)\b"

# Expresiones de frecuencia indeterminada / condicional:
# ako kedy, podla nalady, podla chuti, niekedy, kedy ako
pat_frec_ambigua = r"\b(?:ako kedy|podla nalady|podla chuti|niekedy|kedy ako|rozne)\b"

# --- PASO 1: AMBIGUO MIXTO ---
# Casos con contradicción explícita o expresiones incompatibles:
# A) Abstinencia combinada con consumo afirmativo, ocasional o habitual:
#    (ej. "abstinent, pijem prilezitostne", "nepijem, ale dam si", "abstinent, ale sem tam")
# B) Consumo ocasional combinado con habitual:
#    (ej. "prilezitostne, pravidelne", "prilezitostne, cize kazdy den", "prilezitostne, furt")
# C) Exconsumo combinado con consumo actual:
#    (ej. "uz nepijem, iba prilezitostne", "uz nepijem, pijem prilezitostne", "uz nepijem pravidelne")
# D) Afirmación de consumo habitual que en realidad aclara ser agua o no alcohólico:
#    (ej. "pijem pravidelne vodu", "pijem pravidelne, kofolu") -> respuesta irónica/mixta
has_abs = texto.str.contains(pat_abstinencia_palabras, regex=True, na=False)
has_hab = texto.str.contains(pat_habitual, regex=True, na=False)
has_oc = texto.str.contains(pat_ocasional, regex=True, na=False)
has_ex = texto.str.contains(pat_exconsumo, regex=True, na=False)
has_consumo = texto.str.contains(pat_consumo_afirmativo, regex=True, na=False)
has_noalko_joke = texto.str.contains(pat_no_alcohol_humor, regex=True, na=False)

cond_mixto_abs_consumo = has_abs & (has_consumo | has_oc | has_hab)
cond_mixto_oc_hab = has_oc & has_hab
cond_mixto_ex_consumo = has_ex & (has_consumo | has_oc | has_hab)
cond_mixto_humor = (has_hab | has_oc) & has_noalko_joke

es_mixto = cond_mixto_abs_consumo | cond_mixto_oc_hab | cond_mixto_ex_consumo | cond_mixto_humor
cat_mejorada.loc[pend & es_mixto] = "ambiguo_mixto"
pend &= ~es_mixto

# --- PASO 2: EXCONSUMO ---
# Usuarios que indican haber dejado de consumir alcohol (sin indicar consumo actual remanente)
cat_mejorada.loc[pend & has_ex] = "exconsumo"
pend &= ~has_ex

# --- PASO 3: NO CONSUME ---
# Respuestas que indican abstinencia clara sin contradicciones:
# - Coincidencias exactas (limpiando puntuación y emoticones) o frases directas de abstinencia:
# ej. "abstinent", "nepijem", "nikdy", "nie", "vobec", "fuj", "nemusim", "ani kvapku", "ja nepijem",
# "abstinent :)", "nepijem :d", "nepiem", "ne pijem", "nepiju", "ziadny", "ziaden"
# También regex que capture si la frase es puramente de negación (sin excepciones como 'ale', 'ked')
pat_no_consume_limpio = (
    r"^\s*(?:ja\s+)?(?:abstinent|abstinentka|nepijem|nepiem|ne\s+pijem|nepiju|nikdy|"
    r"nikdy\s+nepijem|nepijem\s+alkohol|vobec\s+nepijem|nepijem\s+vobec|vobec|"
    r"ziadny|ziaden|ziadny\s+alkohol|ziaden\s+alkohol|ani\s+kvapku|nie|ne|fuj|"
    r"nemusim|nemusim\s+alkohol|nechuti|nechuti\s+mi|neznasam|neznasam\s+alkohol|"
    r"odporca|odporca\s+alkoholu)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$"
)

es_no_consume = texto.str.match(pat_no_consume_limpio, na=False)
cat_mejorada.loc[pend & es_no_consume] = "no_consume"
pend &= ~es_no_consume

# --- PASO 4: OCASIONAL ---
# Respuestas con términos de consumo ocasional (sin contradicciones con habitual ni abstinencia)
cat_mejorada.loc[pend & has_oc] = "ocasional"
pend &= ~has_oc

# --- PASO 5: HABITUAL ---
# Respuestas con términos de consumo habitual (sin bromas de agua ni contradicción con ocasional)
cat_mejorada.loc[pend & has_hab] = "habitual"
pend &= ~has_hab

# --- PASO 6: FRECUENCIA AMBIGUA ---
# Respuestas que admiten consumo o relación con alcohol pero con frecuencia indefinida o variable:
# "ako kedy", "niekedy", "podla nalady", "pijem" (solo), "alkohol" (solo), "pijem alkohol"
es_frec_ambigua = (
    texto.str.contains(pat_frec_ambigua, regex=True, na=False)
    | texto.str.match(r"^\s*(?:pijem|piji|alkohol|pijem alkohol|dam si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$", na=False)
)
cat_mejorada.loc[pend & es_frec_ambigua] = "frecuencia_ambigua"
pend &= ~es_frec_ambigua

# El resto queda como otro_o_ambiguo (respuestas presentes no clasificables)
# y desconocido para ausentes.
df["cat_mejorada"] = cat_mejorada

print("\n" + "=" * 60)
print("COMPARACIÓN DE DISTRIBUCIONES (ACTUAL vs MEJORADA)")
print("=" * 60)

resumen = pd.DataFrame({
    "actual_cant": df["cat_actual"].value_counts(),
    "actual_pct": (df["cat_actual"].value_counts() / total_perfiles * 100).round(3),
    "mejorada_cant": df["cat_mejorada"].value_counts(),
    "mejorada_pct": (df["cat_mejorada"].value_counts() / total_perfiles * 100).round(3),
})
resumen["diferencia_cant"] = resumen["mejorada_cant"] - resumen["actual_cant"]
print(resumen.sort_values("mejorada_cant", ascending=False).to_string())

print("\n" + "=" * 60)
print("MATRIZ DE TRANSICIÓN (ACTUAL -> MEJORADA)")
print("=" * 60)
matriz = pd.crosstab(df["cat_actual"], df["cat_mejorada"], margins=True)
print(matriz.to_string())
