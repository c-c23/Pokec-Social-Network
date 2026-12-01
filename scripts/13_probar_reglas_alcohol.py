"""
Script para probar y auditar variantes de reglas de clasificación sobre relation_to_alcohol.
Compara la regla actual contra una propuesta mejorada y genera estadísticas detalladas.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"

df = pd.read_csv(
    DATA_PATH,
    usecols=["user_id", "relation_to_alcohol"],
    dtype="string",
    keep_default_na=True,
    na_values=["null"],
    low_memory=False
)

s_raw = df["relation_to_alcohol"]

# Normalización rigurosa
# 1. Tratar espacios (incluidos unicode como \u3000, \xa0)
s_clean = s_raw.str.replace(r"[\s\u3000\xa0]+", " ", regex=True).str.strip().str.lower()
s_clean = s_clean.replace("", pd.NA)

# Comprobar ausentes
es_ausente = s_raw.isna() | s_clean.isna()
print(f"Total ausentes/vacíos (desconocido): {es_ausente.sum():,}")

# Texto limpio para análisis
texto = s_clean.fillna("")

# -------------------------------------------------------------------------
# Diagnóstico de patrones semánticos clave en eslovaco
# -------------------------------------------------------------------------

# A. Indicadores de agua / bromas de "pitny rezim" (hidratación)
re_agua = re.compile(
    r"\b(vodu|voda|vody|kofolu|kofola|nealko|mineralku|mineralka|caj|kavu|dzus|h2o|pitny rezim|pitneho rezimu)\b",
    re.I
)

# B. Indicadores de consumo habitual / frecuente
# pravidelne, casto, kazdy den, denne, furt, stale, denodenne, dennodenne, nonstop, vkuse, alkoholik, pijan, notorik
re_habitual = re.compile(
    r"\b(pravidelne|casto|kazdy den|denne|furt|stale|dennodenne|denodenne|nonstop|non stop|vkuse|v kuse|alkoholik|notorik|pijan)\b",
    re.I
)

# C. Indicadores de consumo ocasional / circunstancial
# prilezitostne, prilezitosne, obcas, obcasne, sem tam, sem-tam, zriedka, zriedkakedy, malo, velmi malo,
# malokedy, sviatocne, vynimocne, na oslavach, ked je dovod, ked je prilezitost, s mierou, ako kedy, piji prilezitostne
re_ocasional = re.compile(
    r"\b(prilezitostne|prilezitosne|obcasne|obcas|sem tam|sem-tam|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|na oslavach|s mierou|len s mierou|ked je prilezitost|ked je dovod)\b",
    re.I
)

# D. Indicadores de frecuencia ambigua / no determinada
# ako kedy, podla nalady, niekedy, sem tam (si dam), pijem (solo), alkohol (solo)
re_frec_ambigua = re.compile(
    r"\b(ako kedy|podla nalady|niekedy|kedy ako|rozne)\b",
    re.I
)

# E. Indicadores de exconsumo (dejar de beber)
# uz nepijem, prestal som, prestala som, prestal som pit, prestala som pit, nepyjem uz
re_exconsumo = re.compile(
    r"\b(uz nepijem|prestal som|prestala som|uz nepiem|uz ne pijem)\b",
    re.I
)

# F. Indicadores de abstinencia total / no consume
# abstinent, abstinentka, nepijem, nepiem, ne pijem, nepiju, nikdy, ziadny, ziaden, ani kvapku, nechuti mi, neznasam, odporca, fuj
# OJO: se debe verificar si va acompañado de excepciones

# G. Conectores de excepción, contraste o continuación de consumo:
# ale, iba, len, no, len ked, iba ked, len na, iba na, ale ked, okrem, obcas, sem tam, prilezitostne, pijem, dam si, vypijem
re_excepcion = re.compile(
    r"\b(ale|iba|len|ked|lenze|avsak|okrem|az na|iba ked|len ked|ale ked|ked je)\b",
    re.I
)

# Veamos estadísticas de cruces
print("\n--- ANÁLISIS DE COMBINACIONES ---")
tiene_ex = texto.str.contains(re_exconsumo)
tiene_oc = texto.str.contains(re_ocasional)
tiene_hab = texto.str.contains(re_habitual)
tiene_agua = texto.str.contains(re_agua)
tiene_amb = texto.str.contains(re_frec_ambigua)
tiene_exc = texto.str.contains(re_excepcion)

# Abstinencia pura vs compuesta
tiene_abs_palabra = texto.str.contains(r"\b(abstinent|abstinentka|nepijem|nepiem|ne pijem|nepiju|nikdy|vobec nepijem|nepijem vobec|ani kvapku)\b", regex=True)
tiene_consumo_verbo = texto.str.contains(r"\b(pijem|piji|dam si|vypijem|chlastam|bumbam|opijem)\b", regex=True)

print(f"Tiene exconsumo: {tiene_ex.sum():,}")
print(f"Tiene exconsumo Y (ocasional o habitual o consumo): {(tiene_ex & (tiene_oc | tiene_hab | tiene_consumo_verbo)).sum():,}")
print(f"Tiene ocasional Y habitual: {(tiene_oc & tiene_hab).sum():,}")
print(f"Tiene abstinencia Y consumo/excepción: {(tiene_abs_palabra & (tiene_consumo_verbo | tiene_oc | tiene_hab | tiene_exc)).sum():,}")
print(f"Menciona agua / no alcohólico: {tiene_agua.sum():,}")
