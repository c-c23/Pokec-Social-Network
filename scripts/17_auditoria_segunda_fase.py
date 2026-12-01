"""
Script de auditoría avanzada y prueba de reglas refinadas para relation_to_alcohol.
Atiende puntualmente los 7 requerimientos de la segunda fase de auditoría.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"
REPORTS_DIR = ROOT / "reports"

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
# NORMALIZACIÓN
# -------------------------------------------------------------------------
# 1. Normalización cuidadosa de espacios y minúsculas sin alterar el significado
s_norm = (
    s_raw.astype("string")
    .str.replace(r"[\s\u3000\xa0]+", " ", regex=True)
    .str.strip()
    .str.lower()
    .replace("", pd.NA)
)

# 2. Estandarización de variantes ortográficas directas
s_norm = (
    s_norm
    .str.replace(r"\bne\s+pijem\b", "nepijem", regex=True)
    .str.replace(r"\buz\s+ne\s+pijem\b", "uz nepijem", regex=True)
    .str.replace(r"\bnepiem\b", "nepijem", regex=True)
    .str.replace(r"\bprilezitosne\b", "prilezitostne", regex=True)
    .str.replace(r"\bpiji\s+prilezitostne\b", "pijem prilezitostne", regex=True)
    .str.replace(r"\bsem-tam\b", "sem tam", regex=True)
)

texto = s_norm.fillna("")
ausente = s_raw.isna() | s_norm.isna()

# -------------------------------------------------------------------------
# PATRONES LÉXICOS REFINADOS
# -------------------------------------------------------------------------
# Bebidas no alcohólicas y régimen de hidratación
pat_no_alcohol = (
    r"\b(?:vodu|voda|vody|cistu\s+vodu|mineralku|mineralka|kavu|kava|kavy|"
    r"caj|dzus|dzusik|kofolu|kofola|nealko|h2o|pitny\s+rezim|pitneho\s+rezimu)\b"
)
# Bebidas alcohólicas explícitas para distinguir si se mencionan ambas
pat_alcohol_explicito = (
    r"\b(?:alkohol|alkoholu|pivo|piva|pivko|vino|vina|vinko|vodka|vodku|borovicka|borovicku|"
    r"slivovica|slivovicu|fernet|chlast|tvrde)\b"
)

# Consumo habitual
pat_habitual = (
    r"\b(?:pijem\s+pravidelne|pravidelne\s+pijem|pijem\s+casto|casto\s+pijem|kazdy\s+den|denne|"
    r"dennodenne|denodenne|furt|stale|nonstop|non\s+stop|vkuse|v\s+kuse|alkoholik|notorik|pijan)\b"
    r"|(?<!nie\s)\bcasto\b"
)

# Consumo ocasional (ahora incluye 'raz za cas')
pat_ocasional = (
    r"\b(?:pijem\s+prilezitostne|prilezitostne|prilezitostny|i\s+drink\s+occasionally|"
    r"obcasne|obcas|sem\s+tam|raz\s+za\s+cas|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
    r"iba\s+na\s+oslavach|len\s+na\s+oslavach|na\s+oslavach|s\s+mierou|len\s+s\s+mierou)\b"
)

# Exconsumo
pat_exconsumo = (
    r"\b(?:uz\s+nepijem|prestal\s+som\s+pit|prestala\s+som\s+pit|prestal\s+som|prestala\s+som|"
    r"uz\s+nepiem|uz\s+nepiju)\b"
)

# Declaración inequívoca de abstinencia
pat_abstinencia_inequivoca = (
    r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy\s+nepijem|vobec\s+nepijem|nepijem\s+vobec)\b"
)

# Rechazo de la condición de abstinente (ej. 'abstinent, ne prichadza do uvahy!')
pat_rechazo_abstinencia = (
    r"\b(?:neprichadza\s+do\s+uvahy|ne\s+prichadza\s+do\s+uvahy|nepripada\s+do\s+uvahy|"
    r"ani\s+nahodou|ani\s+za\s+svet)\b"
)

# Verbos de consumo afirmativo
pat_consumo_verbo = r"\b(?:pijem|piji|dam\s+si|vypijem|chlastam|bumbam|opijem|scapem)\b"

# Frecuencia indeterminada / situacional
pat_frec_ambigua = r"\b(?:ako\s+kedy|podla\s+nalady|podla\s+chuti|niekedy|kedy\s+ako|rozne)\b"

# Ironía de ocasión
pat_ironia_prilezitost = r"\bprilezitost\s+(?:sa\s+)?(?:vzdy|stale|kazdy\s+den)\b"

# Conectores de excepción o contradicción
pat_excepcion_o_fuerza = r"\b(?:ale|ked|iba|len|prinutia|nutia|musim|okrem|az\s+na)\b"

# Detección de componentes
has_noalko = texto.str.contains(pat_no_alcohol, regex=True, na=False)
has_alko_exp = texto.str.contains(pat_alcohol_explicito, regex=True, na=False)
has_hab = texto.str.contains(pat_habitual, regex=True, na=False)
has_oc = texto.str.contains(pat_ocasional, regex=True, na=False)
has_ex = texto.str.contains(pat_exconsumo, regex=True, na=False)
has_abs_inequivoca = texto.str.contains(pat_abstinencia_inequivoca, regex=True, na=False)
has_rechazo_abs = texto.str.contains(pat_rechazo_abstinencia, regex=True, na=False)
has_consumo = texto.str.contains(pat_consumo_verbo, regex=True, na=False)
has_ironia = texto.str.contains(pat_ironia_prilezitost, regex=True, na=False)
has_exc = texto.str.contains(pat_excepcion_o_fuerza, regex=True, na=False)
has_frec_amb = texto.str.contains(pat_frec_ambigua, regex=True, na=False)

# Inicializar categoría
cat = pd.Series("otro_o_ambiguo", index=df.index, dtype="string")
cat.loc[ausente] = "desconocido"
pend = ~ausente

# -------------------------------------------------------------------------
# ETAPA 1: AMBIGUO MIXTO (Contradicciones explícitas entre categorías de alcohol)
# -------------------------------------------------------------------------
# A) Abstinencia combinada con consumo o excepciones (excluyendo cuando se rechaza la abstinencia)
cond_abs_consumo = has_abs_inequivoca & (has_consumo | has_oc | has_hab | has_exc) & ~has_rechazo_abs
# B) Ocasional combinado con habitual o ironía de ocasión diaria
cond_oc_hab = has_oc & has_hab
cond_ironia = has_oc & has_ironia
# C) Exconsumo combinado con consumo activo residual
cond_ex_consumo = has_ex & (has_consumo | has_oc | has_hab | has_exc | texto.str.contains(r"\b(pravidelne|casto)\b", regex=True, na=False))

mixto = cond_abs_consumo | cond_oc_hab | cond_ironia | cond_ex_consumo
cat.loc[pend & mixto] = "ambiguo_mixto"
pend &= ~mixto

# -------------------------------------------------------------------------
# ETAPA 2: BEBIDAS NO ALCOHÓLICAS / PITNÝ REŽIM -> OTRO_O_AMBIGUO
# Si la respuesta menciona agua, café, zumos o té sin mencionar bebidas alcohólicas,
# se clasifica metodológicamente como otro_o_ambiguo (no describe hábito alcohólico).
# -------------------------------------------------------------------------
es_no_alcoholico = has_noalko & ~has_alko_exp
# Quedará por defecto en otro_o_ambiguo al excluirlo de las reglas posteriores.
pend &= ~es_no_alcoholico

# -------------------------------------------------------------------------
# ETAPA 3: EXCONSUMO (quienes dejaron de beber y no reportan consumo residual)
# -------------------------------------------------------------------------
cat.loc[pend & has_ex] = "exconsumo"
pend &= ~has_ex

# -------------------------------------------------------------------------
# ETAPA 4: NO CONSUME (abstinencia inequívoca demostrable)
# Requiere declaración explícita (nepijem, abstinent, nie, nikdy, ziadny alkohol).
# NO se asigna por meras expresiones de desagrado (fuj, neznasam, nemusim).
# -------------------------------------------------------------------------
pat_no_consume_directo = (
    r"^(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|"
    r"nikdy\s+nepijem|vobec\s+nepijem|nepijem\s+vobec|nepijem\s+alkohol|"
    r"nie|nikdy|ziadny|ziaden|ziadny\s+alkohol|ziaden\s+alkohol|ani\s+kvapku|"
    r"odporca\s+alkoholu)\b"
)
pat_reforzador_negativo = r"\b(?:nelaka|nelaka\s+ma|nechcem|nebudem|ani\s+kvapku)\b"

es_no_consume = (
    # A) Declaración de abstinencia al inicio o pura, sin rechazo de abstinencia
    (has_abs_inequivoca | texto.str.match(pat_no_consume_directo, na=False))
    & ~has_rechazo_abs
    & (
        # Coincidencia con frase corta / pura (con signos de puntuación o emoticones permitidos)
        texto.str.match(
            r"^[\s,.\-!?:;)d=]*(?:(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
            r"vobec|ziadny|ziaden|ani\s+kvapku|odporca|alkohol|alkoholu|nie)\b[\s,.\-!?:;)d=]*)+$",
            na=False
        )
        # O frase de abstinencia con refuerzo ('nepijem a ani ma to nelaka')
        | (has_abs_inequivoca & texto.str.contains(pat_reforzador_negativo, regex=True, na=False))
    )
)
cat.loc[pend & es_no_consume] = "no_consume"
pend &= ~es_no_consume

# -------------------------------------------------------------------------
# ETAPA 5: OCASIONAL (consumo esporádico o circunstancial)
# -------------------------------------------------------------------------
cat.loc[pend & has_oc] = "ocasional"
pend &= ~has_oc

# -------------------------------------------------------------------------
# ETAPA 6: HABITUAL (consumo regular, frecuente o crónico)
# -------------------------------------------------------------------------
cat.loc[pend & has_hab] = "habitual"
pend &= ~has_hab

# -------------------------------------------------------------------------
# ETAPA 7: FRECUENCIA AMBIGUA (consumo reconocido sin frecuencia clara o situacional)
# -------------------------------------------------------------------------
es_frec_ambigua = (
    has_frec_amb
    | texto.str.match(
        r"^\s*(?:pijem|piji|alkohol|pijem\s+alkohol|dam\s+si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$",
        na=False
    )
)
cat.loc[pend & es_frec_ambigua] = "frecuencia_ambigua"
pend &= ~es_frec_ambigua

# El resto permanece como 'otro_o_ambiguo'
df["alcohol_category_final"] = cat

# -------------------------------------------------------------------------
# CONTEOS Y RESULTADOS
# -------------------------------------------------------------------------
print("\n" + "=" * 60)
print("DISTRIBUCIÓN FINAL REFINADA (CON REQUISITOS DE AUDITORÍA)")
print("=" * 60)
conteo = df["alcohol_category_final"].value_counts(dropna=False).rename_axis("categoria").reset_index(name="cantidad")
conteo["pct_total_perfiles"] = (conteo["cantidad"] / total_perfiles * 100).round(3)

# Porcentaje sobre perfiles con respuesta válida (excluyendo desconocido)
validos_total = total_perfiles - 805193
conteo["pct_validos"] = conteo.apply(
    lambda r: np.nan if r["categoria"] == "desconocido" else round(r["cantidad"] / validos_total * 100, 3),
    axis=1
)
print(conteo.to_string())

print("\nComprobaciones de integridad:")
print("Suma de perfiles:", conteo["cantidad"].sum())
print("Valores nulos:", df["alcohol_category_final"].isna().sum())
assert conteo["cantidad"].sum() == 1632803
assert df["alcohol_category_final"].isna().sum() == 0
assert conteo.loc[conteo["categoria"] == "desconocido", "cantidad"].values[0] == 805193
