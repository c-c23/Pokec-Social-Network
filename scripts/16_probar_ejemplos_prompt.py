"""
Verificación de todos los ejemplos específicos del prompt y prueba del pipeline completo.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

# Ejemplos del prompt:
ejemplos_frecuentes = [
    "pijem prilezitostne",
    "abstinent",
    "nepijem",
    "uz nepijem",
    "pijem pravidelne",
    "prilezitostne",
    "abstinent, pijem prilezitostne",
    "nikdy",
    "pijem",
    "sem tam",
    "ako kedy"
]

ejemplos_atencion = [
    "pijem prilezitostne, cize kazdy den",
    "pijem prilezitostne, furt",
    "nepijem,vzdy ma k tomu prinutia...",
    "nepijem ale ked je nejaka prilezitost tak si d...",
    "abstinent, pijem pravidelne",
    "uz nepijem, pijem prilezitostne",
    "abstinent, nepijem",
    "abstinent, nikdy",
    "nepijem vobec",
    "vobec nepijem",
    "alkohol nemusim",
    "uz nepijem, iba prilezitostne",
    "uz nepijem pravidelne",
    "pijem pravidelne vodu",
    "pijem pravidelne, mineralku",
    "ne pijem",
    "nepiem",
    "prilezitosne",
    "sem-tam",
    "nie",
    "...",
    ":d"
]

todos_ejemplos = ejemplos_frecuentes + ejemplos_atencion

def clasificar_serie(s_series):
    # 1. Normalización
    s_clean = (
        s_series.astype("string")
        .str.replace(r"[\s\u3000\xa0]+", " ", regex=True)
        .str.strip()
        .str.lower()
    )
    s_clean = s_clean.replace("", pd.NA)
    
    # Estandarización léxica prudente
    s_std = (
        s_clean
        .str.replace(r"\bne\s+pijem\b", "nepijem", regex=True)
        .str.replace(r"\buz\s+ne\s+pijem\b", "uz nepijem", regex=True)
        .str.replace(r"\bnepiem\b", "nepijem", regex=True)
        .str.replace(r"\bprilezitosne\b", "prilezitostne", regex=True)
        .str.replace(r"\bpiji\s+prilezitostne\b", "pijem prilezitostne", regex=True)
        .str.replace(r"\bsem-tam\b", "sem tam", regex=True)
    )
    
    texto = s_std.fillna("")
    ausente = s_series.isna() | s_clean.isna()
    
    cat = pd.Series("otro_o_ambiguo", index=s_series.index, dtype="string")
    cat.loc[ausente] = "desconocido"
    pend = ~ausente
    
    # Patrones
    pat_habitual = (
        r"\b(?:pijem\s+pravidelne|pravidelne\s+pijem|pijem\s+casto|casto\s+pijem|kazdy\s+den|denne|"
        r"dennodenne|denodenne|furt|stale|nonstop|non\s+stop|vkuse|v\s+kuse|alkoholik|notorik|pijan)\b"
        r"|(?<!nie\s)\bcasto\b"
    )

    pat_ocasional = (
        r"\b(?:pijem\s+prilezitostne|prilezitostne|prilezitostny|i\s+drink\s+occasionally|"
        r"obcasne|obcas|sem\s+tam|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
        r"iba\s+na\s+oslavach|len\s+na\s+oslavach|na\s+oslavach|s\s+mierou|len\s+s\s+mierou)\b"
    )

    pat_exconsumo = (
        r"\b(?:uz\s+nepijem|prestal\s+som\s+pit|prestala\s+som\s+pit|prestal\s+som|prestala\s+som|"
        r"uz\s+nepiem|uz\s+nepiju)\b"
    )

    pat_abstinencia = (
        r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
        r"ziadny|ziaden|ani\s+kvapku|vobec\s+nepijem|nepijem\s+vobec|odporca\s+alkoholu|"
        r"neznasam\s+alkohol|nechuti\s+mi\s+alkohol|nemusim\s+alkohol|alkohol\s+nemusim)\b"
    )

    pat_noalko_humor = (
        r"\b(?:vodu|voda|vody|cistu\s+vodu|mineralku|mineralka|nealko|kofolu|kofola|kavu|dzusik|dzus|caj|h2o|pitny\s+rezim)\b"
    )

    pat_consumo_verbo = r"\b(?:pijem|piji|dam\s+si|vypijem|chlastam|bumbam|opijem)\b"

    pat_frec_ambigua = r"\b(?:ako\s+kedy|podla\s+nalady|podla\s+chuti|niekedy|kedy\s+ako|rozne)\b"

    pat_ironia_prilezitost = r"\bprilezitost\s+(?:sa\s+)?(?:vzdy|stale|kazdy\s+den)\b"
    
    pat_excepcion_o_fuerza = r"\b(?:ale|ked|iba|len|prinutia|nutia|musim|okrem|az\s+na)\b"

    has_abs = texto.str.contains(pat_abstinencia, regex=True, na=False)
    has_hab = texto.str.contains(pat_habitual, regex=True, na=False)
    has_oc = texto.str.contains(pat_ocasional, regex=True, na=False)
    has_ex = texto.str.contains(pat_exconsumo, regex=True, na=False)
    has_consumo = texto.str.contains(pat_consumo_verbo, regex=True, na=False)
    has_noalko = texto.str.contains(pat_noalko_humor, regex=True, na=False)
    has_ironia = texto.str.contains(pat_ironia_prilezitost, regex=True, na=False)
    has_exc = texto.str.contains(pat_excepcion_o_fuerza, regex=True, na=False)

    # 1. AMBIGUO MIXTO
    cond_abs_consumo = has_abs & (has_consumo | has_oc | has_hab | has_exc)
    cond_oc_hab = has_oc & has_hab
    cond_ex_consumo = has_ex & (has_consumo | has_oc | has_hab | has_exc)
    cond_humor = (has_hab | has_oc) & has_noalko
    cond_ironia = has_oc & has_ironia

    es_mixto = cond_abs_consumo | cond_oc_hab | cond_ex_consumo | cond_humor | cond_ironia
    cat.loc[pend & es_mixto] = "ambiguo_mixto"
    pend &= ~es_mixto

    # 2. EXCONSUMO
    cat.loc[pend & has_ex] = "exconsumo"
    pend &= ~has_ex

    # 3. NO CONSUME
    pat_no_consume_puro = (
        r"^[\s,.\-!?:;)d=]*(?:(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
        r"vobec|ziadny|ziaden|ani\s+kvapku|odporca|neznasam|nechuti|fuj|nemusim|nie|ne|"
        r"alkohol|alkoholu)\b[\s,.\-!?:;)d=]*)+$"
    )
    tiene_palabra_negacion = texto.str.contains(
        r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|vobec|ziadny|ziaden|ani\s+kvapku|"
        r"odporca|neznasam|nechuti|fuj|nemusim|nie|ne)\b",
        regex=True,
        na=False
    )
    es_no_consume = texto.str.match(pat_no_consume_puro, na=False) & tiene_palabra_negacion
    cat.loc[pend & es_no_consume] = "no_consume"
    pend &= ~es_no_consume

    # 4. OCASIONAL
    cat.loc[pend & has_oc] = "ocasional"
    pend &= ~has_oc

    # 5. HABITUAL
    cat.loc[pend & has_hab] = "habitual"
    pend &= ~has_hab

    # 6. FRECUENCIA AMBIGUA
    es_frec_ambigua = (
        texto.str.contains(pat_frec_ambigua, regex=True, na=False)
        | texto.str.match(
            r"^\s*(?:pijem|piji|alkohol|pijem\s+alkohol|dam\s+si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$",
            na=False
        )
    )
    cat.loc[pend & es_frec_ambigua] = "frecuencia_ambigua"
    pend &= ~es_frec_ambigua

    return cat

s_test = pd.Series(todos_ejemplos)
res_test = clasificar_serie(s_test)
df_res = pd.DataFrame({"ejemplo": todos_ejemplos, "categoria_asignada": res_test})
print(df_res.to_string())
