"""
Conjunto de pruebas explícitas y reproducibles para la clasificación de relation_to_alcohol.
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

test_cases = [
    # (Texto original, Categoría esperada, Justificación semántica / metodológica)
    ("fuj :)", "otro_o_ambiguo", "Expresión de asco/rechazo subjetivo; no afirma hábito de abstinencia."),
    ("neznasam....", "otro_o_ambiguo", "Expresión de aversión; actitud sin confirmación explícita de conducta."),
    ("abstinent,.............", "no_consume", "Término canónico de abstinencia con signos de puntuación de cierre."),
    ("nepijem !!!!!!!!", "no_consume", "Declaración inequívoca de no consumo con signos de exclamación enfáticos."),
    ("od troch rokov abstinujem", "no_consume", "Verbo de abstinencia en 1ra persona con marco temporal (desde los 3 años)."),
    ("tak raz za cas sa scapem", "ocasional", "Expresión coloquial raz za cas (de vez en cuando) + emborracharse (scapem)."),
    ("nepijem a ani ma to nelaka", "no_consume", "Negación directa nepijem reforzada por desinterés (ani ma to nelaka)."),
    ("abstinent, ne prichadza do uvahy!", "otro_o_ambiguo", "Rechazo de la abstinencia (out of the question); no precisa frecuencia real."),
    ("pijem pravidelne (kavu)", "otro_o_ambiguo", "Aclara consumo de café; broma/evasión sobre bebida no alcohólica."),
    ("pijem pravidelne vodu", "otro_o_ambiguo", "Aclara consumo de agua; broma sobre hidratación, no consumo de alcohol."),
    ("pijem prilezitostne, cize kazdy den", "ambiguo_mixto", "Contradicción flagrante entre ocasional y diario (kazdy den)."),
    ("pijem prilezitostne, furt", "ambiguo_mixto", "Contradicción entre ocasional y furt (continuamente / siempre)."),
    ("nepijem,vzdy ma k tomu prinutia...", "ambiguo_mixto", "Negación contradicha por consumo forzado reiterado (vzdy ma prinutia)."),
    ("nepijem ale ked je nejaka prilezitost tak si d...", "ambiguo_mixto", "Negación con excepción condicional de consumo en ocasiones."),
    ("abstinent, pijem pravidelne", "ambiguo_mixto", "Contradicción directa entre abstinencia y consumo habitual."),
    ("uz nepijem, pijem prilezitostne", "ambiguo_mixto", "Contradicción entre abandono de consumo y consumo ocasional activo."),
    ("uz nepijem, iba prilezitostne", "ambiguo_mixto", "Abandono aparente pero con consumo residual ocasional explícito."),
    ("uz nepijem pravidelne", "ambiguo_mixto", "Indica abandono de la regularidad, no cesación completa del consumo."),
    ("pijem prilezitostne", "ocasional", "Término estándar de consumo ocasional."),
    ("abstinent", "no_consume", "Término canónico de abstinencia."),
    ("nepijem", "no_consume", "Negación directa canónica."),
    ("uz nepijem", "exconsumo", "Abandono del consumo sin consumo residual."),
    ("pijem pravidelne", "habitual", "Consumo frecuente estándar."),
    ("nie", "no_consume", "Respuesta negativa directa a la relación con el alcohol."),
    ("ako kedy", "frecuencia_ambigua", "Frecuencia situacional (según la ocasión / depende)."),
    ("pijem", "frecuencia_ambigua", "Consumo reconocido sin determinación de periodicidad."),
    ("...", "otro_o_ambiguo", "Signos de puntuación sin significado lingüístico interpretable."),
    (":d", "otro_o_ambiguo", "Emoticono sin contenido textual de hábito.")
]

def clasificar(s_series):
    # 1. Normalización
    s_norm = (
        s_series.astype("string")
        .str.replace(r"[\s\u3000\xa0]+", " ", regex=True)
        .str.strip()
        .str.lower()
        .replace("", pd.NA)
    )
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
    ausente = s_series.isna() | s_norm.isna()

    pat_no_alcohol = (
        r"\b(?:vodu|voda|vody|cistu\s+vodu|mineralku|mineralka|kavu|kava|kavy|"
        r"caj|dzus|dzusik|kofolu|kofola|nealko|h2o|pitny\s+rezim|pitneho\s+rezimu)\b"
    )
    pat_alcohol_explicito = (
        r"\b(?:alkohol|alkoholu|pivo|piva|pivko|vino|vina|vinko|vodka|vodku|borovicka|borovicku|"
        r"slivovica|slivovicu|fernet|chlast|tvrde)\b"
    )
    pat_habitual = (
        r"\b(?:pijem\s+pravidelne|pravidelne\s+pijem|pijem\s+casto|casto\s+pijem|kazdy\s+den|denne|"
        r"dennodenne|denodenne|furt|stale|nonstop|non\s+stop|vkuse|v\s+kuse|alkoholik|notorik|pijan)\b"
        r"|(?<!nie\s)\bcasto\b"
    )
    pat_ocasional = (
        r"\b(?:pijem\s+prilezitostne|prilezitostne|prilezitostny|i\s+drink\s+occasionally|"
        r"obcasne|obcas|sem\s+tam|raz\s+za\s+cas|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
        r"iba\s+na\s+oslavach|len\s+na\s+oslavach|na\s+oslavach|s\s+mierou|len\s+s\s+mierou)\b"
    )
    pat_exconsumo = (
        r"\b(?:uz\s+nepijem|prestal\s+som\s+pit|prestala\s+som\s+pit|prestal\s+som|prestala\s+som|"
        r"uz\s+nepiem|uz\s+nepiju)\b"
    )
    pat_abstinencia_inequivoca = (
        r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy\s+nepijem|vobec\s+nepijem|nepijem\s+vobec)\b"
    )
    pat_rechazo_abstinencia = (
        r"\b(?:neprichadza\s+do\s+uvahy|ne\s+prichadza\s+do\s+uvahy|nepripada\s+do\s+uvahy|"
        r"ani\s+nahodou|ani\s+za\s+svet)\b"
    )
    pat_consumo_verbo = r"\b(?:pijem|piji|dam\s+si|vypijem|chlastam|bumbam|opijem|scapem)\b"
    pat_frec_ambigua = r"\b(?:ako\s+kedy|podla\s+nalady|podla\s+chuti|niekedy|kedy\s+ako|rozne)\b"
    pat_ironia_prilezitost = r"\bprilezitost\s+(?:sa\s+)?(?:vzdy|stale|kazdy\s+den)\b"
    pat_excepcion_o_fuerza = r"\b(?:ale|ked|iba|len|prinutia|nutia|musim|okrem|az\s+na)\b"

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

    cat = pd.Series("otro_o_ambiguo", index=s_series.index, dtype="string")
    cat.loc[ausente] = "desconocido"
    pend = ~ausente

    # 1. Ambiguo mixto
    cond_abs_consumo = has_abs_inequivoca & (has_consumo | has_oc | has_hab | has_exc) & ~has_rechazo_abs
    cond_oc_hab = has_oc & has_hab
    cond_ironia = has_oc & has_ironia
    cond_ex_consumo = has_ex & (has_consumo | has_oc | has_hab | has_exc | texto.str.contains(r"\b(pravidelne|casto)\b", regex=True, na=False))

    mixto = cond_abs_consumo | cond_oc_hab | cond_ironia | cond_ex_consumo
    cat.loc[pend & mixto] = "ambiguo_mixto"
    pend &= ~mixto

    # 2. Bebidas no alcohólicas -> otro_o_ambiguo
    es_no_alcoholico = has_noalko & ~has_alko_exp
    pend &= ~es_no_alcoholico

    # 3. Exconsumo
    cat.loc[pend & has_ex] = "exconsumo"
    pend &= ~has_ex

    # 4. No consume
    pat_no_consume_directo = (
        r"^(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|"
        r"nikdy\s+nepijem|vobec\s+nepijem|nepijem\s+vobec|nepijem\s+alkohol|"
        r"nie|nikdy|ziadny|ziaden|ziadny\s+alkohol|ziaden\s+alkohol|ani\s+kvapku|"
        r"odporca\s+alkoholu)\b"
    )
    pat_reforzador_negativo = r"\b(?:nelaka|nelaka\s+ma|nechcem|nebudem|ani\s+kvapku)\b"

    es_no_consume = (
        (has_abs_inequivoca | texto.str.match(pat_no_consume_directo, na=False))
        & ~has_rechazo_abs
        & (
            texto.str.match(
                r"^[\s,.\-!?:;)d=]*(?:(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
                r"vobec|ziadny|ziaden|ani\s+kvapku|odporca|alkohol|alkoholu|nie)\b[\s,.\-!?:;)d=]*)+$",
                na=False
            )
            | (has_abs_inequivoca & texto.str.contains(pat_reforzador_negativo, regex=True, na=False))
            | (texto.str.contains(r"\babstinujem\b", regex=True, na=False) & ~has_consumo & ~has_exc)
        )
    )
    cat.loc[pend & es_no_consume] = "no_consume"
    pend &= ~es_no_consume

    # 5. Ocasional
    cat.loc[pend & has_oc] = "ocasional"
    pend &= ~has_oc

    # 6. Habitual
    cat.loc[pend & has_hab] = "habitual"
    pend &= ~has_hab

    # 7. Frecuencia ambigua
    es_frec_ambigua = (
        has_frec_amb
        | texto.str.match(
            r"^\s*(?:pijem|piji|alkohol|pijem\s+alkohol|dam\s+si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$",
            na=False
        )
    )
    cat.loc[pend & es_frec_ambigua] = "frecuencia_ambigua"
    pend &= ~es_frec_ambigua

    return cat

df_test = pd.DataFrame(test_cases, columns=["texto_original", "categoria_propuesta", "justificacion"])
df_test["resultado_regla"] = clasificar(df_test["texto_original"])
df_test["coincide"] = df_test["categoria_propuesta"] == df_test["resultado_regla"]
df_test["estado"] = df_test["coincide"].apply(lambda ok: "Confirmado" if ok else "Pendiente de revisión")

print("=" * 80)
print("RESULTADOS DEL CONJUNTO DE PRUEBAS")
print("=" * 80)
for idx, row in df_test.iterrows():
    status = "OK" if row["coincide"] else "FALLO"
    print(f"[{status:^5}] {row['texto_original']:<45} -> {row['resultado_regla']:<18} (esperado: {row['categoria_propuesta']})")

print(f"\nTotal pruebas: {len(df_test)}")
print(f"Pruebas exitosas: {df_test['coincide'].sum()}/{len(df_test)}")

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
df_test.to_csv(REPORTS_DIR / "conjunto_pruebas_auditadas.csv", index=False)
