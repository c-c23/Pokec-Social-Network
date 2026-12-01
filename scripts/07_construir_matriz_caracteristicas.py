
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "profiles.csv.gz"
OUTPUT_PATH = ROOT / "data" / "processed" / "profiles_features.csv.gz"

CHUNK_SIZE = 100_000


def clean_text(series):
    """Normaliza espacios y convierte cadenas vacías en valores ausentes."""
    return (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
    )



def classify_smoking(value):
    if pd.isna(value):
        return "desconocido"

    text = str(value).lower().strip()

    # Detectar primero a quienes indican que dejaron de fumar.
    if "uz nefajcim" in text:
        return "exfumador"

    # Evitar confundir "nefajcim" (no fumo) con "fajcim" (fumo).
    says_no = "nefajcim" in text
    text_without_negation = text.replace("nefajcim", "")
    says_smoke = bool(
        re.search(r"\bfajcim\b", text_without_negation)
    )

    # Si declara ambas cosas, conservar la ambigüedad.
    if says_no and says_smoke:
        return "ambiguo_mixto"

    if "fajcim pravidelne" in text:
        return "habitual"

    if "fajcim prilezitostne" in text:
        return "ocasional"

    if says_no:
        return "no_fuma"

    if says_smoke:
        return "consume_sin_frecuencia_especificada"

    if "prestat" in text:
        return "quiere_dejarlo"

    return "otro_o_ambiguo"



def classify_alcohol(value):
    """
    Clasificación auditada y refinada de la relación con el consumo de alcohol.
    Implementa la misma jerarquía semántica y reglas de taller1.qmd.
    """
    if pd.isna(value):
        return "desconocido"

    s = str(value).strip().lower()
    s = re.sub(r"[\s\u3000\xa0]+", " ", s)
    if not s:
        return "desconocido"

    # Estandarización léxica prudente
    s = re.sub(r"\bne\s+pijem\b", "nepijem", s)
    s = re.sub(r"\buz\s+ne\s+pijem\b", "uz nepijem", s)
    s = re.sub(r"\bnepiem\b", "nepijem", s)
    s = re.sub(r"\bprilezitosne\b", "prilezitostne", s)
    s = re.sub(r"\bpiji\s+prilezitostne\b", "pijem prilezitostne", s)
    s = re.sub(r"\bsem-tam\b", "sem tam", s)

    # Patrones léxicos
    pat_hab = re.compile(
        r"\b(?:pijem\s+pravidelne|pravidelne\s+pijem|pijem\s+casto|casto\s+pijem|kazdy\s+den|denne|"
        r"dennodenne|denodenne|furt|stale|nonstop|non\s+stop|vkuse|v\s+kuse|alkoholik|notorik|pijan)\b"
        r"|(?<!nie\s)\bcasto\b",
        re.I
    )
    pat_oc = re.compile(
        r"\b(?:pijem\s+prilezitostne|prilezitostne|prilezitostny|i\s+drink\s+occasionally|"
        r"obcasne|obcas|sem\s+tam|zriedka|zriedkakedy|malokedy|sviatocne|vynimocne|"
        r"iba\s+na\s+oslavach|len\s+na\s+oslavach|na\s+oslavach|s\s+mierou|len\s+s\s+mierou)\b",
        re.I
    )
    pat_ex = re.compile(
        r"\b(?:uz\s+nepijem|prestal\s+som\s+pit|prestala\s+som\s+pit|prestal\s+som|prestala\s+som|"
        r"uz\s+nepiem|uz\s+nepiju)\b",
        re.I
    )
    pat_abs = re.compile(
        r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
        r"ziadny|ziaden|ani\s+kvapku|vobec\s+nepijem|nepijem\s+vobec|odporca\s+alkoholu|"
        r"neznasam\s+alkohol|nechuti\s+mi\s+alkohol|nemusim\s+alkohol|alkohol\s+nemusim)\b",
        re.I
    )
    pat_humor = re.compile(
        r"\b(?:vodu|voda|vody|cistu\s+vodu|mineralku|mineralka|nealko|kofolu|kofola|kavu|dzusik|dzus|caj|h2o|pitny\s+rezim)\b",
        re.I
    )
    pat_consumo = re.compile(r"\b(?:pijem|piji|dam\s+si|vypijem|chlastam|bumbam|opijem)\b", re.I)
    pat_frec_amb = re.compile(r"\b(?:ako\s+kedy|podla\s+nalady|podla\s+chuti|niekedy|kedy\s+ako|rozne)\b", re.I)
    pat_ironia = re.compile(r"\bprilezitost\s+(?:sa\s+)?(?:vzdy|stale|kazdy\s+den)\b", re.I)
    pat_exc = re.compile(r"\b(?:ale|ked|iba|len|prinutia|nutia|musim|okrem|az\s+na)\b", re.I)

    has_hab = bool(pat_hab.search(s))
    has_oc = bool(pat_oc.search(s))
    has_ex = bool(pat_ex.search(s))
    has_abs = bool(pat_abs.search(s))
    has_noalko = bool(pat_humor.search(s))
    has_consumo = bool(pat_consumo.search(s))
    has_ironia = bool(pat_ironia.search(s))
    has_exc = bool(pat_exc.search(s))

    # 1. Ambiguo mixto
    cond_abs_consumo = has_abs and (has_consumo or has_oc or has_hab or has_exc)
    cond_oc_hab = has_oc and has_hab
    cond_ex_consumo = has_ex and (has_consumo or has_oc or has_hab or has_exc or bool(re.search(r"\b(pravidelne|casto)\b", s)))
    cond_humor = (has_hab or has_oc) and has_noalko
    cond_ironia = has_oc and has_ironia

    if cond_abs_consumo or cond_oc_hab or cond_ex_consumo or cond_humor or cond_ironia:
        return "ambiguo_mixto"

    # 2. Exconsumo
    if has_ex:
        return "exconsumo"

    # 3. No consume
    pat_no_puro = re.compile(
        r"^[\s,.\-!?:;)d=]*(?:(?:ja\s+)?(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|"
        r"vobec|ziadny|ziaden|ani\s+kvapku|odporca|neznasam|nechuti|fuj|nemusim|nie|ne|"
        r"alkohol|alkoholu)\b[\s,.\-!?:;)d=]*)+$",
        re.I
    )
    has_palabra_neg = bool(
        re.search(
            r"\b(?:abstinent|abstinentka|abstinujem|nepijem|nepiju|nikdy|vobec|ziadny|ziaden|ani\s+kvapku|"
            r"odporca|neznasam|nechuti|fuj|nemusim|nie|ne)\b",
            s,
            re.I
        )
    )
    if has_palabra_neg and pat_no_puro.match(s):
        return "no_consume"

    # 4. Ocasional
    if has_oc:
        return "ocasional"

    # 5. Habitual
    if has_hab:
        return "habitual"

    # 6. Frecuencia ambigua
    if pat_frec_amb.search(s) or re.match(r"^\s*(?:pijem|piji|alkohol|pijem\s+alkohol|dam\s+si|vypijem)\s*[\.\!\?\,\:\)\(\-\=d]*\s*$", s, re.I):
        return "frecuencia_ambigua"

    return "otro_o_ambiguo"


def parse_body(series):
    """
    Extrae altura y peso cuando aparecen explícitamente con sus unidades.
    Conserva los textos originales en las columnas de origen.
    """
    text = clean_text(series).str.lower()

    height = text.str.extract(
        r"(\d+(?:[.,]\d+)?)\s*cm",
        expand=False,
    )
    weight = text.str.extract(
        r"(\d+(?:[.,]\d+)?)\s*kg",
        expand=False,
    )

    height = pd.to_numeric(
        height.str.replace(",", ".", regex=False),
        errors="coerce",
    )

    weight = pd.to_numeric(
        weight.str.replace(",", ".", regex=False),
        errors="coerce",
    )

    # Rangos de control iniciales, no correcciones automáticas.
    height = height.where(height.between(100, 250))
    weight = weight.where(weight.between(25, 350))

    return height, weight


def transform_chunk(df):
    # Normalizar columnas textuales de interés sin destruir las originales.
    text_columns = [
        "region",
        "last_login",
        "registration",
        "body",
        "completed_level_of_education",
        "relation_to_smoking",
        "relation_to_alcohol",
    ]

    for col in text_columns:
        if col in df.columns:
            df[col] = clean_text(df[col])

    # Identificador: se conserva, no se usa como predictor automáticamente.
    if "user_id" in df.columns:
        df["user_id"] = df["user_id"].astype("string").str.strip()

    # Edad objetivo: AGE = 0 significa no registrada.
    df["AGE_clean"] = pd.to_numeric(df["AGE"], errors="coerce")
    df.loc[df["AGE_clean"] <= 0, "AGE_clean"] = pd.NA

    # Indicador para revisar edades extremas, sin eliminarlas automáticamente.
    df["AGE_review_extreme"] = (
        df["AGE_clean"].notna() & (df["AGE_clean"] > 110)
    )

    # Género: conservar el valor original y crear una versión validada.
    df["gender_clean"] = pd.to_numeric(
        df["gender"], errors="coerce"
    )
    df.loc[~df["gender_clean"].isin([0, 1]), "gender_clean"] = pd.NA

    # Región: dividir solo en la primera coma.
    region_parts = df["region"].str.split(",", n=1, expand=True)
    df["region_admin"] = region_parts[0].str.strip()

    if region_parts.shape[1] > 1:
        df["region_locality"] = region_parts[1].str.strip()
    else:
        df["region_locality"] = pd.NA

    # Fechas y horas: las originales se mantienen.
    for col in ["last_login", "registration"]:
        parsed = pd.to_datetime(df[col], errors="coerce")

        df[f"{col}_date"] = parsed.dt.strftime("%Y-%m-%d")
        df[f"{col}_time"] = parsed.dt.strftime("%H:%M:%S")

    registration_dt = pd.to_datetime(
        df["registration"], errors="coerce"
    )
    login_dt = pd.to_datetime(
        df["last_login"], errors="coerce"
    )

    df["registration_year"] = registration_dt.dt.year
    df["registration_month"] = registration_dt.dt.month

    # Diferencia entre fechas, útil como característica candidata.
    df["days_between_registration_and_login"] = (
        login_dt - registration_dt
    ).dt.total_seconds() / 86400

    # Si la diferencia es negativa, marcar para revisión.
    df["login_before_registration"] = (
        df["days_between_registration_and_login"] < 0
    )

    # Altura y peso: extraer solo medidas con unidades explícitas.
    df["height_cm"], df["weight_kg"] = parse_body(df["body"])

    # Clasificación preliminar del texto abierto.
    df["education_text"] = clean_text(
        df["completed_level_of_education"]
    )

    df["smoking_category"] = df["relation_to_smoking"].map(
        classify_smoking
    )

    df["alcohol_category"] = df["relation_to_alcohol"].map(
        classify_alcohol
    )

    return df


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de entrada: {INPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()

    total_rows = 0
    first_chunk = True

    for chunk in pd.read_csv(
        INPUT_PATH,
        compression="infer",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        transformed = transform_chunk(chunk)

        transformed.to_csv(
            OUTPUT_PATH,
            index=False,
            mode="wt" if first_chunk else "at",
            header=first_chunk,
            compression="gzip",
        )

        total_rows += len(transformed)
        first_chunk = False

        print(f"Perfiles procesados: {total_rows:,}")

    print("\nTransformación terminada.")
    print(f"Filas procesadas: {total_rows:,}")
    print(f"Archivo generado: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
