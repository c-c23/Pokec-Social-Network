
from pathlib import Path
import csv
import gzip

# ============================================================
# 1. RUTAS DEL PROYECTO
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

PERFILES_ORIGEN = RAW / "soc-pokec-profiles.txt.gz"
RELACIONES_ORIGEN = RAW / "soc-pokec-relationships.txt.gz"

PERFILES_SALIDA = PROCESSED / "profiles.csv.gz"
RELACIONES_SALIDA = PROCESSED / "relationships.csv.gz"


# ============================================================
# 2. ESQUEMA DOCUMENTADO DE LOS PERFILES
# ============================================================

COLUMNAS = [
    "user_id",
    "public",
    "completion_percentage",
    "gender",
    "region",
    "last_login",
    "registration",
    "AGE",
    "body",
    "I_am_working_in_field",
    "spoken_languages",
    "hobbies",
    "I_most_enjoy_good_food",
    "pets",
    "body_type",
    "my_eyesight",
    "eye_color",
    "hair_color",
    "hair_type",
    "completed_level_of_education",
    "favourite_color",
    "relation_to_smoking",
    "relation_to_alcohol",
    "sign_in_zodiac",
    "on_pokec_i_am_looking_for",
    "love_is_for_me",
    "relation_to_casual_sex",
    "my_partner_should_be",
    "marital_status",
    "children",
    "relation_to_children",
    "I_like_movies",
    "I_like_watching_movie",
    "I_like_music",
    "I_mostly_like_listening_to_music",
    "the_idea_of_good_evening",
    "I_like_specialties_from_kitchen",
    "fun",
    "I_am_going_to_concerts",
    "my_active_sports",
    "my_passive_sports",
    "profession",
    "I_like_books",
    "life_style",
    "music",
    "cars",
    "politics",
    "relationships",
    "art_culture",
    "hobbies_interests",
    "science_technologies",
    "computers_internet",
    "education",
    "sport",
    "movies",
    "travelling",
    "health",
    "companies_brands",
    "more",
]

if len(COLUMNAS) != 59:
    raise ValueError(
        f"Se esperaban 59 nombres de columnas; hay {len(COLUMNAS)}."
    )


# ============================================================
# 3. PROCESAR PERFILES
# ============================================================

def preparar_perfiles():
    total = 0
    filas_normalizadas = 0

    print("Procesando perfiles...")

    with gzip.open(
        PERFILES_ORIGEN,
        "rt",
        encoding="utf-8",
        errors="replace",
        newline=""
    ) as entrada, gzip.open(
        PERFILES_SALIDA,
        "wt",
        encoding="utf-8",
        newline=""
    ) as salida:

        lector = csv.reader(entrada, delimiter="\t")
        escritor = csv.writer(salida)

        # Escribir encabezados.
        escritor.writerow(COLUMNAS)

        for numero_fila, fila in enumerate(lector, start=1):

            # El archivo contiene un campo final vacío.
            if len(fila) == 60 and fila[-1] == "":
                fila = fila[:-1]
                filas_normalizadas += 1

            # No omitir silenciosamente filas inesperadas.
            if len(fila) != len(COLUMNAS):
                raise ValueError(
                    f"Fila {numero_fila}: se esperaban "
                    f"{len(COLUMNAS)} campos, pero hay {len(fila)}."
                )

            escritor.writerow(fila)
            total += 1

            if total % 200_000 == 0:
                print(f"  Perfiles procesados: {total:,}")

    print("\nPerfiles finalizados.")
    print(f"Registros: {total:,}")
    print(f"Campos finales vacíos retirados: {filas_normalizadas:,}")
    print(f"Archivo: {PERFILES_SALIDA}")

    return total


# ============================================================
# 4. PROCESAR RELACIONES
# ============================================================

def preparar_relaciones():
    total = 0

    print("\nProcesando relaciones...")

    with gzip.open(
        RELACIONES_ORIGEN,
        "rt",
        encoding="utf-8",
        errors="replace",
        newline=""
    ) as entrada, gzip.open(
        RELACIONES_SALIDA,
        "wt",
        encoding="utf-8",
        newline=""
    ) as salida:

        lector = csv.reader(entrada, delimiter="\t")
        escritor = csv.writer(salida)

        escritor.writerow(["source_id", "target_id"])

        for numero_fila, fila in enumerate(lector, start=1):

            if len(fila) != 2:
                raise ValueError(
                    f"Relación en fila {numero_fila}: "
                    f"se esperaban 2 campos, pero hay {len(fila)}."
                )

            escritor.writerow(fila)
            total += 1

            if total % 2_000_000 == 0:
                print(f"  Relaciones procesadas: {total:,}")

    print("\nRelaciones finalizadas.")
    print(f"Registros: {total:,}")
    print(f"Archivo: {RELACIONES_SALIDA}")

    return total


# ============================================================
# 5. EJECUCIÓN Y RESUMEN
# ============================================================

if __name__ == "__main__":
    total_perfiles = preparar_perfiles()
    total_relaciones = preparar_relaciones()

    print("\n" + "=" * 55)
    print("RESUMEN DE PREPARACIÓN")
    print("=" * 55)
    print(f"Perfiles:    {total_perfiles:,}")
    print(f"Relaciones:  {total_relaciones:,}")
    print(f"Salida:      {PROCESSED}")
    print("\nPreparación terminada correctamente.")

