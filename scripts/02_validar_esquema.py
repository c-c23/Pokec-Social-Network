
from pathlib import Path
import gzip
import csv
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RUTA = RAW / "soc-pokec-profiles.txt.gz"

# Nombres de columnas documentados en el README.
COLUMNAS = [
    "user_id", "public", "completion_percentage", "gender",
    "region", "last_login", "registration", "AGE", "body",
    "I_am_working_in_field", "spoken_languages", "hobbies",
    "I_most_enjoy_good_food", "pets", "body_type", "my_eyesight",
    "eye_color", "hair_color", "hair_type",
    "completed_level_of_education", "favourite_color",
    "relation_to_smoking", "relation_to_alcohol", "sign_in_zodiac",
    "on_pokec_i_am_looking_for", "love_is_for_me",
    "relation_to_casual_sex", "my_partner_should_be",
    "marital_status", "children", "relation_to_children",
    "I_like_movies", "I_like_watching_movie", "I_like_music",
    "I_mostly_like_listening_to_music", "the_idea_of_good_evening",
    "I_like_specialties_from_kitchen", "fun",
    "I_am_going_to_concerts", "my_active_sports",
    "my_passive_sports", "profession", "I_like_books",
    "life_style", "music", "cars", "politics", "relationships",
    "art_culture", "hobbies_interests", "science_technologies",
    "computers_internet", "education", "sport", "movies",
    "travelling", "health", "companies_brands", "more",
]

ESPERADAS = len(COLUMNAS)


def normalizar_fila(fila):
    """Retira el campo vacío final producido por una tabulación final."""
    if fila and fila[-1] == "":
        return fila[:-1]
    return fila


print(f"Columnas documentadas: {ESPERADAS}")
ruta = RAW / "soc-pokec-profiles.txt.gz"
# 1. Inspección de la primera fila.
with gzip.open(
    RUTA, "rt", encoding="utf-8", errors="replace", newline=""
) as archivo:
    lector = csv.reader(archivo, delimiter="\t")
    primera_fila_original = next(lector, [])

primera_fila = normalizar_fila(primera_fila_original)

print(f"Campos originales: {len(primera_fila_original)}")
print(f"Campos tras normalización: {len(primera_fila)}")
print(f"Diferencia respecto al esquema: {len(primera_fila) - ESPERADAS}")

print("\nPrimeros 15 campos:")
for i, valor in enumerate(primera_fila[:15]):
    nombre = COLUMNAS[i] if i < ESPERADAS else "SIN NOMBRE"
    print(f"{i:02d} | {nombre:<40} | {valor}")

print("\nÚltimos 10 campos:")
inicio = max(0, len(primera_fila) - 10)
for i in range(inicio, len(primera_fila)):
    print(f"{i:02d} | {primera_fila[i]!r}")

print(f"\nCampos vacíos: {sum(v == '' for v in primera_fila)}")
print(f"Campos con texto 'null': {sum(v == 'null' for v in primera_fila)}")

# 2. Validación completa en streaming.
conteo_campos_original = Counter()
conteo_campos_normalizado = Counter()
conteo_ultimo_original = Counter()
filas_invalidas = []
total_filas = 0
campos_finales_vacios = 0

with gzip.open(
    RUTA, "rt", encoding="utf-8", errors="replace", newline=""
) as archivo:
    lector = csv.reader(archivo, delimiter="\t")

    for numero_fila, fila_original in enumerate(lector, start=1):
        total_filas += 1
        conteo_campos_original[len(fila_original)] += 1

        if fila_original:
            conteo_ultimo_original[
                "vacío" if fila_original[-1] == "" else "no vacío"
            ] += 1

        if fila_original and fila_original[-1] == "":
            campos_finales_vacios += 1

        fila = normalizar_fila(fila_original)
        conteo_campos_normalizado[len(fila)] += 1

        if len(fila) != ESPERADAS and len(filas_invalidas) < 10:
            filas_invalidas.append(
                (numero_fila, len(fila_original), len(fila))
            )

print("\n=== VALIDACIÓN COMPLETA DE PERFILES ===")
print(f"Total de filas: {total_filas:,}")

print("\nDistribución original de campos:")
for cantidad, frecuencia in sorted(conteo_campos_original.items()):
    print(f"{cantidad} campos: {frecuencia:,} filas")

print("\nDistribución tras normalización:")
for cantidad, frecuencia in sorted(conteo_campos_normalizado.items()):
    print(f"{cantidad} campos: {frecuencia:,} filas")

print(f"\nFilas con campo final vacío: {campos_finales_vacios:,}")

if filas_invalidas:
    print("\nPrimeras filas que siguen incumpliendo el esquema:")
    for numero, originales, normalizados in filas_invalidas:
        print(
            f"Fila {numero}: {originales} campos originales, "
            f"{normalizados} tras normalización"
        )
else:
    print("\nTodas las filas tienen el número esperado de campos.")

if total_filas > 0 and conteo_campos_normalizado == Counter({ESPERADAS: total_filas}):
    print("RESULTADO: VALIDACIÓN ESTRUCTURAL CORRECTA")
else:
    print("RESULTADO: REVISAR LAS FILAS QUE NO CUMPLEN EL ESQUEMA")



import csv
from collections import Counter

conteo_campos = Counter()
conteo_ultimo = Counter()
total_filas = 0

with gzip.open(
    ruta,
    "rt",
    encoding="utf-8",
    errors="replace",
    newline=""
) as archivo:
    lector = csv.reader(archivo, delimiter="\t")

    for fila in lector:
        total_filas += 1
        conteo_campos[len(fila)] += 1

        if fila:
            conteo_ultimo[
                "vacío" if fila[-1] == "" else "no vacío"
            ] += 1

print("\n=== VALIDACIÓN COMPLETA DE PERFILES ===")
print(f"Total de filas: {total_filas:,}")
print("\nDistribución del número de campos:")

for cantidad, frecuencia in sorted(conteo_campos.items()):
    print(f"{cantidad} campos: {frecuencia:,} filas")

print("\nEstado del último campo:")
for estado, frecuencia in conteo_ultimo.items():
    print(f"{estado}: {frecuencia:,} filas")
