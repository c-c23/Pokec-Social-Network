
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "profiles_features.csv.gz"

columns = [
    "AGE",
    "AGE_clean",
    "gender_clean",
    "height_cm",
    "weight_kg",
    "registration_year",
    "registration_month",
    "days_between_registration_and_login",
    "login_before_registration",
    "smoking_category",
    "alcohol_category",
]

numeric_columns = [
    "AGE",
    "AGE_clean",
    "gender_clean",
    "height_cm",
    "weight_kg",
    "registration_year",
    "registration_month",
    "days_between_registration_and_login",
]

total_rows = 0
non_null = {col: 0 for col in numeric_columns}
smoking_counts = {}
alcohol_counts = {}
login_before_registration = 0
ages_over_110 = 0
negative_ages = 0
age_zero = 0

for chunk in pd.read_csv(
    INPUT_PATH,
    compression="gzip",
    usecols=columns,
    chunksize=100_000,
):
    total_rows += len(chunk)

    for col in numeric_columns:
        non_null[col] += int(chunk[col].notna().sum())

    smoking = chunk["smoking_category"].value_counts(dropna=False)
    for category, count in smoking.items():
        smoking_counts[str(category)] = (
            smoking_counts.get(str(category), 0) + int(count)
        )

    alcohol = chunk["alcohol_category"].value_counts(dropna=False)
    for category, count in alcohol.items():
        alcohol_counts[str(category)] = (
            alcohol_counts.get(str(category), 0) + int(count)
        )

    login_before_registration += int(
        chunk["login_before_registration"].fillna(False).sum()
    )

    ages_over_110 += int((chunk["AGE_clean"] > 110).sum())
    negative_ages += int((chunk["AGE"] < 0).sum())
    age_zero += int((chunk["AGE"] == 0).sum())

print(f"Total de perfiles: {total_rows:,}")

print("\nValores no nulos:")
for col, count in non_null.items():
    print(f"{col}: {count:,} ({count / total_rows:.2%})")

print("\nCategorías de tabaco:")
for category, count in sorted(
    smoking_counts.items(), key=lambda item: -item[1]
):
    print(f"{category}: {count:,} ({count / total_rows:.2%})")

print("\nCategorías de alcohol:")
for category, count in sorted(
    alcohol_counts.items(), key=lambda item: -item[1]
):
    print(f"{category}: {count:,} ({count / total_rows:.2%})")

print("\nControles adicionales:")
print(f"AGE igual a cero: {age_zero:,}")
print(f"AGE negativo: {negative_ages:,}")
print(f"AGE_clean mayor de 110: {ages_over_110:,}")
print(
    "Inicio de sesión anterior al registro: "
    f"{login_before_registration:,}"
)
