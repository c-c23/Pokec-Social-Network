"""
Script 14: Ejecución integral del pipeline de Análisis de Redes,
Modelado Predictivo, Explicabilidad (SHAP) y Persistencia de Artefactos.

Genera los modelos serializados y los Data Marts optimizados en Parquet/JSON
para el servicio de predicción y el futuro frontend.
"""

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

# -------------------------------------------------------------------------
# 1. Configuración de Rutas y Semilla
# -------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
NOTEBOOKS_DATA = ROOT / "notebooks" / "datos_preparados"
MODELOS_DIR = ROOT / "modelos"
REPORTS_DIR = ROOT / "reports"

MODELOS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOKS_DATA.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
np.random.seed(SEMILLA)

print("=" * 70)
print("INICIO DEL PIPELINE DE REDES, MODELOS Y ARTEFACTOS")
print("=" * 70)

# -------------------------------------------------------------------------
# 2. Carga de Datos
# -------------------------------------------------------------------------
ruta_pkl = NOTEBOOKS_DATA / "pokec_preparado.pkl"
ruta_rel = DATA_PROCESSED / "relationships.csv.gz"

if not ruta_pkl.is_file():
    raise FileNotFoundError(f"No se encontró: {ruta_pkl}")
if not ruta_rel.is_file():
    raise FileNotFoundError(f"No se encontró: {ruta_rel}")

t0 = time.time()
print(f"\n1. Cargando perfiles desde {ruta_pkl.name}...")
df_perfiles = pd.read_pickle(ruta_pkl)
df_perfiles.index = df_perfiles.index.astype(int)
df_perfiles.index.name = "user_id"
n_perfiles = len(df_perfiles)
print(f"   Perfiles cargados: {n_perfiles:,} en {time.time()-t0:.2f} s")

t0 = time.time()
print(f"\n2. Cargando relaciones desde {ruta_rel.name}...")
df_rel = pd.read_csv(
    ruta_rel,
    compression="gzip",
    dtype={"source_id": "int32", "target_id": "int32"}
)
n_rel = len(df_rel)
print(f"   Relaciones cargadas: {n_rel:,} aristas en {time.time()-t0:.2f} s")

# -------------------------------------------------------------------------
# 3. Extracción de Métricas de Red Vectorizadas
# -------------------------------------------------------------------------
print("\n3. Calculando métricas topológicas de red...")
t0 = time.time()
sources = df_rel["source_id"].to_numpy()
targets = df_rel["target_id"].to_numpy()

max_id = max(int(df_perfiles.index.max()), int(sources.max()), int(targets.max()))
idx_p = df_perfiles.index.to_numpy()

# 3.1 Grados in y out
in_deg_arr = np.bincount(targets, minlength=max_id + 1).astype(np.int32)
out_deg_arr = np.bincount(sources, minlength=max_id + 1).astype(np.int32)

df_perfiles["in_degree"] = in_deg_arr[idx_p]
df_perfiles["out_degree"] = out_deg_arr[idx_p]
df_perfiles["total_degree"] = df_perfiles["in_degree"] + df_perfiles["out_degree"]
df_perfiles["in_degree_log"] = np.log1p(df_perfiles["in_degree"]).round(4)
df_perfiles["out_degree_log"] = np.log1p(df_perfiles["out_degree"]).round(4)

den = np.maximum(df_perfiles["total_degree"].to_numpy(), 1)
df_perfiles["popularity_ratio"] = (df_perfiles["in_degree"] / den).round(4)

# 3.2 Reciprocidad (aristas mutuas)
mask_noself = sources != targets
s_clean = sources[mask_noself]
t_clean = targets[mask_noself]

u_min = np.minimum(s_clean, t_clean).astype(np.int64)
u_max = np.maximum(s_clean, t_clean).astype(np.int64)
codes = (u_min << 32) | u_max

sorted_codes = np.sort(codes)
is_dup = sorted_codes[:-1] == sorted_codes[1:]
num_mutuas = int(np.sum(is_dup))

mutual_codes = sorted_codes[:-1][is_dup]
m_u = (mutual_codes >> 32).astype(np.int32)
m_v = (mutual_codes & 0xFFFFFFFF).astype(np.int32)
nodes_m = np.concatenate([m_u, m_v])
mut_deg = np.bincount(nodes_m, minlength=max_id + 1).astype(np.int32)

df_perfiles["mutual_friends"] = mut_deg[idx_p]
df_perfiles["reciprocity_ratio"] = (
    (2.0 * df_perfiles["mutual_friends"]) / np.maximum(df_perfiles["total_degree"], 1)
).clip(0.0, 1.0).round(4)

# 3.3 Vecindario Social: Edad promedio de amigos (source -> target)
edades_raw = df_perfiles["AGE"].fillna(0).to_numpy(dtype=np.float32)
edad_arr = np.zeros(max_id + 1, dtype=np.float32)
edad_arr[idx_p] = edades_raw

edad_target = edad_arr[targets]
val_t = edad_target > 0
s_val = sources[val_t]
a_val = edad_target[val_t]

sum_age = np.bincount(s_val, weights=a_val, minlength=max_id + 1)
cnt_age = np.bincount(s_val, minlength=max_id + 1)

f_mean_age = np.full(max_id + 1, np.nan, dtype=np.float32)
has_fr = cnt_age > 0
f_mean_age[has_fr] = sum_age[has_fr] / cnt_age[has_fr]

df_perfiles["friends_mean_age"] = f_mean_age[idx_p].round(2)
df_perfiles["friends_known_age_count"] = cnt_age[idx_p]

print(f"   Métricas de red extraídas en {time.time()-t0:.2f} s")
print(f"   Total de aristas mutuas: {num_mutuas:,} pares")
print(f"   Perfiles con amigos de edad conocida: {df_perfiles['friends_mean_age'].notna().sum():,}")

# -------------------------------------------------------------------------
# 4. Tratamiento Biométrico e IMC
# -------------------------------------------------------------------------
print("\n4. Normalizando variables biométricas e IMC...")
rango_estatura = (100, 250)
rango_peso = (25, 350)
df_perfiles.loc[~df_perfiles["height_cm"].between(*rango_estatura), "height_cm"] = np.nan
df_perfiles.loc[~df_perfiles["weight_kg"].between(*rango_peso), "weight_kg"] = np.nan
df_perfiles["IMC"] = df_perfiles["weight_kg"] / ((df_perfiles["height_cm"] / 100) ** 2)
df_perfiles.loc[~df_perfiles["IMC"].between(10, 60), "IMC"] = np.nan

# -------------------------------------------------------------------------
# 5. Aprendizaje No Supervisado: PCA y K-Means (Modelo de Arquetipos)
# -------------------------------------------------------------------------
print("\n5. Entrenando modelos no supervisados (PCA + K-Means)...")
vars_clustering = ["AGE", "height_cm", "weight_kg", "IMC", "completion_percentage", "gender", "public"]
mask_clus = df_perfiles[vars_clustering].notna().all(axis=1) & df_perfiles["AGE"].between(12, 59)

df_clus = df_perfiles.loc[mask_clus, vars_clustering].copy()

# Muestra de entrenamiento para agilidad y estabilidad
n_sample_clus = min(150_000, len(df_clus))
df_clus_train = df_clus.sample(n=n_sample_clus, random_state=SEMILLA)

scaler_clus = StandardScaler()
X_clus_scaled = scaler_clus.fit_transform(df_clus_train)

pca = PCA(n_components=2, random_state=SEMILLA)
X_pca = pca.fit_transform(X_clus_scaled)

kmeans = KMeans(n_clusters=3, random_state=SEMILLA, n_init=10)
kmeans.fit(X_pca)

# Nombres interpretativos de arquetipos obtenidos en Parte 3
arquetipos = {
    0: "Cluster 0: Mujeres jóvenes sociables",
    1: "Cluster 1: Hombres jóvenes expuestos (Público/IMC)",
    2: "Cluster 2: Adultos reservados (Privado/Mayor edad)"
}

# Asignar coordenadas PCA y cluster a los perfiles analizados
X_all_scaled = scaler_clus.transform(df_clus)
coords_pca = pca.transform(X_all_scaled)
df_perfiles.loc[df_clus.index, "PC1"] = coords_pca[:, 0].round(3)
df_perfiles.loc[df_clus.index, "PC2"] = coords_pca[:, 1].round(3)
df_perfiles.loc[df_clus.index, "cluster"] = kmeans.predict(coords_pca)
df_perfiles.loc[df_clus.index, "arquetipo"] = df_perfiles.loc[df_clus.index, "cluster"].map(arquetipos)

print("   PCA varianza explicada:", np.round(pca.explained_variance_ratio_ * 100, 2), "%")

# -------------------------------------------------------------------------
# 6. Modelado Supervisado: HistGradientBoosting con Variables de Red
# -------------------------------------------------------------------------
print("\n6. Entrenando modelo supervisado enriquecido con red...")
vars_red_completa = [
    "completion_percentage", "height_cm", "weight_kg", "IMC", "public", "gender",
    "in_degree_log", "out_degree_log", "reciprocity_ratio", "friends_mean_age"
]

mascara_edad = df_perfiles["AGE"].notna() & df_perfiles["AGE"].between(12, 59)
mascara_sup = df_perfiles[vars_red_completa].notna().all(axis=1) & mascara_edad

df_sup = df_perfiles.loc[mascara_sup, vars_red_completa + ["age_group"]].copy()
print(f"   Población de entrenamiento supervisado: {len(df_sup):,} casos completos")

X_train, X_test, y_train, y_test = train_test_split(
    df_sup[vars_red_completa],
    df_sup["age_group"],
    test_size=0.20,
    random_state=SEMILLA,
    stratify=df_sup["age_group"]
)

clf_hgb = HistGradientBoostingClassifier(
    class_weight="balanced",
    random_state=SEMILLA,
    max_iter=150
)
clf_hgb.fit(X_train, y_train)
y_pred = clf_hgb.predict(X_test)

f1_macro = f1_score(y_test, y_pred, average="macro")
acc = accuracy_score(y_test, y_pred)
rep_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

print(f"   Modelo entrenado. Accuracy: {acc:.4f} | F1 Macro: {f1_macro:.4f}")

# -------------------------------------------------------------------------
# 7. Explicabilidad con SHAP (XAI)
# -------------------------------------------------------------------------
print("\n7. Calculando explicabilidad con SHAP (TreeExplainer)...")
t0 = time.time()
explainer = shap.TreeExplainer(clf_hgb)

# Muestra de prueba representativa de 1.500 casos para graficar SHAP
n_shap = min(1500, len(X_test))
X_shap = X_test.sample(n=n_shap, random_state=SEMILLA)
shap_values = explainer.shap_values(X_shap)

print(f"   Valores SHAP calculados en {time.time()-t0:.2f} s")

# Guardar figura de importancia global SHAP
etiquetas_clases = list(clf_hgb.classes_)

plt.figure(figsize=(10, 6))
# Para clasificación multiclase, shap_values tiene forma (n_samples, n_features, n_classes)
if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    # Media absoluta sobre todas las clases
    importancias_globales = np.mean(np.abs(shap_values), axis=(0, 2))
elif isinstance(shap_values, list):
    importancias_globales = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
else:
    importancias_globales = np.abs(shap_values).mean(axis=0)

df_imp = pd.DataFrame({
    "Característica": vars_red_completa,
    "Impacto Medio SHAP (|val|)": importancias_globales
}).sort_values("Impacto Medio SHAP (|val|)", ascending=False)

sns.barplot(data=df_imp, x="Impacto Medio SHAP (|val|)", y="Característica", palette="viridis")
plt.title("Importancia Global de Características según SHAP (Impacto en Predicción)", fontsize=13)
plt.tight_layout()
ruta_fig_shap = REPORTS_DIR / "shap_importancia_global.png"
plt.savefig(ruta_fig_shap, dpi=200)
plt.close()
print(f"   Gráfico SHAP guardado en: {ruta_fig_shap.resolve()}")

# -------------------------------------------------------------------------
# 8. Persistencia de Modelos (.joblib)
# -------------------------------------------------------------------------
print("\n8. Serializando modelos en carpeta 'modelos/'...")
ruta_mod_hgb = MODELOS_DIR / "modelo_hgb_red.joblib"
joblib.dump({
    "modelo": clf_hgb,
    "features": vars_red_completa,
    "classes": etiquetas_clases,
    "f1_macro": f1_macro,
    "accuracy": acc,
    "report": rep_dict,
    "semilla": SEMILLA
}, ruta_mod_hgb)
print(f"   Guardado: {ruta_mod_hgb.resolve()}")

ruta_mod_clus = MODELOS_DIR / "modelo_pca_kmeans.joblib"
joblib.dump({
    "scaler": scaler_clus,
    "pca": pca,
    "kmeans": kmeans,
    "features": vars_clustering,
    "arquetipos": arquetipos,
    "semilla": SEMILLA
}, ruta_mod_clus)
print(f"   Guardado: {ruta_mod_clus.resolve()}")

ruta_mod_shap = MODELOS_DIR / "shap_explainer_data.joblib"
joblib.dump({
    "features": vars_red_completa,
    "df_importancia": df_imp,
    "classes": etiquetas_clases
}, ruta_mod_shap)
print(f"   Guardado: {ruta_mod_shap.resolve()}")

# -------------------------------------------------------------------------
# 9. Creación de Data Marts para Frontend (.parquet y .json)
# -------------------------------------------------------------------------
print("\n9. Generando Data Marts compactos para el Frontend...")
# Muestra representativa de 50.000 usuarios con todas las variables requeridas
cols_export = [
    "AGE", "age_group", "gender", "public", "completion_percentage",
    "height_cm", "weight_kg", "IMC", "smoking_category", "alcohol_category",
    "in_degree", "out_degree", "total_degree", "popularity_ratio",
    "reciprocity_ratio", "mutual_friends", "friends_mean_age", "friends_known_age_count",
    "in_degree_log", "out_degree_log", "PC1", "PC2", "cluster", "arquetipo"
]
cols_existentes = [c for c in cols_export if c in df_perfiles.columns]

# Muestra estratificada por age_group donde los datos estén listos
df_export_candidatos = df_perfiles.loc[df_perfiles["age_group"].notna(), cols_existentes]
n_sample_fe = min(50_000, len(df_export_candidatos))
df_frontend = df_export_candidatos.sample(n=n_sample_fe, random_state=SEMILLA)

ruta_parquet = NOTEBOOKS_DATA / "pokec_muestra_red_frontend.parquet"
df_frontend.to_parquet(ruta_parquet, index=True)
print(f"   Parquet guardado ({len(df_frontend):,} filas): {ruta_parquet.resolve()} ({ruta_parquet.stat().st_size / 1024**2:.2f} MB)")

# Muestra compacta de 1.000 perfiles crudos para la tabla deslizable del frontend
ruta_crudo_csv = DATA_PROCESSED / "profiles.csv.gz"
if ruta_crudo_csv.is_file():
    df_crudo_1000 = pd.read_csv(ruta_crudo_csv, compression="gzip", nrows=1000, low_memory=False)
    for col in df_crudo_1000.select_dtypes(include=["object"]).columns:
        df_crudo_1000[col] = df_crudo_1000[col].astype("string")
    ruta_crudo_parquet = NOTEBOOKS_DATA / "pokec_muestra_cruda_1000.parquet"
    df_crudo_1000.to_parquet(ruta_crudo_parquet, index=False)
    print(f"   Muestra cruda Parquet guardada ({len(df_crudo_1000):,} filas): {ruta_crudo_parquet.resolve()} ({ruta_crudo_parquet.stat().st_size / 1024:.2f} KB)")

# Métricas globales resumidas en JSON
metricas_globales = {
    "total_usuarios": n_perfiles,
    "total_relaciones": n_rel,
    "total_aristas_mutuas": num_mutuas,
    "tasa_reciprocidad_global_pct": round((2 * num_mutuas / n_rel) * 100, 2),
    "f1_macro_linea_base_tabular": 0.4683,
    "f1_macro_modelo_red": round(f1_macro, 4),
    "accuracy_modelo_red": round(acc, 4),
    "mejora_f1_pct": round((f1_macro - 0.4683) * 100, 2),
    "varianza_pca_2d_pct": round(float(np.sum(pca.explained_variance_ratio_)) * 100, 2),
    "clases_objetivo": etiquetas_clases,
    "arquetipos_clusters": arquetipos,
    "top_features_shap": df_imp.to_dict(orient="records")
}

ruta_json = NOTEBOOKS_DATA / "dm_metricas_globales.json"
with open(ruta_json, "w", encoding="utf-8") as f:
    json.dump(metricas_globales, f, indent=4, ensure_ascii=False)
print(f"   Métricas JSON guardadas: {ruta_json.resolve()}")

print("\n" + "=" * 70)
print("PIPELINE COMPLETADO EXITOSAMENTE.")
print("=" * 70)
