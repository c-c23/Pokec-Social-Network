"""
Módulo de Servicio de Inferencia y Datos (Backend para Frontend).

Carga los modelos entrenados y los Data Marts optimizados en Parquet/JSON
para responder a solicitudes de predicción en tiempo real, proyección de clusters
y suministro de métricas precomputadas para la interfaz de usuario.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib


class ServicioPokec:
    """Servicio centralizado de predicción y consulta de datos para Pokec."""

    def __init__(self, ruta_base: Path = None):
        if ruta_base is None:
            # Asumir ubicación relativa a este archivo
            self.root = Path(__file__).resolve().parents[1]
        else:
            self.root = Path(ruta_base).resolve()

        self.modelos_dir = self.root / "modelos"
        self.datos_dir = self.root / "notebooks" / "datos_preparados"

        self._modelo_sup = None
        self._modelo_clus = None
        self._explainer_data = None
        self._metricas_globales = None
        self._df_muestra = None

        self._cargar_recursos()

    def _cargar_recursos(self):
        """Carga perezosa/inicial de los artefactos persistidos."""
        # 1. Modelo supervisado HGB
        ruta_sup = self.modelos_dir / "modelo_hgb_red.joblib"
        if ruta_sup.is_file():
            self._modelo_sup = joblib.load(ruta_sup)
        else:
            raise FileNotFoundError(f"No se encontró el modelo supervisado: {ruta_sup}")

        # 2. Modelo no supervisado PCA + KMeans
        ruta_clus = self.modelos_dir / "modelo_pca_kmeans.joblib"
        if ruta_clus.is_file():
            self._modelo_clus = joblib.load(ruta_clus)
        else:
            raise FileNotFoundError(f"No se encontró el modelo de clustering: {ruta_clus}")

        # 3. Metadatos de explicabilidad SHAP
        ruta_shap = self.modelos_dir / "shap_explainer_data.joblib"
        if ruta_shap.is_file():
            self._explainer_data = joblib.load(ruta_shap)

        # 4. Métricas globales en JSON
        ruta_kpis = self.datos_dir / "dm_metricas_globales.json"
        if ruta_kpis.is_file():
            with open(ruta_kpis, "r", encoding="utf-8") as f:
                self._metricas_globales = json.load(f)

        # 5. Muestra en Parquet para visualizaciones
        ruta_parquet = self.datos_dir / "pokec_muestra_red_frontend.parquet"
        if ruta_parquet.is_file():
            self._df_muestra = pd.read_parquet(ruta_parquet)

    def obtener_kpis(self) -> dict:
        """Retorna las métricas globales precalculadas de la red y modelos."""
        return self._metricas_globales or {}

    def obtener_muestra(self, n: int = None, seed: int = 42) -> pd.DataFrame:
        """Retorna una submuestra del dataset procesado para visualizaciones."""
        if self._df_muestra is None:
            return pd.DataFrame()
        if n is not None and n < len(self._df_muestra):
            return self._df_muestra.sample(n=n, random_state=seed)
        return self._df_muestra.copy()

    def obtener_importancia_shap(self) -> pd.DataFrame:
        """Retorna el DataFrame con el ranking global de impacto de características."""
        if self._explainer_data and "df_importancia" in self._explainer_data:
            return self._explainer_data["df_importancia"].copy()
        return pd.DataFrame()

    def predecir_usuario(self, datos_usuario: dict) -> dict:
        """
        Ejecuta la predicción integral de un usuario:
        1. Estima su grupo etario y distribución de probabilidades.
        2. Proyecta su perfil en el espacio 2D de PCA.
        3. Asigna su cluster y arquetipo conductual.

        Parámetros esperados en datos_usuario:
            - completion_percentage (float, ej: 65.0)
            - height_cm (float, ej: 175.0)
            - weight_kg (float, ej: 72.0)
            - public (int: 0 o 1)
            - gender (int: 0=mujer, 1=hombre)
            - in_degree (int, ej: 20)
            - out_degree (int, ej: 25)
            - mutual_friends (int, ej: 10)
            - friends_mean_age (float, ej: 23.5)
        """
        h = float(datos_usuario.get("height_cm", 170.0))
        w = float(datos_usuario.get("weight_kg", 70.0))
        comp = float(datos_usuario.get("completion_percentage", 50.0))
        pub = int(datos_usuario.get("public", 1))
        gen = int(datos_usuario.get("gender", 1))

        in_deg = max(0, int(datos_usuario.get("in_degree", 5)))
        out_deg = max(0, int(datos_usuario.get("out_degree", 5)))
        tot_deg = in_deg + out_deg
        mut = max(0, int(datos_usuario.get("mutual_friends", 2)))
        f_age = float(datos_usuario.get("friends_mean_age", 25.0))

        # Cálculo de variables derivadas
        imc = round(w / ((h / 100) ** 2), 2) if h > 0 else 22.0
        in_log = round(float(np.log1p(in_deg)), 4)
        out_log = round(float(np.log1p(out_deg)), 4)
        recip = round(float((2.0 * mut) / max(tot_deg, 1)), 4)
        recip = min(1.0, max(0.0, recip))

        # -------------------------------------------------------------
        # 1. Inferencia del Grupo Etario (Supervisado)
        # -------------------------------------------------------------
        clf = self._modelo_sup["modelo"]
        features_sup = self._modelo_sup["features"]

        fila_sup = pd.DataFrame([{
            "completion_percentage": comp,
            "height_cm": h,
            "weight_kg": w,
            "IMC": imc,
            "public": pub,
            "gender": gen,
            "in_degree_log": in_log,
            "out_degree_log": out_log,
            "reciprocity_ratio": recip,
            "friends_mean_age": f_age
        }])[features_sup]

        clase_predicha = clf.predict(fila_sup)[0]
        probabilidades_arr = clf.predict_proba(fila_sup)[0]
        clases_modelo = list(clf.classes_)

        distribucion_probs = {
            c: round(float(p) * 100, 2)
            for c, p in zip(clases_modelo, probabilidades_arr)
        }

        # -------------------------------------------------------------
        # 2. Inferencia de PCA y Cluster (No Supervisado)
        # -------------------------------------------------------------
        scaler_clus = self._modelo_clus["scaler"]
        pca = self._modelo_clus["pca"]
        kmeans = self._modelo_clus["kmeans"]
        arquetipos = self._modelo_clus["arquetipos"]

        # Para el PCA se requiere una edad continua aproximada (usamos friends_mean_age como proxy si no se conoce)
        edad_proxy = float(datos_usuario.get("AGE", f_age))

        fila_clus = pd.DataFrame([{
            "AGE": edad_proxy,
            "height_cm": h,
            "weight_kg": w,
            "IMC": imc,
            "completion_percentage": comp,
            "gender": gen,
            "public": pub
        }])[self._modelo_clus["features"]]

        clus_scaled = scaler_clus.transform(fila_clus)
        coords_2d = pca.transform(clus_scaled)[0]
        cluster_id = int(kmeans.predict([coords_2d])[0])
        arquetipo_nombre = arquetipos.get(cluster_id, f"Cluster {cluster_id}")

        return {
            "grupo_etario_predicho": clase_predicha,
            "probabilidades_pct": distribucion_probs,
            "confianza_prediccion_pct": distribucion_probs[clase_predicha],
            "IMC_calculado": imc,
            "cluster_id": cluster_id,
            "arquetipo": arquetipo_nombre,
            "coordenadas_pca": {
                "PC1": round(float(coords_2d[0]), 3),
                "PC2": round(float(coords_2d[1]), 3)
            },
            "metricas_red_derivadas": {
                "in_degree_log": in_log,
                "out_degree_log": out_log,
                "reciprocity_ratio": recip
            }
        }


if __name__ == "__main__":
    # Prueba de humo del servicio
    print("Probando inicialización del ServicioPokec...")
    servicio = ServicioPokec()
    print("KPIs Globales:", servicio.obtener_kpis().keys())
    print("Muestra Parquet disponible:", len(servicio.obtener_muestra()), "filas.")

    print("\nEjecutando predicción de prueba para un usuario joven masculino:")
    resultado = servicio.predecir_usuario({
        "height_cm": 180,
        "weight_kg": 76,
        "completion_percentage": 75,
        "public": 1,
        "gender": 1,
        "in_degree": 45,
        "out_degree": 60,
        "mutual_friends": 25,
        "friends_mean_age": 21.5
    })
    print(json.dumps(resultado, indent=4, ensure_ascii=False))
