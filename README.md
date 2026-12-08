#  Pokec Social Network — Ciencia de Datos, Grafos y Explicabilidad

Proyecto desarrollado para la asignatura **Introducción a la Ciencia de los Datos** por **Cristian Camilo Galeano Largo**.

Este trabajo aplica de extremo a extremo el ciclo de vida de la Ciencia de Datos sobre el conjunto de datos de la red social eslovaca **Pokec** ([Stanford SNAP](https://snap.stanford.edu/data/soc-Pokec.html)): **1.632.803 perfiles de usuario** (59 atributos originales en eslovaco) y **30.622.564 relaciones dirigidas de amistad**.

---

##  Objetivos del Proyecto

1. **Auditoría de Calidad y Preprocesamiento (`taller1_parte1.qmd`):**
   - Inventario exhaustivo de los **59 atributos** originales en 13 dominios semánticos y diagnóstico de valores faltantes.
   - Detección de más de **540.000 perfiles con `AGE = 0`** como valores ausentes encubiertos y acotamiento de la cohorte al rango $[12, 59]$ años.
   - Extracción biométrica (`height_cm`, `weight_kg`) desde texto libre (`body`), filtrado de valores atípicos fisiológicos y cálculo del **Índice de Masa Corporal (IMC)**.
   - Normalización léxica jerárquica con expresiones regulares en idioma eslovaco para `relation_to_smoking` y `relation_to_alcohol`, además de generación de *embeddings* semánticos densos de 384 dimensiones con `SentenceTransformer`.

2. **Modelado Supervisado Tabular y Multimodal (`taller1_parte2.qmd`):**
   - Clasificación del grupo etario (`Adolescencia`, `Adultos jóvenes`, `Adultos`, `Adultos de mayor edad`) sobre **431.004 perfiles** completos (partición estratificada 80/20).
   - Comparación entre Regresión Logística base, Regresión Logística balanceada + IMC, modelo multimodal con *embeddings* textuales (**795 características** re-estandarizadas) y `HistGradientBoostingClassifier` ($F_1\text{ macro} = 0{,}4773$).

3. **Reducción de Dimensionalidad y Clustering (`taller1_parte3.qmd`):**
   - **PCA** sobre 7 variables biométricas y de plataforma estandarizadas (`PC1`–`PC3` retienen el **73,71 %** de la varianza total).
   - Segmentación con **K-Means ($k = 3$)** validada mediante el Método del Codo, **Coeficiente de Silueta (`0.355`)** e índice **Calinski-Harabasz (`5,559.107`)**, identificando 3 arquetipos:
     - **Cluster 0 (`44,73 %`):** Perfiles jóvenes con predominio femenino (`84,17 %` mujeres, edad media `21,84` años, IMC `19,14`).
     - **Cluster 1 (`32,80 %`):** Perfiles masculinos con alta exposición pública (`96,58 %` hombres, `98,45 %` públicos, edad media `25,14` años).
     - **Cluster 2 (`22,47 %`):** Perfiles de mayor edad y privacidad (`30,55` años, `84,77 %` cuentas privadas).

4. **Análisis de Redes (SNA), *Feature Engineering* de Grafos y Explicabilidad SHAP (`redes2.qmd`):**
   - Cálculo vectorizado sobre las **30,62M de aristas**: grados (`in_degree`, `out_degree`), **8.320.600 aristas mutuas** (`54,34 %` de reciprocidad global) y coeficiente de agrupamiento local sobre matriz dispersa CSR.
   - Evidencia empírica de **homofilia etaria** (Asortatividad de Newman **$r = 0{,}5829$**) y homofilia en hábitos de consumo ($\chi^2$).
   - Incorporación de `friends_mean_age` y métricas topológicas al clasificador `HistGradientBoostingClassifier`, elevando el rendimiento hasta **$F_1\text{ macro} = 0{,}6899$** (**Accuracy = `72,40 %`** sobre `386.923` perfiles completos).
   - Interpretabilidad mediante **SHAP (`TreeExplainer`)**, demostrando que `friends_mean_age` (`1,3934`) es la variable más determinante del modelo.

---

##  Dashboard Interactivo (`app.py`)

El proyecto incluye una aplicación web desarrollada en **Streamlit + Plotly** diseñada bajo una arquitectura ligera desacoplada (Data Marts en `.parquet`/`.json` y modelos serializados en `.joblib`), organizada en **3 pestañas principales**:

1. **` 1. Exploración`:** Matriz interactiva deslizable de 20 perfiles crudos aleatorios (59 columnas), diccionario de variables, gráfico de valores faltantes, sub-pestañas de preprocesamiento, matriz de correlaciones de Pearson y comparativa de clasificación tabular + *embeddings*.
2. **`🧬 2. Clusters y PCA`:** Tabla de autovalores y *Scree Plot*, mapa de calor de cargas factoriales (*loadings*), proyecciones 2D por género y edad, curva del codo + validación geométrica, y visualización final de los 3 arquetipos con centroides.
3. **` 3. Comparativa y Explicabilidad (SHAP)`:** Estudio de ablación controlada (tabular vs. topología vs. vecindario social) y ranking global de importancia según valores SHAP.

---

##  Estructura del Repositorio

```text
Proyecto_Pokec/
├── app.py                                      # Aplicación principal de Streamlit
├── requirements.txt                            # Dependencias ligeras para despliegue web
├── requirements-research.txt                   # Dependencias completas (notebooks, NLP, SHAP, PyTorch)
├── modelos/
│   ├── modelo_hgb_red.joblib                   # Clasificador HistGradientBoosting entrenado con red
│   ├── modelo_pca_kmeans.joblib                # Pipeline StandardScaler + PCA + KMeans
│   └── shap_explainer_data.joblib              # Ranking global de importancia SHAP
├── notebooks/
│   ├── taller1_parte1.qmd                      # EDA, calidad, biometría, NLP y embeddings
│   ├── taller1_parte2.qmd                      # Modelado supervisado tabular y multimodal
│   ├── taller1_parte3.qmd                      # PCA y Clustering K-Means
│   ├── redes.qmd                               # Versión inicial de análisis de redes
│   ├── redes2.qmd                              # Análisis de redes, homofilia y feature engineering
│   └── datos_preparados/
│       ├── pokec_muestra_red_frontend.parquet  # Muestra estratificada (50.000 perfiles, 1.35 MB)
│       ├── pokec_muestra_cruda_1000.parquet    # Muestra cruda para tabla deslizable (1.000 perfiles, 0.54 MB)
│       └── dm_metricas_globales.json           # KPIs precalculados del grafo y modelos
├── reports/
│   ├── inventario_perfiles.csv                 # Inventario de las 59 columnas originales
│   ├── shap_importancia_global.png             # Gráfica global de importancia SHAP
│   └── ...                                     # Tablas y reportes de auditoría de datos
└── scripts/
    ├── 01_inspeccionar_datos.py ... 18_pruebas_unitarias_alcohol.py
    ├── 14_ejecutar_extraccion_y_modelos.py     # Pipeline integral de red, modelos, SHAP y Data Marts
    └── servicio_modelo.py                      # Capa de servicio e inferencia desacoplada
```

> **Nota sobre los datos originales:** Los archivos crudos y procesados completos (`data/raw/*`, `data/processed/*`, `pokec_preparado.pkl` y `notebooks/embeddings_pokec/`) superan el límite de almacenamiento de GitHub y están excluidos mediante `.gitignore`. El dashboard funciona de forma autónoma con los artefactos compactos incluidos en el repositorio. Si deseas reproducir los cuadernos completos desde cero, descarga los archivos originales desde [Stanford SNAP Pokec](https://snap.stanford.edu/data/soc-Pokec.html) y colócalos en `data/raw/`.

---

##  Instalación y Ejecución Local

### 1. Ejecutar el Dashboard (Modo Ligero / Producción)

```bash
# Clonar el repositorio
git clone <URL_DE_TU_REPOSITORIO>
cd Proyecto_Pokec

# Crear y activar entorno virtual (recomendado Python 3.10)
python -m venv .venv
# En Windows:
.venv\Scripts\activate
# En Linux/macOS:
# source .venv/bin/activate

# Instalar dependencias de la aplicación
pip install -r requirements.txt

# Iniciar el dashboard
streamlit run app.py
```

### 2. Reproducir los Cuadernos Quarto y Entrenamiento Completo

Si cuentas con los archivos completos de Pokec en `data/raw/` y deseas re-ejecutar el procesamiento de texto, *embeddings*, grafos o entrenamiento:

```bash
pip install -r requirements-research.txt
python scripts/14_ejecutar_extraccion_y_modelos.py
```

---

##  Tecnologías Utilizadas

* **Procesamiento y Álgebra Dispersa:** `pandas`, `numpy`, `scipy.sparse`, `pyarrow`
* **Machine Learning y Explicabilidad:** `scikit-learn` (`HistGradientBoostingClassifier`, `PCA`, `KMeans`, `LogisticRegression`), `shap`, `joblib`
* **NLP y Embeddings:** `sentence-transformers`, `torch`
* **Visualización y Web App:** `streamlit`, `plotly`, `matplotlib`, `seaborn`, **Quarto**
