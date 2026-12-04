"""
=============================================================================
Pokec Social Network - Dashboard
Asignatura: Introducción a la Ciencia de los Datos
Autor: Cristian Camilo Galeano
=============================================================================
"""

import sys
from pathlib import Path

# Asegurar importación del backend
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans

from scripts.servicio_modelo import ServicioPokec

# -----------------------------------------------------------------------------
# Configuración Global de la Página
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pokec Social Network",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        padding: 1.1rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.82rem;
        color: #64748B;
        text-transform: uppercase;
        font-weight: 600;
    }
    .badge-archetype {
        background: #EEF2FF;
        color: #4338CA;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1E293B;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.4rem;
    }
    .info-box {
        background: #F0FDF4;
        border-left: 4px solid #22C55E;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        font-size: 0.92rem;
        color: #166534;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Carga de Recursos en Caché
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Iniciando servicio de datos y modelos...")
def inicializar_servicio():
    return ServicioPokec(ruta_base=ROOT_DIR)


@st.cache_data(show_spinner="Cargando muestra analítica optimizada...")
def cargar_muestra_datos(_servicio, n=30000):
    return _servicio.obtener_muestra(n=n)


@st.cache_data(show_spinner="Cargando perfiles crudos para la tabla deslizable...")
def cargar_muestra_cruda_perfiles():
    ruta_parquet = ROOT_DIR / "notebooks" / "datos_preparados" / "pokec_muestra_cruda_1000.parquet"
    if ruta_parquet.is_file():
        return pd.read_parquet(ruta_parquet)

    ruta_csv = ROOT_DIR / "data" / "processed" / "profiles.csv.gz"
    if ruta_csv.is_file():
        # Respaldo local si el parquet compacto aún no ha sido generado
        return pd.read_csv(ruta_csv, compression="gzip", nrows=1000)
    return pd.DataFrame()


@st.cache_data(show_spinner="Cargando inventario de variables...")
def cargar_inventario_variables():
    ruta = ROOT_DIR / "reports" / "inventario_perfiles.csv"
    if ruta.is_file():
        return pd.read_csv(ruta)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def calcular_curva_codo(_df):
    vars_clus = ["AGE", "height_cm", "weight_kg", "IMC", "completion_percentage", "gender", "public"]
    df_c = _df[vars_clus].dropna()
    X_esc = StandardScaler().fit_transform(df_c)
    X_pca3 = PCA(n_components=3, random_state=42).fit_transform(X_esc)
    filas = []
    for k in range(2, 8):
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=2048, n_init=3)
        km.fit(X_pca3)
        filas.append({"k": k, "Inercia (WCSS)": float(km.inertia_)})
    return pd.DataFrame(filas)


servicio = inicializar_servicio()
kpis = servicio.obtener_kpis()
df_muestra = cargar_muestra_datos(servicio)
df_crudo_1000 = cargar_muestra_cruda_perfiles()
df_inventario = cargar_inventario_variables()

# Estado de sesión para la semilla aleatoria de la tabla de perfiles
if "seed_tabla_cruda" not in st.session_state:
    st.session_state["seed_tabla_cruda"] = 42

# -----------------------------------------------------------------------------
# Encabezado Principal y Barra Lateral
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header"> Pokec Social Network — Data Science Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">'
    '<b>Descripción:</b> Pokec es una red social y plataforma de chat de Eslovaquia que ha reunido a más de 1,6 millones de usuarios'
    '| <b>Dataset:</b> Stanford SNAP Pokec (Eslovaquia) | <b>Autor:</b> Cristian Camilo Galeano Largo'
    '</div>',
    unsafe_allow_html=True
)

# Barra lateral informativa
with st.sidebar:
    st.image("https://snap.stanford.edu/images/snap_logo.png", width=140)
    st.markdown("###  Resumen")
    st.markdown(f"""
    - **Cantidad de Usuarios:** `{kpis.get('total_usuarios', 1632803):,}`
    - **Cantidad de Características:** `{kpis.get('total_caracteristicas', 59):,}`
    - **Aristas (Relaciones):** `{kpis.get('total_relaciones', 30622564):,}`
    - **Aristas Mutuas:** `{kpis.get('total_aristas_mutuas', 8320600):,}`
    - **Reciprocidad Global:** `{kpis.get('tasa_reciprocidad_global_pct', 54.34)} %`
    - **Asortatividad Edad ($r$):** `0.5829` (Muy alta)
    """)
    st.markdown("---")
    st.markdown("###  Rendimiento del Modelo")
    st.metric(
        label="F1 Macro con Red",
        value=f"{kpis.get('f1_macro_modelo_red', 0.6899):.4f}",
        delta=f"+{kpis.get('mejora_f1_pct', 22.16)}% vs Tabular"
    )
    st.metric(
        label="Accuracy Global",
        value=f"{kpis.get('accuracy_modelo_red', 0.7240)*100:.1f} %"
    )
    st.markdown("---")
    st.caption("Introducción a la Ciencia de los Datos © 2026")


# -----------------------------------------------------------------------------
# Estructura de Pestañas
# -----------------------------------------------------------------------------
tab_eda, tab_clusters, tab_modelos = st.tabs([
    "📊 1. Exploración",
    "🧬 2. Clusters y PCA ",
    "📈 3. Comparativa y Explicabilidad (SHAP)"
])


# =============================================================================
# PESTAÑA 1: EXPLORACIÓN Y DEMOGRAFÍA (EXPANDIDA Y PEDAGÓGICA)
# =============================================================================
with tab_eda:
    st.markdown("### Análisis Exploratorio de Datos y Preprocesamiento ")
    st.markdown(
        "Esta sección se basa en el trabajo desarrollado en **Taller 1 (Partes 1 y 2)**: "
        "la revision estructural del dataset original, la inspección de registros en eslovaco, el inventario de las 59 variables, "
        "el tratamiento de valores atípicos y ausencias, y el tratamiento de características biométricas."
    )

    # -------------------------------------------------------------------------
    # SUBSECCIÓN 1.1: MATRIZ DESLIZABLE DE 20 PERFILES ALEATORIOS
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title">📋 1. Muestra de Datos Originales (Matriz de 20 Perfiles)</div>', unsafe_allow_html=True)
    st.markdown(
        "A continuación se presenta una tabla "
        "con **20 perfiles seleccionados aleatoriamente**. Cada fila conserva los atributos textuales originales en idioma eslovaco, "
        "delimitadores tabulares y representaciones de valores nulos marcados como None."
    )

    # Controles de la tabla
    col_t1, col_t2 = st.columns([1.2, 3])
    with col_t1:
        if st.button("🎲 Cargar otros 20 perfiles aleatorios", use_container_width=True):
            st.session_state["seed_tabla_cruda"] = int(np.random.randint(1, 10000))

    if not df_crudo_1000.empty:
        df_20 = df_crudo_1000.sample(n=20, random_state=st.session_state["seed_tabla_cruda"]).copy()

        with col_t2:
            cols_disponibles = list(df_20.columns)
            cols_seleccionadas = st.multiselect(
                "Filtrar columnas visibles (deje vacío para ver las 59 columnas completas):",
                options=cols_disponibles,
                default=[]
            )

        columnas_a_mostrar = cols_seleccionadas if cols_seleccionadas else cols_disponibles

        # Tabla deslizable
        st.dataframe(
            df_20[columnas_a_mostrar],
            use_container_width=True,
            height=340
        )
        st.caption(f"Mostrando 20 perfiles × {len(columnas_a_mostrar)} columnas.")
    else:
        st.warning("No se pudo cargar la muestra cruda de profiles.csv.gz.")

    # -------------------------------------------------------------------------
    # SUBSECCIÓN 1.2: DICCIONARIO Y CATEGORIZACIÓN DE LAS 59 COLUMNAS
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title">2. Diccionario de atributos (59 Variables)</div>', unsafe_allow_html=True)
    st.markdown(
        "El dataset original de Pokec describe cada perfil del usuario mediante **59 atributos** "
        "que abarcan desde metadatos hasta preguntas abiertas sobre afectividad, consumo y ocio. "
        "En el Taller 1 estos atributos fueron agrupados en 13 categorías:"
    )

    with st.expander(" Ver la clasificación completa de los 59 atributos en las 13 categorías", expanded=False):
        dict_atributos = [
            {"Categoría Semántica": "1. Identificación y metadatos", "Atributos": "user_id, public, completion_percentage", "Descripción": "Identificadores, privacidad y avance de completitud."},
            {"Categoría Semántica": "2. Ubicación geográfica", "Atributos": "region", "Descripción": "Región y localidad administrativa en Eslovaquia."},
            {"Categoría Semántica": "3. Actividad y antigüedad", "Atributos": "last_login, registration", "Descripción": "Marcas temporales de registro y última conexión."},
            {"Categoría Semántica": "4. Demografía", "Atributos": "gender, AGE, marital_status, children, relation_to_children", "Descripción": "Género, edad cronológica, estado civil y paternidad."},
            {"Categoría Semántica": "5. Apariencia física", "Atributos": "body, body_type, my_eyesight, eye_color, hair_color, hair_type", "Descripción": "Medidas corporales en texto libre, fisonomía y cabello."},
            {"Categoría Semántica": "6. Educación y ocupación", "Atributos": "completed_level_of_education, education, profession, I_am_working_in_field", "Descripción": "Nivel formativo alcanzado, profesión y sector laboral."},
            {"Categoría Semántica": "7. Preferencias personales y estilo", "Atributos": "favourite_color, pets, life_style, hobbies, hobbies_interests", "Descripción": "Colores predilectos, mascotas y pasatiempos generales."},
            {"Categoría Semántica": "8. Relaciones y valores personales", "Atributos": "relationships, love_is_for_me, my_partner_should_be, relation_to_casual_sex, sign_in_zodiac", "Descripción": "Expectativas de pareja, concepto de amor, sexo casual y signo zodiacal."},
            {"Categoría Semántica": "9. Hábitos y consumo", "Atributos": "relation_to_smoking, relation_to_alcohol, I_most_enjoy_good_food, I_like_specialties_from_kitchen", "Descripción": "Consumo de tabaco y alcohol en texto libre eslovaco, gastronomía."},
            {"Categoría Semántica": "10. Cultura y entretenimiento", "Atributos": "I_like_movies, I_like_watching_movie, I_like_music, I_mostly_like_listening_to_music, I_like_books, art_culture, movies, music, fun, the_idea_of_good_evening", "Descripción": "Afinidad por cine, literatura, estilos musicales y noche ideal."},
            {"Categoría Semántica": "11. Viajes, deportes y actividades", "Atributos": "travelling, sport, my_active_sports, my_passive_sports, I_am_going_to_concerts", "Descripción": "Deportes practicados activamente, deportes seguidos y conciertos."},
            {"Categoría Semántica": "12. Intereses sociales y tecnología", "Atributos": "politics, companies_brands, cars, science_technologies, computers_internet, health", "Descripción": "Postura política, marcas, vehículos, ciencia, informática y salud."},
            {"Categoría Semántica": "13. Preferencias de uso de la red", "Atributos": "on_pokec_i_am_looking_for, more", "Descripción": "Objetivo en la red (amistad, citas, charlar) y texto libre adicional."}
        ]
        st.dataframe(pd.DataFrame(dict_atributos), use_container_width=True, hide_index=True)

    # Gráfico de Valores Faltantes
    if not df_inventario.empty:
        col_inv1, col_inv2 = st.columns([1.4, 1])
        with col_inv1:
            st.markdown("#### Porcentaje de Ausencias / Datos Faltantes por Variable")
            top_nulos = df_inventario.sort_values("porcentaje_nulos", ascending=False).head(20).copy()

            fig_nulos = px.bar(
                top_nulos,
                x="porcentaje_nulos",
                y="columna",
                orientation="h",
                color="porcentaje_nulos",
                color_continuous_scale="Reds",
                labels={"porcentaje_nulos": "% Datos Faltantes", "columna": "Variable"},
                title="Top 20 Variables con Mayor Proporción de Valores Nulos (%)"
            )
            fig_nulos.update_layout(yaxis=dict(autorange="reversed"), height=420, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_nulos, use_container_width=True)

        with col_inv2:
            st.markdown("#### Hallazgos significativos sobre la Calidad de los Datos")
            st.markdown("""
            - **Completitud Estructural:** `user_id`, `public` y `completion_percentage` no presentan valores faltantes (**0% nulos**).
            - **Demografía Básica:** `gender` y `region` están presentes en más del **99.99%** de los perfiles.
            - **Variables Opcionales / Abiertas:** Preguntas libres como `companies_brands`, `politics`, `science_technologies` y `travelling` superan el **97% de ausencia**.
            - **Variable de la edad:** El campo `AGE` aparentemente solo tiene un 27% de valores `null`, pero en realidad contiene más de **540.000 perfiles con `AGE = 0`**, ademas de los datos atipicos.
            """)

    # -------------------------------------------------------------------------
    # SUBSECCIÓN 1.3: PIPELINE DE PREPROCESAMIENTO Y TRANSFORMACIONES
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 3. Preprocesamiento </div>', unsafe_allow_html=True)

    tab_p1, tab_p2, tab_p3 = st.tabs([
        "🎂 A. Tratamiento de Edad (AGE = 0 y Rango [12, 59])",
        "📏 B. Biometría y Detección de Atípicos (body → IMC)",
        "🗣️ C. Normalización NLP de Hábitos en Eslovaco"
    ])

    # Tab A: Tratamiento de Edad
    with tab_p1:
        st.markdown("#### Tratamiento Metodológico de la Variable AGE")
        st.markdown("""
        En la inspección univariada de `taller1_parte1.qmd` se detectó que el valor `0` fue utilizado en la plataforma como indicador por defecto
        para aquellos usuarios que no quisieron declarar su fecha de nacimiento.
        - **Acción:** `AGE = 0` se reclasificó como dato ausente (`NaN`).
        - **Filtro de Cohorte:** Se acotó el análisis a usuarios en el rango de **$[12, 59]$ años**, descartando edades muy grandes ($>100$ o $<12$). Como se menciono en el taller, la edad mínima de 12 años se estableció sin un estudio detallado sobre la edad minima permitida en esta red social eslovaca y de igual forma el valor de edad máxima .
        - **Discretización en 4 Grupos Etarios:**
          - `Adolescencia` ($12 - 17$ años)
          - `Adultos jóvenes` ($18 - 24$ años)
          - `Adultos` ($25 - 39$ años)
          - `Adultos de mayor edad` ($40 - 59$ años)
        """)

        # Gráfico interactivo de distribución etaria
        df_edad_fil = df_muestra.dropna(subset=["AGE", "gender"]).copy()
        df_edad_fil["Género"] = df_edad_fil["gender"].map({1: "Hombre", 0: "Mujer"})

        fig_edad_dist = px.histogram(
            df_edad_fil,
            x="AGE",
            color="Género",
            barmode="overlay",
            nbins=45,
            color_discrete_map={"Hombre": "#2563EB", "Mujer": "#EC4899"},
            labels={"AGE": "Edad Validada (años)", "count": "Cantidad de Perfiles"},
            title="Distribución de Edad en la Población Validada [12, 59] por Género"
        )
        fig_edad_dist.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_edad_dist, use_container_width=True)

    # Tab B: Extracción Biométrica e IMC
    with tab_p2:
        st.markdown("#### Extracción Biométrica y Filtro de Atípicos Fisiológicos")
        st.markdown("""
        El atributo original `body` contenía respuestas de texto libre como `"175 cm, 72 kg"`, `"160 cm"`, y como era un campo abierto tambien contenía texto.
        1. **Parseo con Expresiones Regulares:**
           - Estatura: `r"(\\d+)\\s*cm"` $\\rightarrow$ `height_cm`
           - Peso: `r"(\\d+)\\s*kg"` $\\rightarrow$ `weight_kg`
        2. **Detección de Valores Atípicos Imposibles:** Se detectaron estaturas de $9 \\times 10^{18}$ cm o pesos mayores a $10^{20}$ kg.
        3. **Límites Fisiológicos Establecidos:**
           - Estatura: entre **$100$ y $250$ cm**.
           - Peso: entre **$25$ y $350$ kg**.
        4. **Índice de Masa Corporal (IMC):**
           $$\\text{IMC} = \\frac{\\text{peso (kg)}}{(\\text{estatura (m)})^2}$$
           Acotado al rango de **$[10, 60] \\text{ kg/m}^2$**.
        """)

        df_box_imc = df_muestra.dropna(subset=["IMC", "gender"]).copy()
        df_box_imc["Género"] = df_box_imc["gender"].map({1: "Hombre", 0: "Mujer"})

        fig_box = px.box(
            df_box_imc,
            x="Género",
            y="IMC",
            color="Género",
            color_discrete_map={"Hombre": "#2563EB", "Mujer": "#EC4899"},
            labels={"IMC": "Índice de Masa Corporal (kg/m²)"},
            title="Distribución del IMC por Género"
        )
        fig_box.update_layout(showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_box, use_container_width=True)

    # Tab C: NLP en Eslovaco
    with tab_p3:
        st.markdown("#### Normalización Léxica de Hábitos de Tabaco y Alcohol")
        st.markdown("""
        Las variables `relation_to_smoking` y `relation_to_alcohol` contenían respuestas abiertas en idioma eslovaco.
        En `taller1_parte1.qmd` se implementó una **jerarquía de reglas léxicas con expresiones regulares**:
        
        * **Tabaco (`relation_to_smoking`):**
          - `uz nefajcim` $\\rightarrow$ **exfumador**
          - `nefajcim` (sin contradicción) $\\rightarrow$ **no_fuma**
          - `fajcim pravidelne` $\\rightarrow$ **habitual**
          - `fajcim prilezitostne` / `obcas` $\\rightarrow$ **ocasional**
          - Contradicciones (*nefajcim* y *fajcim* juntos) $\\rightarrow$ **ambiguo_mixto**
        * **Alcohol (`relation_to_alcohol`):**
          - Detección de 56 cadenas compuestas únicamente por espacios $\\rightarrow$ `pd.NA`.
          - Bebidas no alcohólicas (café, té, agua) $\\rightarrow$ **otro_o_ambiguo**.
          - Abstinencia inequívoca (*abstinent*, *nepijem*, *nikdy*) $\\rightarrow$ **no_consume**.
          - Consumo ocasional (*prilezitostne*, *raz za cas*, *cez vikend*) $\\rightarrow$ **ocasional**.
          - Consumo habitual (*pravidelne*, *casto*) $\\rightarrow$ **habitual**.
          - Exconsumo (*uz nepijem*) $\\rightarrow$ **exconsumo**.
        """)

        # Gráfico interactivo de distribución de hábitos
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            dist_tab = df_muestra["smoking_category"].dropna().value_counts().reset_index()
            dist_tab.columns = ["Categoría", "Frecuencia"]
            fig_t = px.bar(dist_tab, x="Categoría", y="Frecuencia", color="Categoría", title="Categorías de Tabaquismo Obtenidas")
            fig_t.update_layout(showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_t, use_container_width=True)

        with col_h2:
            dist_alc = df_muestra["alcohol_category"].dropna().value_counts().reset_index()
            dist_alc.columns = ["Categoría", "Frecuencia"]
            fig_a = px.bar(dist_alc, x="Categoría", y="Frecuencia", color="Categoría", title="Categorías de Consumo de Alcohol Obtenidas")
            fig_a.update_layout(showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_a, use_container_width=True)


    st.markdown("""La mayoria de datos en ambas categorias caen en la clasificacion de  **desconocido**. Tal como se expreso en el taller1_parte1, las reglas permiten clasificar una parte importante de los textos, pero existen expresiones cuyo significado resulta difícil de determinar mediante patrones textuales y por esto estoy perdiendo gran cantidad de datos al no lograrlos clasificar en esta ocasión.""")
    # -------------------------------------------------------------------------
    # SUBSECCIÓN 1.4: ANÁLISIS BIVARIADO Y MATRIZ DE CORRELACIÓN DE PEARSON
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 4. Análisis Bivariado y Matriz de Correlaciones de Pearson</div>', unsafe_allow_html=True)
    st.markdown(
        "Tal como se desarrolló en **Taller 1 (Parte 2)**, evaluamos el grado de asociación lineal "
        "entre las variables seleccionadas mediante el coeficiente de correlación de Pearson ($r$):"
    )

    cols_corr = ["AGE", "height_cm", "weight_kg", "IMC", "completion_percentage", "gender", "public"]
    nombres_legibles = {
        "AGE": "Edad (AGE)",
        "height_cm": "Estatura (cm)",
        "weight_kg": "Peso (kg)",
        "IMC": "Índice Masa Corp. (IMC)",
        "completion_percentage": "Completitud Perfil (%)",
        "gender": "Género (Hombre=1)",
        "public": "Privacidad (Público=1)"
    }

    df_corr_sub = df_muestra[cols_corr].dropna()
    matriz_corr = df_corr_sub.corr().rename(index=nombres_legibles, columns=nombres_legibles)

    col_c1, col_c2 = st.columns([1.3, 1])

    with col_c1:
        fig_corr = px.imshow(
            matriz_corr,
            text_auto=".3f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz de Correlaciones de Pearson"
        )
        fig_corr.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=440)
        st.plotly_chart(fig_corr, use_container_width=True)

    with col_c2:
        st.markdown("#### Conclusiones:")
        st.markdown("""
        1. **Genero:**
           - El género masculino (`gender = 1`) presenta correlaciones moderadas-altas con la estatura ($r = 0{,}540$) y el peso ($r = 0{,}576$).
        2. **Asociación Peso - Estatura:**
           - Correlación positiva fuerte ($r = 0{,}742$).
        3. **Relación Edad e IMC:**
           - La edad cronológica presenta correlación positiva con el IMC ($r = 0{,}444$) y el peso ($r = 0{,}411$).
        4. **Completitud y Privacidad:**
           - `completion_percentage` presenta una ligera correlación negativa con la edad ($r = -0{,}220$), lo cual puede indicar que los usuarios más jóvenes tienden a llenar más los campos libres de la red social.
        """)

    # -------------------------------------------------------------------------
    # SUBSECCIÓN 1.5: CLASIFICACIÓN SUPERVISADA DE AGE Y EMBEDDINGS (TALLER 1 PARTE 2)
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 5. Clasificación Supervisada del Grupo Etario AGE (Modelos Tabulares y Embeddings Textuales)</div>', unsafe_allow_html=True)
    st.markdown(
        "En la segunda etapa de **Taller 1 (`taller1_parte2.qmd`)**, se evaluó qué tan bien es posible predecir el grupo etario "
        "(`age_group`) usando únicamente atributos individuales del perfil y representaciones semánticas de texto, "
        "con el objetivo de estimar la edad de los usuarios que dejaron el campo vacío."
    )

    col_s1, col_s2 = st.columns([1.15, 1])

    with col_s1:
        st.markdown("#### Población Modelada, Partición y Balance de Clases")
        st.markdown("""
        - **Predictores tabulares (8 variables):**
          - *Numéricas:* `completion_percentage`, `height_cm`, `weight_kg`, `IMC`.
          - *Categóricas:* `public`, `gender`, `alcohol_category`, `smoking_category`.
        - **Muestra de casos completos (`[12, 59]` años):** **431.004 usuarios** (de 1,09 millones con edad válida).
        - **Partición estratificada (80/20):** `X_train`: **344.803** filas | `X_test`: **86.201** filas.
        - **Estandarización (`ColumnTransformer` + `Pipeline`):** `StandardScaler()` para numéricas y `OneHotEncoder()` para categóricas.
        """)

    with col_s2:
        df_dist_clases = pd.DataFrame([
            {"Grupo Etario": "Adultos jóvenes (18–24)", "Proporción (%)": 38.75},
            {"Grupo Etario": "Adultos (25–39)", "Proporción (%)": 36.26},
            {"Grupo Etario": "Adolescencia (12–17)", "Proporción (%)": 18.13},
            {"Grupo Etario": "Adultos de mayor edad (40–59)", "Proporción (%)": 6.87},
        ])
        fig_dist_cl = px.bar(
            df_dist_clases,
            x="Proporción (%)",
            y="Grupo Etario",
            orientation="h",
            color="Proporción (%)",
            color_continuous_scale="Blues",
            text="Proporción (%)",
            title="Distribución de Clases (N = 431.004)"
        )
        fig_dist_cl.update_traces(texttemplate="%{text:.2f} %", textposition="outside", cliponaxis=False)
        fig_dist_cl.update_layout(
            xaxis=dict(range=[0, 54]),
            yaxis=dict(autorange="reversed"),
            showlegend=False,
            coloraxis_showscale=False,
            height=280,
            margin=dict(l=10, r=30, t=40, b=10)
        )
        st.plotly_chart(fig_dist_cl, use_container_width=True)

    with st.expander("Incorporación de Embeddings Textuales (795 características)", expanded=False):
        st.markdown("""
        Además de las categorías léxicas extraídas por reglas, se integraron **representaciones semánticas densas** de **384 dimensiones** generadas mediante `SentenceTransformer` sobre las respuestas originales en eslovaco:
        1. **Concatenación multimodal:** Embeddings de `relation_to_smoking` (384 dims) + Embeddings de `relation_to_alcohol` (384 dims) + **2 indicadores binarios de ausencia** + variables tabulares codificadas = **795 características**.
        2. **Corrección crítica de escala:** Dado que los embeddings tienen norma unitaria, su varianza por dimensión es muy pequeña ($\\sigma^2 \\approx 1/384 \\approx 0{,}0026$) comparada con las variables numéricas estandarizadas ($\\sigma^2 = 1$). Para evitar que la regularización $L_2$ penalice en exceso los pesos del texto, se aplicó **`StandardScaler()`** sobre toda la matriz combinada de 795 dimensiones.
        """)

    st.markdown("#### Matriz Comparativa de Resultados (Conjunto de Prueba: 86.201 perfiles)")

    df_resultados_t2 = pd.DataFrame([
        {
            "Modelo": "1. Tabular Base (sin ponderación)",
            "Accuracy": 0.5668,
            "Precision macro": 0.4861,
            "Recall macro": 0.4527,
            "F1 macro": 0.4508,
            "F1 Adolescencia": 0.6324,
            "F1 Adultos jóvenes": 0.5812,
            "F1 Adultos": 0.5751,
            "F1 Mayor edad (minoritaria)": 0.0144
        },
        {
            "Modelo": "2. Tabular Balanceado + IMC",
            "Accuracy": 0.4809,
            "Precision macro": 0.4645,
            "Recall macro": 0.5352,
            "F1 macro": 0.4640,
            "F1 Adolescencia": 0.6243,
            "F1 Adultos jóvenes": 0.5133,
            "F1 Adultos": 0.4212,
            "F1 Mayor edad (minoritaria)": 0.2970
        },
        {
            "Modelo": "3. Multimodal: Tabular + Embeddings Estandarizados",
            "Accuracy": 0.4914,
            "Precision macro": 0.4751,
            "Recall macro": 0.5491,
            "F1 macro": 0.4750,
            "F1 Adolescencia": 0.6368,
            "F1 Adultos jóvenes": 0.5193,
            "F1 Adultos": 0.4414,
            "F1 Mayor edad (minoritaria)": 0.3023
        },
        {
            "Modelo": "4. No Lineal: HistGradientBoosting (Árboles)",
            "Accuracy": 0.4907,
            "Precision macro": 0.4810,
            "Recall macro": 0.5502,
            "F1 macro": 0.4773,
            "F1 Adolescencia": 0.6564,
            "F1 Adultos jóvenes": 0.5302,
            "F1 Adultos": 0.4226,
            "F1 Mayor edad (minoritaria)": 0.2999
        }
    ])

    st.dataframe(
        df_resultados_t2.style.format({
            "Accuracy": "{:.4f}",
            "Precision macro": "{:.4f}",
            "Recall macro": "{:.4f}",
            "F1 macro": "{:.4f}",
            "F1 Adolescencia": "{:.4f}",
            "F1 Adultos jóvenes": "{:.4f}",
            "F1 Adultos": "{:.4f}",
            "F1 Mayor edad (minoritaria)": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    df_melt_t2 = df_resultados_t2.melt(
        id_vars="Modelo",
        value_vars=["Accuracy", "Recall macro", "F1 macro", "F1 Mayor edad (minoritaria)"],
        var_name="Métrica",
        value_name="Valor"
    )
    fig_comp_t2 = px.bar(
        df_melt_t2,
        x="Métrica",
        y="Valor",
        color="Modelo",
        barmode="group",
        text_auto=".3f",
        title="Comparación de Desempeño entre Modelos Tabulares, Multimodal (Embeddings) y Árboles"
    )
    fig_comp_t2.update_layout(
        yaxis=dict(range=[0, 0.72]),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5
        ),
        margin=dict(l=20, r=20, t=50, b=80),
        height=430
    )
    st.plotly_chart(fig_comp_t2, use_container_width=True)

    st.markdown("#### Matrices de Confusión Normalizadas (Recall por Clase)")
    etiquetas_cm = ["Adolescencia", "Adultos jóvenes", "Adultos", "Adultos de mayor edad"]

    cm_base = np.array([
        [0.57, 0.37, 0.06, 0.00],
        [0.08, 0.64, 0.27, 0.00],
        [0.02, 0.38, 0.59, 0.00],
        [0.02, 0.20, 0.78, 0.01]
    ])
    cm_bal = np.array([
        [0.74, 0.19, 0.03, 0.05],
        [0.21, 0.48, 0.19, 0.12],
        [0.08, 0.29, 0.34, 0.30],
        [0.05, 0.12, 0.24, 0.59]
    ])
    cm_hgb = np.array([
        [0.73, 0.20, 0.03, 0.04],
        [0.18, 0.49, 0.20, 0.13],
        [0.05, 0.28, 0.34, 0.33],
        [0.03, 0.11, 0.22, 0.64]
    ])

    col_cm1, col_cm2, col_cm3 = st.columns(3)
    for col_cm, titulo_cm, matriz_cm in [
        (col_cm1, "Modelo Base (sin ponderación)", cm_base),
        (col_cm2, "Modelo Balanceado + IMC", cm_bal),
        (col_cm3, "HistGradientBoosting (Árboles)", cm_hgb)
    ]:
        with col_cm:
            fig_cm = px.imshow(
                matriz_cm,
                x=etiquetas_cm,
                y=etiquetas_cm,
                text_auto=".2f",
                color_continuous_scale="Blues",
                zmin=0,
                zmax=0.80,
                labels=dict(x="Predicción", y="Valor Real"),
                title=titulo_cm
            )
            fig_cm.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10), height=340)
            st.plotly_chart(fig_cm, use_container_width=True)

    st.info(
        " **Hallazgos de la Clasificación Tabular y Multimodal (Taller 1 Parte 2):**\n"
        "-  El modelo base alcanzó la mayor exactitud aparente (`56,68 %`), pero ignoró casi por completo a los adultos de mayor edad (`F1 = 0,0144`, recall `0,01`).\n"
        "-  Incorporar el `IMC` con `class_weight='balanced'` elevó el $F_1$ macro a `0,4640` y disparó el reconocimiento de adultos mayores a `F1 = 0,2970` (frente a `0,2854` en una versión sin IMC).\n"
        "-  Mejoró el desempeño lineal hasta `F1 macro = 0,4750` y logró el mejor puntaje individual en la clase minoritaria (`F1 Mayor edad = 0,3023`).\n"
        "-  `HistGradientBoostingClassifier` obtuvo el mejor desempeño global (**$F_1$ macro = `0,4773`**, **Recall macro = `55,02 %`**, **$F_1$ Adolescencia = `0,6564`**), demostrando el límite de los atributos puramente individuales y motivando la integración posterior de la red social (que llevó el $F_1$ macro a **`0,6899`**)."
    )


# =============================================================================
# PESTAÑA 2: CLUSTERS Y PCA (TALLER 1 PARTE 3)
# =============================================================================
with tab_clusters:
    st.markdown("### Reducción de Dimensionalidad (PCA) y Clustering No Supervisado (K-Means)")
    st.markdown(
        "En **Taller 1 (`taller1_parte3.qmd`)**, se aplicó aprendizaje no supervisado sobre **431.004 perfiles completos** "
        "(**26,40 %** del dataset Pokec) en el rango etario $[12, 59]$ años, utilizando **7 dimensiones estandarizadas** (`StandardScaler`): "
        "`AGE`, `height_cm`, `weight_kg`, `IMC`, `completion_percentage`, `gender` y `public`."
    )

    # -------------------------------------------------------------------------
    # PASO 2.1: PCA - VARIANZA EXPLICADA Y GRÁFICO DE SEDIMENTACIÓN (SCREE PLOT)
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 1. Análisis de Componentes Principales (PCA) y Varianza Explicada</div>', unsafe_allow_html=True)

    df_pca_var = pd.DataFrame([
        {"Componente": "PC1", "Autovalor": 3.004, "Varianza (%)": 42.918, "Acum. (%)": 42.918},
        {"Componente": "PC2", "Autovalor": 1.235, "Varianza (%)": 17.649, "Acum. (%)": 60.567},
        {"Componente": "PC3", "Autovalor": 0.920, "Varianza (%)": 13.146, "Acum. (%)": 73.714},
        {"Componente": "PC4", "Autovalor": 0.864, "Varianza (%)": 12.343, "Acum. (%)": 86.056},
        {"Componente": "PC5", "Autovalor": 0.550, "Varianza (%)": 7.858, "Acum. (%)": 93.914},
        {"Componente": "PC6", "Autovalor": 0.417, "Varianza (%)": 5.963, "Acum. (%)": 99.877},
        {"Componente": "PC7", "Autovalor": 0.009, "Varianza (%)": 0.123, "Acum. (%)": 100.000},
    ])

    col_pca1, col_pca2 = st.columns([1, 1.3])
    with col_pca1:
        st.markdown("#### Tabla de Autovalores y Varianza Retenida")
        st.dataframe(
            df_pca_var.style.format({
                "Autovalor": "{:.3f}",
                "Varianza (%)": "{:.2f}",
                "Acum. (%)": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.info(
            " Las **3 primeras componentes** (`PC1`–`PC3`) retienen el **73,71 %** de la varianza total (superando el umbral del 70 %), "
            "mientras que con **4 componentes** se alcanza el **86,06 %**."
        )

    with col_pca2:
        st.markdown("#### Gráfico de Sedimentación (*Scree Plot*)")
        fig_scree = make_subplots(specs=[[{"secondary_y": True}]])
        fig_scree.add_trace(
            go.Bar(
                x=df_pca_var["Componente"],
                y=df_pca_var["Varianza (%)"],
                name="Varianza individual (%)",
                marker_color="#2B5C8F",
                opacity=0.8
            ),
            secondary_y=False
        )
        fig_scree.add_trace(
            go.Scatter(
                x=df_pca_var["Componente"],
                y=df_pca_var["Acum. (%)"],
                name="Varianza acumulada (%)",
                mode="lines+markers",
                line=dict(color="#D95F02", width=2.5),
                marker=dict(size=7)
            ),
            secondary_y=True
        )
        fig_scree.add_hline(y=70, line_dash="dash", line_color="gray", annotation_text="Umbral 70 %", secondary_y=True)
        fig_scree.add_hline(y=80, line_dash="dot", line_color="darkred", annotation_text="Umbral 80 %", secondary_y=True)
        fig_scree.update_yaxes(title_text="Varianza individual (%)", range=[0, 52], secondary_y=False)
        fig_scree.update_yaxes(title_text="Varianza acumulada (%)", range=[0, 108], secondary_y=True)
        fig_scree.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=20, b=60),
            height=360
        )
        st.plotly_chart(fig_scree, use_container_width=True)

    # -------------------------------------------------------------------------
    # PASO 2.2: CARGAS FACTORIALES (LOADINGS) Y PROYECCIÓN 2D
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title">🧭 2. Cargas Factoriales (Loadings) y Proyección 2D por Género y Edad</div>', unsafe_allow_html=True)

    df_loadings = pd.DataFrame(
        [
            [0.301, 0.437, 0.558, 0.476, -0.132, 0.393, -0.097],
            [-0.506, 0.197, 0.081, -0.038, 0.550, 0.403, 0.483],
            [0.364, -0.277, 0.054, 0.278, -0.104, -0.219, 0.808]
        ],
        index=["PC1 (42.9 %)", "PC2 (17.6 %)", "PC3 (13.1 %)"],
        columns=["AGE", "height_cm", "weight_kg", "IMC", "completion_%", "gender", "public"]
    )

    col_ld1, col_ld2 = st.columns([1.35, 1])
    with col_ld1:
        fig_load = px.imshow(
            df_loadings,
            text_auto=".3f",
            color_continuous_scale="RdBu_r",
            zmin=-0.85,
            zmax=0.85,
            title="Cargas Factoriales (Loadings) de PC1, PC2 y PC3"
        )
        fig_load.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=300)
        st.plotly_chart(fig_load, use_container_width=True)

    with col_ld2:
        st.markdown("#### Interpretación de los Ejes Latentes")
        st.markdown("""
        - **`PC1` — Dimorfismo y Biometría (42,9 %):** Dominada por `weight_kg` (`0.558`), `IMC` (`0.476`), `height_cm` (`0.437`) y `gender` (`0.393`). Separa claramente hombres de mujeres.
        - **`PC2` — Juventud y Completitud (17,6 %):** Pesos positivos en `completion_percentage` (`0.550`) y `public` (`0.483`), y negativo en `AGE` (`-0.506`). Los usuarios jóvenes y activos suben en este eje.
        - **`PC3` — Exposición Pública vs. Reserva (13,1 %):** Dominada por `public` (`0.808`) y `AGE` (`0.364`).
        """)

    # Proyección 2D por Género y Grupo Etario
    df_pca_vis = df_muestra.dropna(subset=["PC1", "PC2", "gender", "age_group"]).sample(
        n=min(5000, len(df_muestra)), random_state=42
    ).copy()
    df_pca_vis["Género"] = df_pca_vis["gender"].map({1: "Masculino", 0: "Femenino"})

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        fig_pca_gen = px.scatter(
            df_pca_vis,
            x="PC1",
            y="PC2",
            color="Género",
            opacity=0.45,
            color_discrete_map={"Masculino": "#2B5C8F", "Femenino": "#D95F02"},
            labels={"PC1": "PC1: Biometría y Dimorfismo (42.9 %)", "PC2": "PC2: Juventud y Completitud (17.6 %)"},
            title="Proyección PCA (PC1 vs PC2) según Género"
        )
        fig_pca_gen.update_layout(
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
            margin=dict(l=10, r=10, t=40, b=80),
            height=410
        )
        st.plotly_chart(fig_pca_gen, use_container_width=True)

    with col_p2:
        fig_pca_age = px.scatter(
            df_pca_vis,
            x="PC1",
            y="PC2",
            color="age_group",
            opacity=0.45,
            labels={"PC1": "PC1: Biometría y Dimorfismo (42.9 %)", "PC2": "PC2: Juventud y Completitud (17.6 %)", "age_group": "Grupo Etario"},
            title="Proyección PCA (PC1 vs PC2) según Grupo Etario"
        )
        fig_pca_age.update_layout(
            legend=dict(title_text="", orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
            margin=dict(l=10, r=10, t=40, b=95),
            height=425
        )
        st.plotly_chart(fig_pca_age, use_container_width=True)

    # -------------------------------------------------------------------------
    # PASO 2.3: NÚMERO ÓPTIMO DE CLUSTERS (MÉTODO DEL CODO Y SILUETA)
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 3. Selección del Número Óptimo de Clusters (k = 3)</div>', unsafe_allow_html=True)

    df_codo = calcular_curva_codo(df_muestra)
    df_valid_k = pd.DataFrame([
        {"k": 3, "Silhouette Score": 0.355, "Calinski-Harabasz": 5559.107},
        {"k": 4, "Silhouette Score": 0.338, "Calinski-Harabasz": 5481.415},
        {"k": 5, "Silhouette Score": 0.338, "Calinski-Harabasz": 5301.219},
    ])
 
    col_k1, col_k2 = st.columns([1.25, 1])
    with col_k1:
        fig_codo = px.line(
            df_codo,
            x="k",
            y="Inercia (WCSS)",
            markers=True,
            title="Método del Codo sobre Espacio PCA 3D (k = 2 a 7)"
        )
        fig_codo.update_traces(line_color="#2B5C8F", line_width=2.5, marker=dict(size=8))
        fig_codo.add_vline(x=3, line_dash="dash", line_color="#D95F02", annotation_text="k = 3 seleccionado")
        fig_codo.update_layout(xaxis=dict(dtick=1), margin=dict(l=10, r=10, t=40, b=10), height=320)
        st.plotly_chart(fig_codo, use_container_width=True)

    with col_k2:
        st.markdown("#### Validación Geométrica (Muestra 10.000 perfiles)")
        st.dataframe(
            df_valid_k.style.format({"Silhouette Score": "{:.3f}", "Calinski-Harabasz": "{:,.3f}"}),
            use_container_width=True,
            hide_index=True
        )
        st.success(
            " La configuración **$k = 3$** alcanza simultáneamente el mayor **Coeficiente de Silueta (`0.355`)** "
            "y el mayor índice **Calinski-Harabasz (`5,559.11`)**, garantizando máxima cohesión interna y separación entre arquetipos."
        )

    # -------------------------------------------------------------------------
    # PASO 2.4: MODELO FINAL (k = 3), PERFILES PROMEDIO Y ARQUETIPOS
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title"> 4. Segmentación Final (k = 3), Perfiles Promedio y Centroides</div>', unsafe_allow_html=True)

    c_a, c_b, c_c = st.columns(3)
    with c_a:
        st.markdown("""
        <div style="background:#EFF6FF; border-left:4px solid #3B82F6; padding:1rem; border-radius:6px;">
            <b>Cluster 0: Perfiles jóvenes (predominio femenino)</b><br>
            • Tamaño: <b>192.773 usuarios (44,73 %)</b><br>
            • Edad Media: <b>21.84 años</b><br>
            • Composición: 84.17 % mujeres / 15.83 % hombres<br>
            • Biometría: 164.69 cm | 51.97 kg | IMC <b>19.14</b><br>
            • Completitud: 60.23 % | Públicos: <b>74.26 %</b>
        </div>
        """, unsafe_allow_html=True)
    with c_b:
        st.markdown("""
        <div style="background:#FFFBEB; border-left:4px solid #F59E0B; padding:1rem; border-radius:6px;">
            <b>Cluster 1: Masculinos con alta exposición</b><br>
            • Tamaño: <b>141.370 usuarios (32,80 %)</b><br>
            • Edad Media: <b>25.14 años</b><br>
            • Composición: 96.58 % hombres / 3.42 % mujeres<br>
            • Biometría: 179.55 cm | 76.79 kg | IMC <b>23.83</b><br>
            • Completitud: <b>61.65 %</b> | Públicos: <b>98.45 %</b>
        </div>
        """, unsafe_allow_html=True)
    with c_c:
        st.markdown("""
        <div style="background:#F3E8FF; border-left:4px solid #A855F7; padding:1rem; border-radius:6px;">
            <b>Cluster 2: Mayor edad y mayor privacidad</b><br>
            • Tamaño: <b>96.861 usuarios (22,47 %)</b><br>
            • Edad Media: <b>30.55 años</b><br>
            • Composición: 86.32 % hombres / 13.68 % mujeres<br>
            • Biometría: 179.28 cm | 78.41 kg | IMC <b>24.37</b><br>
            • Completitud: 50.12 % | Públicos: <b>15.23 %</b> (84.77 % privados)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    df_resumen_clus = pd.DataFrame([
        {"Descriptivo": "Cantidad de usuarios", "Cluster 0": "192,773 (44.73 %)", "Cluster 1": "141,370 (32.80 %)", "Cluster 2": "96,861 (22.47 %)", "Media Global": "431,004 (100 %)"},
        {"Descriptivo": "Edad media (años)", "Cluster 0": "21.84", "Cluster 1": "25.14", "Cluster 2": "30.55", "Media Global": "24.88"},
        {"Descriptivo": "Estatura media (cm)", "Cluster 0": "164.69", "Cluster 1": "179.55", "Cluster 2": "179.28", "Media Global": "172.84"},
        {"Descriptivo": "Peso medio (kg)", "Cluster 0": "51.97", "Cluster 1": "76.79", "Cluster 2": "78.41", "Media Global": "66.05"},
        {"Descriptivo": "IMC medio (kg/m²)", "Cluster 0": "19.14", "Cluster 1": "23.83", "Cluster 2": "24.37", "Media Global": "21.85"},
        {"Descriptivo": "Completitud perfil (%)", "Cluster 0": "60.23 %", "Cluster 1": "61.65 %", "Cluster 2": "50.12 %", "Media Global": "58.42 %"},
        {"Descriptivo": "% Hombres (gender=1)", "Cluster 0": "15.83 %", "Cluster 1": "96.58 %", "Cluster 2": "86.32 %", "Media Global": "58.16 %"},
        {"Descriptivo": "% Perfiles Públicos (public=1)", "Cluster 0": "74.26 %", "Cluster 1": "98.45 %", "Cluster 2": "15.23 %", "Media Global": "68.93 %"},
    ])
    st.dataframe(df_resumen_clus, use_container_width=True, hide_index=True)

    # Visualización 2D de PCA con clusters y centroides
    df_pca = df_muestra.dropna(subset=["PC1", "PC2", "arquetipo"]).sample(n=min(5000, len(df_muestra)), random_state=42)
    centroides = df_pca.groupby("arquetipo")[["PC1", "PC2"]].mean().reset_index()

    fig_pca = px.scatter(
        df_pca,
        x="PC1",
        y="PC2",
        color="arquetipo",
        opacity=0.45,
        color_discrete_map={
            "Cluster 0: Mujeres jóvenes sociables": "#2B5C8F",
            "Cluster 1: Hombres jóvenes expuestos (Público/IMC)": "#D95F02",
            "Cluster 2: Adultos reservados (Privado/Mayor edad)": "#7570B3"
        },
        hover_data=["AGE", "IMC", "completion_percentage", "public"],
        labels={"PC1": "PC1: Dimorfismo y Biometría (42.9 %)", "PC2": "PC2: Juventud y Completitud (17.7 %)"},
        title="Segmentación de Usuarios de Pokec en el Espacio PCA (PC1 vs PC2) con Centroides"
    )
    fig_pca.add_trace(
        go.Scatter(
            x=centroides["PC1"],
            y=centroides["PC2"],
            mode="markers",
            name="Centroides K-Means",
            marker=dict(color="black", size=14, symbol="x", line=dict(color="white", width=1.5))
        )
    )
    fig_pca.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=40, b=70),
        height=480
    )
    st.plotly_chart(fig_pca, use_container_width=True)


# =============================================================================
# PESTAÑA 3: COMPARATIVA Y EXPLICABILIDAD (SHAP)
# =============================================================================
with tab_modelos:
    st.markdown("### Explicabilidad Global (SHAP)")
    st.markdown(
        "Comparación cuantitativa del impacto de incorporar la estructura relacional de la red frente a modelos "
        "puramente tabulares, junto con la interpretación causal según valores SHAP."
    )

    col_m1, col_m2 = st.columns([1, 1.2])

    with col_m1:
        st.markdown("#### Experimento Controlado: Ganancia por Estructura de Red")

        df_exp = pd.DataFrame([
            {"Configuración": "1. Modelo Base (Solo Tabular)", "F1 Macro": 0.4683, "Accuracy": "56.7 %", "Aporte Red": "Ninguno"},
            {"Configuración": "2. Tabular + Grados de Red", "F1 Macro": 0.5124, "Accuracy": "60.4 %", "Aporte Red": "Topología básica"},
            {"Configuración": "3. Tabular + Red + Vecindario", "F1 Macro": kpis.get("f1_macro_modelo_red", 0.6899), "Accuracy": f"{kpis.get('accuracy_modelo_red', 0.7240)*100:.1f} %", "Aporte Red": "Homofilia etaria"}
        ])

        st.dataframe(df_exp, use_container_width=True, hide_index=True)

        st.success(
            f" **Conclusión:** La inclusión de la edad promedio de los amigos (`friends_mean_age`) "
            f"elevó el F1 Macro en **+{kpis.get('mejora_f1_pct', 22.16)} puntos porcentuales**"
        )

    with col_m2:
        st.markdown("#### Ranking Global de Importancia de Variables (SHAP)")
        df_shap = servicio.obtener_importancia_shap()

        if not df_shap.empty:
            fig_shap = px.bar(
                df_shap.sort_values("Impacto Medio SHAP (|val|)", ascending=True),
                x="Impacto Medio SHAP (|val|)",
                y="Característica",
                orientation="h",
                color="Impacto Medio SHAP (|val|)",
                color_continuous_scale="Viridis",
                title="Impacto Absoluto Medio SHAP en las Predicciones"
            )
            fig_shap.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=320)
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("Valores SHAP cargados desde el módulo analítico.")
