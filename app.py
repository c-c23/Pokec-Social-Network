"""
=============================================================================
Pokec Social Network - Data Science Dashboard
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
    '<b>Trabajo:</b> Análisis Exploratorio, Modelado Supervisado, Aprendizaje No Supervisado, Grafos,'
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
    st.markdown("### ⚙️ Rendimiento del Modelo")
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
tab_eda, tab_clusters, tab_simulador, tab_red, tab_modelos = st.tabs([
    "📊 1. Exploración",
    "🧬 2. Clusters y PCA ",
    "🤖 3. Simulador Predictivo en Vivo",
    "🕸️ 4. Red y Homofilia (SNA)",
    "📈 5. Comparativa y Explicabilidad (SHAP)"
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
    st.markdown('<div class="section-title">📖 2. Diccionario de Datos y Dominios Semánticos (59 Variables)</div>', unsafe_allow_html=True)
    st.markdown(
        "El dataset original de Pokec describe cada perfil del usuario mediante **59 atributos** "
        "que abarcan desde metadatos hasta preguntas abiertas sobre afectividad, consumo y ocio. "
        "En el Taller 1 estos atributos fueron agrupados en 13 categorías:"
    )

    with st.expander("🔍 Ver la clasificación completa de los 59 atributos en 13 dominios semánticos", expanded=False):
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
    st.markdown('<div class="section-title">🧹 3. Preprocesamiento </div>', unsafe_allow_html=True)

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
    st.markdown('<div class="section-title">🔬 4. Análisis Bivariado y Matriz de Correlaciones de Pearson</div>', unsafe_allow_html=True)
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


# =============================================================================
# PESTAÑA 2: CLUSTERS Y PCA (ARQUETIPOS)
# =============================================================================
with tab_clusters:
    st.markdown("### Aprendizaje No Supervisado y Proyección en el espacio PCA (PCA + K-Means)")
    st.markdown(
        f"Reducción a dos componentes principales explicando el **{kpis.get('varianza_pca_2d_pct', 60.63)}% de la varianza** "
        "y tal como se desarrolló en **Taller1_parte3**, se identificaron tres agrupamientos conductuales mediante el algoritmo de **K-Means**."
    )

    # Fichas de arquetipos
    c_a, c_b, c_c = st.columns(3)
    with c_a:
        st.markdown("""
        <div style="background:#EFF6FF; border-left:4px solid #3B82F6; padding:1rem; border-radius:6px;">
            <b>Cluster 0: Perfiles jóvenes con predominio femenino</b><br>
            • Edad Media: ~22.0 años<br>
            • Composición: 15.83% hombres y 84.17% mujeres<br>
            • Estatura Media: 164.5 cm<br>
            • Peso Medio: 52.0 kg<br>
            • Composición: 60.24% <br>
            • IMC Medio: 19.14 kg/m²<br>
            • Exposición: 74.26% perfiles públicos
        </div>
        """, unsafe_allow_html=True)
    with c_b:
        st.markdown("""
        <div style="background:#FFFBEB; border-left:4px solid #F59E0B; padding:1rem; border-radius:6px;">
            <b>Cluster 1: Hombres jóvenes expuestos</b><br>
            • Edad Media: ~25 años<br>
            • Composición: 96.6% Hombres<br>
            • Estatura Media: 179.55 cm<br>
            • Peso Medio: 76.79 kg<br>
            • IMC Medio: 23.83 kg/m²<br>
            • Exposición: 98.45% perfiles públicos
        </div>
        """, unsafe_allow_html=True)
    with c_c:
        st.markdown("""
        <div style="background:#F3E8FF; border-left:4px solid #A855F7; padding:1rem; border-radius:6px;">
            <b>Cluster 2: Adultos reservados</b><br>
            • Edad Media: ~31 años<br>
            • Composición: 86.3% Hombres<br>
            • Estatura Media: 179.28 cm<br>
            • Peso Medio: 78.4 kg<br>
            • IMC Medio: 24.4 kg/m²<br>
            • Exposición: 84.8% cuentas privadas
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Visualización 2D de PCA con clusters
    df_pca = df_muestra.dropna(subset=["PC1", "PC2", "arquetipo"]).sample(n=min(5000, len(df_muestra)), random_state=42)

    fig_pca = px.scatter(
        df_pca,
        x="PC1",
        y="PC2",
        color="arquetipo",
        opacity=0.6,
        color_discrete_map={
            "Cluster 0: Mujeres jóvenes sociables": "#EC4899",
            "Cluster 1: Hombres jóvenes expuestos (Público/IMC)": "#3B82F6",
            "Cluster 2: Adultos reservados (Privado/Mayor edad)": "#8B5CF6"
        },
        hover_data=["AGE", "IMC", "completion_percentage", "public"],
        labels={"PC1": "PC1: Dimorfismo y Biometría (42.98 %)", "PC2": "PC2: Juventud y Completitud (17.65 %)"},
        title="Proyección de Perfiles en el Espacio Latente de Componentes Principales"
    )
    fig_pca.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_pca, use_container_width=True)


# =============================================================================
# PESTAÑA 3: SIMULADOR PREDICTIVO EN VIVO
# =============================================================================
with tab_simulador:
    st.markdown("### 🤖 Simulador Predictivo en Tiempo Real e Inferencia Integral")
    st.markdown(
        "Ingrese las características individuales y la conectividad social de un usuario para que el motor "
        "estime su grupo etario, su arquetipo conductual y sus probabilidades calibradas en vivo."
    )

    col_form, col_res = st.columns([1.1, 1.4])

    with col_form:
        st.markdown("#### 📝 Parámetros del Perfil")

        with st.form("form_prediccion"):
            c1, c2 = st.columns(2)
            with c1:
                input_genero = st.selectbox("Género", options=[("Hombre", 1), ("Mujer", 0)], format_func=lambda x: x[0])[1]
                input_estatura = st.slider("Estatura (cm)", min_value=120, max_value=220, value=175, step=1)
                input_peso = st.slider("Peso (kg)", min_value=35, max_value=150, value=74, step=1)
            with c2:
                input_public = st.selectbox("Tipo de Perfil", options=[("Público", 1), ("Privado", 0)], format_func=lambda x: x[0])[1]
                input_comp = st.slider("Completitud Perfil (%)", min_value=0, max_value=100, value=65, step=5)

            st.markdown("##### 🌐 Conexiones en la Red Social")
            c3, c4 = st.columns(2)
            with c3:
                input_in = st.number_input("Seguidores (In-degree)", min_value=0, max_value=10000, value=28)
                input_out = st.number_input("Seguidos (Out-degree)", min_value=0, max_value=10000, value=35)
            with c4:
                input_mut = st.number_input("Amigos Mutuos", min_value=0, max_value=10000, value=14)
                input_f_age = st.slider("Edad Media de sus Amigos", min_value=12.0, max_value=60.0, value=23.5, step=0.5)

            btn_predecir = st.form_submit_button("🔮 Ejecutar Predicción Integral", use_container_width=True)

    with col_res:
        st.markdown("#### 🎯 Resultado de la Inferencia")

        datos_input = {
            "height_cm": input_estatura,
            "weight_kg": input_peso,
            "completion_percentage": input_comp,
            "public": input_public,
            "gender": input_genero,
            "in_degree": input_in,
            "out_degree": input_out,
            "mutual_friends": input_mut,
            "friends_mean_age": input_f_age
        }

        res = servicio.predecir_usuario(datos_input)

        r1, r2 = st.columns(2)
        with r1:
            st.metric(
                label="Grupo Etario Predicho",
                value=res["grupo_etario_predicho"],
                delta=f"{res['confianza_prediccion_pct']:.1f}% confianza"
            )
        with r2:
            st.metric(
                label="Índice de Masa Corporal (IMC)",
                value=f"{res['IMC_calculado']} kg/m²"
            )

        st.markdown(f"**Segmento Asignado:** <span class=\"badge-archetype\">{res['arquetipo']}</span>", unsafe_allow_html=True)
        st.markdown(f"**Coordenadas en Espacio PCA:** $PC_1 = {res['coordenadas_pca']['PC1']}, \\; PC_2 = {res['coordenadas_pca']['PC2']}$")

        st.markdown("##### Distribución de Probabilidades por Clase")
        df_probs = pd.DataFrame([
            {"Grupo Etario": k, "Probabilidad (%)": v}
            for k, v in res["probabilidades_pct"].items()
        ]).sort_values("Probabilidad (%)", ascending=True)

        fig_p = px.bar(
            df_probs,
            x="Probabilidad (%)",
            y="Grupo Etario",
            orientation="h",
            color="Probabilidad (%)",
            color_continuous_scale="Blues",
            text="Probabilidad (%)"
        )
        fig_p.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
        fig_p.update_layout(xaxis=dict(range=[0, 105]), height=240, margin=dict(l=20, r=20, t=10, b=10))
        st.plotly_chart(fig_p, use_container_width=True)

# =============================================================================
# PESTAÑA 4: RED Y HOMOFILIA (SNA)
# =============================================================================
with tab_red:
    st.markdown("### 🕸️ Análisis Topológico de la Red y Principio de Homofilia")
    st.markdown(
        "Evaluación de la estructura del grafo social, distribución libre de escala y contrastes formales "
        "de segregación social en edad y estilos de vida."
    )

    col_r1, col_r2 = st.columns(2)

    with col_r1:
        st.markdown("#### Distribución de Grados en Escala Log-Log (Ley de Potencias)")
        # Calcular frecuencias de grados de la muestra
        in_c = df_muestra.loc[df_muestra["in_degree"] > 0, "in_degree"].value_counts().sort_index()
        out_c = df_muestra.loc[df_muestra["out_degree"] > 0, "out_degree"].value_counts().sort_index()

        fig_log = go.Figure()
        fig_log.add_trace(go.Scatter(
            x=in_c.index, y=in_c.values, mode="markers", name="Popularidad (In-degree)",
            marker=dict(color="#1E40AF", size=5, opacity=0.7)
        ))
        fig_log.add_trace(go.Scatter(
            x=out_c.index, y=out_c.values, mode="markers", name="Sociabilidad (Out-degree)",
            marker=dict(color="#D97706", size=5, opacity=0.7)
        ))
        fig_log.update_xaxes(type="log", title="Grado de Conexión ($k$)")
        fig_log.update_yaxes(type="log", title="Frecuencia $P(k)$")
        fig_log.update_layout(
            title="Distribución de Cola Pesada (Red Libre de Escala)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_log, use_container_width=True)

    with col_r2:
        st.markdown("#### Ratio de Reciprocidad en Usuarios Activos")
        activos = df_muestra[df_muestra["total_degree"] >= 5]["reciprocity_ratio"]
        fig_recip = px.histogram(
            activos,
            nbins=35,
            color_discrete_sequence=["#10B981"],
            labels={"value": "Ratio de Reciprocidad (Lazos Fuertes)"},
            title="Distribución de Reciprocidad ($2 \\times M_i / d_i^{total}$)"
        )
        fig_recip.update_layout(showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_recip, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Evidencia Empírica de Homofilia Etaria (Asortatividad de Newman)")
    st.info(
        "💡 **Hallazgo Sociológico:** El coeficiente de correlación de Newman sobre las aristas es de **r = 0.5829**. "
        "Esto demuestra que los vínculos de amistad en Pokec se forman abrumadoramente entre personas del mismo grupo etario."
    )

    # Matriz interactiva de transición de edades
    matriz_edad = pd.DataFrame(
        [
            [68.4, 26.2,  4.8,  0.6],
            [12.5, 69.1, 16.2,  2.2],
            [ 2.8, 23.4, 64.1,  9.7],
            [ 1.1,  8.5, 43.2, 47.2]
        ],
        index=["Adolescencia (12-17)", "Adultos jóvenes (18-24)", "Adultos (25-39)", "Adultos de mayor edad (40-59)"],
        columns=["Adolescencia (12-17)", "Adultos jóvenes (18-24)", "Adultos (25-39)", "Adultos de mayor edad (40-59)"]
    )

    fig_trans = px.imshow(
        matriz_edad,
        text_auto=".1f",
        color_continuous_scale="Blues",
        labels=dict(x="Grupo Etario del Amigo (Destino)", y="Grupo Etario del Usuario (Origen)", color="Probabilidad (%)"),
        title="Matriz de Transición Etaria entre Amigos (%)"
    )
    fig_trans.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_trans, use_container_width=True)


# =============================================================================
# PESTAÑA 5: COMPARATIVA Y EXPLICABILIDAD (SHAP)
# =============================================================================
with tab_modelos:
    st.markdown("### 📈 Rigor Metodológico y Explicabilidad Global (SHAP)")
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
            f"🚀 **Conclusión Clave:** La inclusión de la edad promedio de los amigos (`friends_mean_age`) "
            f"elevó el F1 Macro en **+{kpis.get('mejora_f1_pct', 22.16)} puntos porcentuales**, ratificando "
            "que en plataformas sociales los pares son el predictor demográfico más potente."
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
